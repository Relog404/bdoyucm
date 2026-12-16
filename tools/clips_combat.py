"""Combat clips: firing (ADS / hip / crouch), ADS transitions.

Clips are functions f(P, t) that pose the Poser at time t (seconds).
"""
import math
import os
import sys

from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rig_def  # noqa: E402
import poses  # noqa: E402
from anim_core import Track, bell, clamp, ease_in, ease_out, lerp, loop_noise, pulse, remap, smooth, smooth_noise, smoother, window  # noqa: E402
from clips_locomotion import clip, register_clip, _carry_rifle, _idle_sway, ONESHOT_CLIPS, LOOP_CLIPS, CLIP_META  # noqa: E402
from rig_solver import euler_quat  # noqa: E402

X0 = rig_def.X0
V = Vector


# ---------------------------------------------------------------------------------------
# Recoil model
# ---------------------------------------------------------------------------------------
def recoil_kick(t, t0, amp=1.0, tau_up=0.028, tau_down=0.11):
    """Single-shot recoil envelope: 0 before t0, sharp kick, exponential decay."""
    dt = t - t0
    if dt <= 0:
        return 0.0
    a = math.exp(-dt / tau_down)
    b = math.exp(-dt / tau_up)
    k = (a - b) / 0.46   # normalised so max ~ 1 near dt ~ 0.045
    return amp * max(k, 0.0)


def recoil_stack(t, shots, amp=1.0, tau_up=0.028, tau_down=0.11, climb=None):
    """Sum of recoil kicks for shot times `shots`.

    Returns (kick, climb): kick is the per-shot envelope sum; climb is a slower
    accumulating muzzle rise that stays until the burst ends (for auto fire).
    """
    k = 0.0
    for i, ts in enumerate(shots):
        a = amp * (1.0 + (climb[i] if climb else 0.0))
        k += recoil_kick(t, ts, a, tau_up, tau_down)
    return k


def fire_times(duration, first, interval, count):
    return [first + i * interval for i in range(count) if first + i * interval < duration]


# ---------------------------------------------------------------------------------------
# ADS firing
# ---------------------------------------------------------------------------------------
def _ads_fire_pose(P, t, shots, dur, crouch=False, climb_rate=0.35, amp=1.0, yaw_drift=10.0,
                   lateral=0.012, trigger_len=0.07, back_kick=None, pitch_kick=2.0, roll_kick=0.6,
                   recoil_bob=0.0025):
    """ADS pose with recoil for a list of shot times."""
    if back_kick is None:
        back_kick = 0.008 if crouch else 0.0
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    # sum recoil; after the last shot decay smoothly to zero by the end
    kick = 0.0
    climb_pitch = 0.0
    climb_yaw = 0.0
    climb_back = 0.0
    trig = 0.0
    for i, ts in enumerate(shots):
        k = recoil_kick(t, ts, amp, 0.026, 0.10)
        kick += k
        # slow systematic climb that accumulates over the burst and relaxes after it
        age = t - ts
        if age > 0:
            acc = smooth(clamp(age / 0.05)) * math.exp(-max(age - 0.05, 0) / 0.55)
            climb_pitch += climb_rate * acc * (1.0 + 0.15 * i)
            climb_yaw += (climb_rate * 0.35) * acc * (1.0 + 0.1 * i) * (1 if i % 2 == 0 else 0.55)
            climb_back += 0.0035 * acc
        # trigger: pulled just before the shot, released after
        if ts - trigger_len <= t <= ts + trigger_len * 0.6:
            if t < ts:
                trig = max(trig, smooth((t - (ts - trigger_len)) / (trigger_len * 0.8)))
            else:
                trig = max(trig, 1.0 - smooth((t - ts) / (trigger_len * 0.6)))
    # fade everything to zero in the last 15% of the clip
    end_fade = smooth(clamp((dur - t) / (dur * 0.18))) if dur > 0 else 1.0
    kick *= end_fade
    climb_pitch *= end_fade
    climb_yaw *= end_fade
    climb_back *= end_fade
    trig *= end_fade

    # The stock is seated against the shoulder: keep its backward travel short,
    # while the torso and muzzle still rotate visibly to absorb the recoil.
    # body: absorb recoil (torso pitches back then recovers)
    recoil_body = (pitch_kick * 0.55) * kick + climb_pitch * 0.42
    br = loop_noise(t, 4.0, seed=77) * 0.3
    Wm, rs, d = poses.ads_pose(
        P,
        sway=(0.0, 0.0, 0.0),
        bob=0.0008 * br - recoil_bob * kick,
        yaw=-climb_yaw * 0.6,
        pitch=-1.05 * climb_pitch,
        roll=roll_kick * kick,
        recoil_pitch=recoil_body,
        recoil_back=back_kick * kick + climb_back,
        trigger=clamp(trig, 0.0, 1.0),
        ads_crouch=crouch,
        look_pitch=recoil_body * 0.4,
        look_yaw=-climb_yaw * 0.3,
    )
    return Wm


@clip("fire_ads_single", 0.55, False, "Single aimed shot from ADS: trigger pull, recoil, recovery.")
def fire_ads_single(P, t):
    _ads_fire_pose(P, t, [0.10], 0.55, climb_rate=0.45, amp=1.0, pitch_kick=4.0)


@clip("fire_ads_burst", 0.95, False, "Three-round aimed burst from ADS.")
def fire_ads_burst(P, t):
    _ads_fire_pose(P, t, [0.08, 0.18, 0.28], 0.95, climb_rate=0.5, amp=1.0)


@clip("fire_ads_auto", 1.45, False, "Full-auto burst from ADS (10 rounds, AK ~600 rpm).")
def fire_ads_auto(P, t):
    _ads_fire_pose(P, t, [0.06 + 0.1 * i for i in range(10)], 1.45, climb_rate=0.42, amp=0.95)


@clip("fire_crouch_ads_single", 0.60, False, "Single aimed shot from a crouched ADS stance.")
def fire_crouch_ads_single(P, t):
    _ads_fire_pose(P, t, [0.10], 0.60, crouch=True, climb_rate=0.4, amp=1.0, recoil_bob=0.012)


@clip("fire_crouch_ads_burst", 1.00, False, "Three-round aimed burst while crouched.")
def fire_crouch_ads_burst(P, t):
    _ads_fire_pose(P, t, [0.08, 0.18, 0.28], 1.00, crouch=True, climb_rate=0.48, amp=1.0)


# ---------------------------------------------------------------------------------------
# Hip / instinctive firing (bodycam-style close quarters)
# ---------------------------------------------------------------------------------------
HIP_POS = V((-0.060, -0.400, 1.360))
HIP_ANG = (30.0, -20.0, 20.0)


def _hip_fire_pose(P, t, shots, dur, crouch=False, amp=1.0, climb_rate=0.5, back_kick=0.014, pitch_kick=2.6):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    kick = 0.0
    climb_pitch = 0.0
    climb_yaw = 0.0
    trig = 0.0
    for i, ts in enumerate(shots):
        kick += recoil_kick(t, ts, amp, 0.026, 0.10)
        age = t - ts
        if age > 0:
            acc = smooth(clamp(age / 0.05)) * math.exp(-max(age - 0.05, 0) / 0.5)
            climb_pitch += climb_rate * acc * (1.0 + 0.12 * i)
            climb_yaw += climb_rate * 0.3 * acc * (1 if i % 2 == 0 else 0.5)
        if ts - 0.07 <= t <= ts + 0.04:
            if t < ts:
                trig = max(trig, smooth((t - (ts - 0.07)) / 0.055))
            else:
                trig = max(trig, 1.0 - smooth((t - ts) / 0.04))
    end_fade = smooth(clamp((dur - t) / (dur * 0.18)))
    kick *= end_fade; climb_pitch *= end_fade; climb_yaw *= end_fade; trig *= end_fade

    crouch_v = 0.30 if crouch else 0.06
    lean_v = 15.0 + (6.0 if crouch else 0.0)
    # bladed hip stance (less than ADS)
    recoil_body = pitch_kick * 0.75 * kick + climb_pitch * 0.55
    br = loop_noise(t, 4.0, seed=87) * 0.3
    P.body(hips_off=(0.0, 0.03 + 0.10 * crouch_v, -crouch_v + 0.0008 * br - 0.004 * kick),
           hips=(1.5 + lean_v * 0.15 + recoil_body * 0.3, -14.0, 0.0),
           spine=(lean_v * 0.2 + recoil_body * 0.35, -5.0, 0.0),
           spine1=(lean_v * 0.3 + recoil_body * 0.3, -6.0, 0.0),
           spine2=(lean_v * 0.2 + recoil_body * 0.25, -3.0, 0.0),
           neck=(2.0 + recoil_body * 0.2, 6.0, 0.0),
           head=(4.0 + recoil_body * 0.3, 5.0, 0.0))
    if crouch:
        P.leg("Left", V((0.165, -0.170, 0.118)), foot_yaw=-6.0, knee_pole=(0.26, -1.0, 0.0))
        P.leg("Right", V((-0.215, 0.160, 0.118)), foot_yaw=26.0, knee_pole=(-0.30, -1.0, 0.0))
    else:
        poses.plant_ads(P)
    pos = V((HIP_POS.x + 0.004 * math.sin(t * 31.0) * kick, HIP_POS.y + back_kick * (kick + climb_pitch * 0.25), HIP_POS.z + 0.003 * kick))
    ang = (HIP_ANG[0] - climb_yaw * 0.7, HIP_ANG[1] + pitch_kick * 0.55 * kick + climb_pitch * 0.8, HIP_ANG[2] + 1.6 * kick)
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(clamp(trig, 0.0, 1.0))


@clip("fire_hip_single", 0.45, False, "Single shot from the hip (instinctive, close quarters).")
def fire_hip_single(P, t):
    _hip_fire_pose(P, t, [0.08], 0.45, climb_rate=0.4)


@clip("fire_hip_auto", 1.35, False, "Hip-fire full-auto burst (11 rounds).")
def fire_hip_auto(P, t):
    _hip_fire_pose(P, t, [0.05 + 0.1 * i for i in range(11)], 1.35, climb_rate=0.45)


@clip("fire_crouch_hip_auto", 1.35, False, "Crouched hip-fire burst (11 rounds).")
def fire_crouch_hip_auto(P, t):
    _hip_fire_pose(P, t, [0.05 + 0.1 * i for i in range(11)], 1.35, crouch=True, climb_rate=0.42)


# ---------------------------------------------------------------------------------------
# ADS transitions (low ready <-> aim)
# ---------------------------------------------------------------------------------------
# End states of the low-ready <-> ADS blend (must match idle_lowready / poses.ads_body exactly)
_LOW = dict(crouch=0.025, hip_p=1.75, spine_p=2.0, spine1_p=4.0, spine2_p=2.0,
            hip_yaw=0.0, sp_yaw=0.0, sp1_yaw=0.0, sp2_yaw=0.0,
            neck=(-3.8, 0.0, 0.0), head=(-6.2, 0.0, 0.0), hips_y=0.10 * 0.025,
            clav_r=(0.0, 0.0, 0.0), clav_l=(0.0, 0.0, 0.0),
            fl=poses.FOOT_L.copy(), fr=poses.FOOT_R.copy(), yl=poses.FOOT_L_YAW, yr=poses.FOOT_R_YAW,
            pl=0.16, pr=-0.16)
_b = poses.ADS_BODY
_ADS = dict(crouch=_b["crouch"], hip_p=1.5 + _b["lean"] * 0.15, spine_p=_b["lean"] * 0.2,
            spine1_p=_b["lean"] * 0.3, spine2_p=_b["lean"] * 0.2,
            hip_yaw=_b["hip_yaw"], sp_yaw=_b["sp_yaw"], sp1_yaw=_b["sp1_yaw"], sp2_yaw=_b["sp2_yaw"],
            neck=_b["neck"], head=_b["head"], hips_y=0.03 + 0.10 * _b["crouch"] + _b.get("hips_dy", 0.0),
            clav_r=_b["shoulder_r"], clav_l=_b["shoulder_l"],
            fl=poses.ADS_FOOT_L.copy(), fr=poses.ADS_FOOT_R.copy(),
            yl=poses.ADS_FOOT_L_YAW, yr=poses.ADS_FOOT_R_YAW, pl=0.20, pr=-0.26)


def _lerp(a, b, u):
    if isinstance(a, (tuple, list)):
        return tuple(a[i] + (b[i] - a[i]) * u for i in range(len(a)))
    return a + (b - a) * u


def _foot_step(A, B, u, lift=0.045):
    """Move a foot from A to B while u goes 0..1, lifting it off the ground."""
    u = clamp(u)
    s = smooth(u)
    p = A.lerp(B, s)
    p.z = A.z + (B.z - A.z) * s + lift * math.sin(math.pi * u)
    return p


def _pose_blend_ads(P, u, move_l=0.0, move_r=0.0, sway=(0, 0, 0), br=0.0, hips_dy=None):
    """Interpolate body between low-ready (u=0) and ADS (u=1).

    move_l / move_r: 0..1 progress of the foot re-plant (0 = still at low-ready position,
    1 = at the bladed ADS position). Pass None to keep the feet pinned.
    """
    u = clamp(u)
    s = {k: _lerp(_LOW[k], _ADS[k], u) for k in _LOW}
    crouch = s["crouch"]
    hip_y = s["hips_y"]
    P.body(hips_off=(sway[0], hip_y, -crouch + 0.001 * br),
           hips=(s["hip_p"], s["hip_yaw"], 0.0),
           spine=(s["spine_p"], s["sp_yaw"], 0.0),
           spine1=(s["spine1_p"], s["sp1_yaw"], 0.0),
           spine2=(s["spine2_p"], s["sp2_yaw"], 0.0),
           neck=s["neck"], head=s["head"], clav_r=s["clav_r"], clav_l=s["clav_l"])
    ml = u if move_l is None else move_l
    mr = u if move_r is None else move_r
    fl = _foot_step(_LOW["fl"], _ADS["fl"], ml)
    fr = _foot_step(_LOW["fr"], _ADS["fr"], mr)
    yl = _lerp(_LOW["yl"], _ADS["yl"], smooth(ml))
    yr = _lerp(_LOW["yr"], _ADS["yr"], smooth(mr))
    pl = _lerp(_LOW["pl"], _ADS["pl"], u)
    pr = _lerp(_LOW["pr"], _ADS["pr"], u)
    P.leg("Left", fl, foot_yaw=yl, knee_pole=(pl, -1.0, 0.0))
    P.leg("Right", fr, foot_yaw=yr, knee_pole=(pr, -1.0, 0.0))
    return s


def _ads_target_weapon(P):
    """Weapon matrix for the ADS end pose (rear sight at eye relief in front of the eye)."""
    e = poses.ads_eye(P)
    R = rig_def.weapon_rot(poses.ADS_YAW, poses.ADS_PITCH, poses.ADS_ROLL)
    d = V(rig_def.mat_vec(R, (0, 1, 0)))
    rs_t = e + d * poses.ADS_EYE_RELIEF + V((poses.ADS_X_OFF, 0, -poses.ADS_DROP))
    return rig_def.anchor_matrix(rig_def.GUN_REAR_SIGHT, rs_t, poses.ADS_YAW, poses.ADS_PITCH, poses.ADS_ROLL)


def _low_weapon(P):
    return P.frame_delta("Spine2") @ rig_def.weapon_matrix(poses.LOWREADY_POS, *poses.LOWREADY_ANG)


def _mat_blend(M0, M1, u):
    t = M0.translation.lerp(M1.translation, u)
    q = M0.to_quaternion().slerp(M1.to_quaternion(), u)
    M = q.to_matrix().to_4x4()
    M.translation = t
    return M


# Offsets along the raise/lower path, in world metres and degrees.  They route the
# stock around the operator instead of interpolating it through the collar.
_ADS_PATH = Track([
    (0.0, (0, 0, 0, 0, 0, 0)),
    (.035/.32, (0, 0, 0, 0, 0, 0)),
    (.06/.32, (-.000845, -.002295, .000247, 1.946, .258, -3.552)),
    (.065/.32, (-.000845, -.002295, .000247, 1.946, .258, -3.552)),
    ((2/30)/.32, (-.00392164, -.00827692, .00020862, 1.97784, .28825, -3.52353)),
    (.10/.32, (-.01248, .00045, -.00558, 6.78, 4.85, .77)),
    (.14/.32, (.00518, -.00466, .00609, 14.57, .98, 1.14)),
    (.18/.32, (-.00972, .00126, .00031, 14.99, 6.72, -3.64)),
    (.215/.32, (-.01386, -.00823, .01028, 11.46, 12.47, -1.5)),
    (.22/.32, (-.00922, -.00118, .00019, 14.41, 13.06, -2.15)),
    (.23/.32, (-.00302, -.00671, -.0106, 16.65, 20.94, -4.87)),
    ((7/30)/.32, (-.0024774, -.0286656, -.0101556, 13.2056, 28.9474, -7.9756)),
    (.235/.32, (-.006, -.008, -.010, 12, 25, -4)),
    (.24/.32, (-.00542, -.00865, -.01262, 14.37, 24.23, -2.71)),
    (.2425/.32, (-.00346, -.00803, -.01133, 14.08, 24.51, -9.44)),
    (.245/.32, (-.00460, -.00691, -.00892, -3.51, 21.17, -3.48)),
    (.25/.32, (.002, 0, -.014, 0, 18, -2)),
    ((8/30)/.32, (-.0050370, -.0232407, -.0041852, -7.4074, 10.5926, -11.8102)),
    (.27/.32, (-.011, -.017, .002, -8, 10, -13)),
    (1.0, (0, 0, 0, 0, 0, 0)),
])
# The reverse clip has a different frame grid; these keys keep the baked
# interpolation clear of the torso, not just the procedural sample poses.
_ADS_PATH_OUT = Track(_ADS_PATH.keys + [
    (1.0 - (2/30)/.30, (-.0200829, -.0008720, -.0033589, -5.4430, 23.4001, -2.0618)),
    (1.0 - (3/30)/.30, (-.0215827, -.0119175, .0277143, 26.7333, 25.4321, -10.3891)),
    (1.0 - (6/30)/.30, (-.0111719, .0000715, -.0047156, 7.3570, 4.5633, .7974)),
    (1.0 - (7/30)/.30, (-.0062853, -.0080732, -.0002239, 2.3366, .6291, -3.2027)),
])


def _ads_transition_grip(P, Wm, progress, u):
    # Avoid the support ring finger cutting through the fore-end during baked interpolation.
    curls = {"Thumb": (12.5, 8.0, 4.5 * (1.0 - u)),
             "Ring": (38.5, 41.6, 26.2 + 6.0 * math.sin(math.pi * progress))}
    P.grip_left(Wm, curls=curls)


def _ads_transition_weapon(P, progress, lowered=False):
    """Evaluate the raise/lower weapon path at normalized progress."""
    u = smoother(clamp(progress))
    M = _mat_blend(_low_weapon(P), _ads_target_weapon(P), u)
    x, y, z, yaw, pitch, roll = (_ADS_PATH_OUT if lowered else _ADS_PATH).at(progress)
    rot = (Quaternion((0, 0, 1), math.radians(yaw)) @
           Quaternion((1, 0, 0), math.radians(pitch)) @
           Quaternion((0, 1, 0), math.radians(roll)))
    Wm = (rot @ M.to_quaternion()).to_matrix().to_4x4()
    Wm.translation = M.translation + V((x, y, z))
    return Wm


@clip("ads_in", 0.32, False, "Raise the rifle from low-ready to aim down sights (with a short stance step).",
      tags=["transition"])
def ads_in(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    dur = 0.32
    u = smoother(clamp(t / dur))
    # feet re-plant mid-way: left foot first, right foot follows
    ml = smooth(clamp((t - 0.03) / 0.17))
    mr = smooth(clamp((t - 0.12) / 0.19))
    _pose_blend_ads(P, u, move_l=ml, move_r=mr)
    progress = clamp(t / dur)
    Wm = _ads_transition_weapon(P, progress)
    P.rig.pose_pos_rot("Weapon", Wm.translation, Wm.to_3x3())
    P.grip_right(Wm)
    _ads_transition_grip(P, Wm, progress, u)
    P.trigger_finger(0.0)


@clip("ads_out", 0.30, False, "Lower the rifle from ADS back to low-ready (stance opens up again).",
      tags=["transition"])
def ads_out(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    dur = 0.30
    w = smoother(clamp(t / dur))
    u = 1.0 - w
    # feet step back to the low-ready stance, right foot first
    ml = 1.0 - smooth(clamp((t - 0.14) / 0.16))
    mr = 1.0 - smooth(clamp((t - 0.02) / 0.16))
    _pose_blend_ads(P, u, move_l=ml, move_r=mr)
    progress = 1.0 - clamp(t / dur)
    Wm = _ads_transition_weapon(P, progress, lowered=True)
    P.rig.pose_pos_rot("Weapon", Wm.translation, Wm.to_3x3())
    P.grip_right(Wm)
    _ads_transition_grip(P, Wm, progress, u)
    P.trigger_finger(0.0)


# ---------------------------------------------------------------------------------------
# gameplay events (shot times) for the firing clips
# ---------------------------------------------------------------------------------------
def _set_events(name, times, kind="shot"):
    if name in CLIP_META:
        CLIP_META[name]["events"] = [(float(t), kind) for t in times]
    fn = ONESHOT_CLIPS.get(name)
    if fn is not None:
        fn.clip_events = [(float(t), kind) for t in times]


_set_events("fire_ads_single", [0.10])
_set_events("fire_ads_burst", [0.08, 0.18, 0.28])
_set_events("fire_ads_auto", [0.06 + 0.1 * i for i in range(10)])
_set_events("fire_crouch_ads_single", [0.10])
_set_events("fire_crouch_ads_burst", [0.08, 0.18, 0.28])
_set_events("fire_hip_single", [0.08])
_set_events("fire_hip_auto", [0.05 + 0.1 * i for i in range(11)])
_set_events("fire_crouch_hip_auto", [0.05 + 0.1 * i for i in range(11)])
