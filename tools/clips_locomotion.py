"""Locomotion clips: idle / walk / run / sprint + ADS strafes, crouch movement.

All clips are authored at 30 fps. Each clip is a function `f(P, t)` that poses the
`Poser P` at time t (seconds); `anim_core.bake_action` samples it.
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
from anim_core import (bell, clamp, ease_in, ease_out, lerp, loop_noise, loop_noise0, pulse, remap,  # noqa: E402
                       smooth, smooth_noise, smoother, vlerp, window)
from rig_solver import euler_quat  # noqa: E402
from stance import Gait, foot_cycle, leg_phase  # noqa: E402

X0 = rig_def.X0
V = Vector

Z_ANKLE = 0.118


# ---------------------------------------------------------------------------------------
# shared: planted idle / breathing
# ---------------------------------------------------------------------------------------
def _idle_sway(t, period, amp=1.0, seed=1):
    return (amp * 0.006 * loop_noise0(t, period, seed=11),
            amp * 0.004 * loop_noise0(t, period, seed=12),
            amp * 0.0025 * loop_noise0(t, period, seed=13))


# ---------------------------------------------------------------------------------------
# Hips-based locomotion for the lower body, weapon carried by upper body
# ---------------------------------------------------------------------------------------
def _locomotion_body(P, t, gait, crouch_extra=0.0):
    """Gait hips + legs; returns dict with bob/swx/pyaw used by the upper body."""
    g = gait
    ph = (t / g.period) % 1.0
    w = 2 * math.pi * ph
    bob = -g.bob * math.cos(2 * w) - 0.25 * g.bob
    swx = g.sway * math.sin(w)
    pyaw = g.hip_yaw * math.cos(w)
    proll = g.hip_roll * math.sin(w)
    crouch = g.crouch + crouch_extra
    P.body(hips_off=(swx, 0.10 * crouch, -crouch + bob), hips=(g.lean * 0.35 + 1.0, pyaw, proll),
           spine=(g.lean * 0.30, -pyaw * 0.30, -proll * 0.30),
           spine1=(g.lean * 0.22, -pyaw * 0.40, -proll * 0.25),
           spine2=(g.lean * 0.12, -pyaw * 0.25, 0),
           neck=(-g.lean * 0.30, pyaw * 0.45, 0), head=(-g.lean * 0.30, pyaw * 0.35, -proll * 0.22))
    feet = g.foot_positions(t)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        pos, yaw, pitch, roll = feet[side]
        P.leg(side, pos, foot_yaw=yaw, foot_pitch=pitch, foot_roll=roll, knee_pole=(0.15 * sgn, -1.0, 0.0))
    return dict(bob=bob, swx=swx, pyaw=pyaw, proll=proll, ph=ph, w=w)


# ---------------------------------------------------------------------------------------
# Rifle carried in low-ready during locomotion (upper body stabilised vs hips)
# ---------------------------------------------------------------------------------------
def _carry_rifle(P, sway_w=(0.0, 0.0, 0.0), pos=None, ang=None, frame="Spine2", trigger=0.0):
    Wm = P.weapon_attached(V(pos) if pos is not None else poses.LOWREADY_POS,
                           *(ang if ang is not None else poses.LOWREADY_ANG), frame=frame)
    if any(sway_w):
        # apply additive rotation around weapon origin
        base = rig_def.weapon_matrix(V(pos) if pos is not None else poses.LOWREADY_POS,
                                     *(ang if ang is not None else poses.LOWREADY_ANG))
        D = P.frame_delta(frame)
        R = rig_def.weapon_rot(*[(sway_w[i] + (ang if ang is not None else poses.LOWREADY_ANG)[i]) for i in range(3)])
        M = Matrix.Identity(4)
        for i in range(3):
            for j in range(3):
                M[i][j] = R[i][j]
            M[i][3] = base.translation[i]
        Wm = D @ M
        P.rig.pose_pos_rot("Weapon", Wm.translation, Wm.to_3x3())
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(trigger)
    return Wm


# =======================================================================================
# CLIPS
# =======================================================================================
LOOP_CLIPS = {}
ONESHOT_CLIPS = {}
CLIP_ORDER = []          # registration order across all clip modules
CLIP_META = {}


def register_clip(name, fn, duration, loop=True, desc="", events=None, tags=None):
    """Register a clip function with metadata.

    fn(P, t) poses the Poser at time t (seconds).
    events: list of (time, event_name) for gameplay sync (mag_out, shot, ...).
    """
    fn.clip_name = name
    fn.clip_duration = duration
    fn.clip_loop = loop
    fn.clip_desc = desc
    fn.clip_events = list(events or [])
    fn.clip_tags = list(tags or [])
    (LOOP_CLIPS if loop else ONESHOT_CLIPS)[name] = fn
    if name not in CLIP_META:
        CLIP_ORDER.append(name)
    CLIP_META[name] = dict(name=name, duration=float(duration), loop=bool(loop), desc=desc,
                           events=list(events or []), tags=list(tags or []))
    return fn


def clip(name, duration, loop=True, desc="", events=None, tags=None):
    def deco(fn):
        register_clip(name, fn, duration, loop=loop, desc=desc, events=events, tags=tags)
        return fn
    return deco


# ---------------------------------------------------------------------------------------
@clip("idle_lowready", 4.0, True, "Standing, rifle held low-ready; breathing sway.")
def idle_lowready(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 4.0
    sw = _idle_sway(t, per, 1.0, seed=1)
    br = loop_noise0(t, per, seed=21)
    bob = 0.0025 * br
    poses.neutral_body(P, crouch=0.025, bob=bob, swx=sw[0], swy=sw[1], sp_pitch=-0.6 * br,
                       lean=5.0, sp1_pitch=3.0, sp2_pitch=2.0, look_pitch=-2.0, look_yaw=1.2 * loop_noise0(t, per, 5))
    poses.plant_stand(P)
    Wm = P.weapon_attached(poses.LOWREADY_POS, *poses.LOWREADY_ANG, frame="Spine2")
    # small weapon breathing drift
    Wm = P.weapon_attached(V(poses.LOWREADY_POS) + V((0, 0, 0.004 * br)), poses.LOWREADY_ANG[0] + 0.8 * loop_noise0(t, per, 31),
                           poses.LOWREADY_ANG[1] + 1.0 * loop_noise0(t, per, 32), poses.LOWREADY_ANG[2] + 0.8 * loop_noise0(t, per, 33), frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)


@clip("idle_ads", 4.0, True, "Aiming down sights, standing; controlled breathing.")
def idle_ads(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 4.0
    br = loop_noise0(t, per, seed=41)
    yaw = 0.35 * loop_noise0(t, per, 42)
    pitch = 0.30 * br + 0.12 * loop_noise0(t, per, 43)
    Wm, rs, d = poses.ads_pose(P, sway=(0.0015 * loop_noise0(t, per, 44), 0, 0.0015 * br), bob=0.0012 * br, yaw=yaw, pitch=pitch,
                               trigger=0.0)
    P.trigger_finger(0.0)


# ---------------------------------------------------------------------------------------
def _walk_gait(period=1.10, stride=1.30, crouch=0.03, lift=0.075, bob=0.020, lean=4.5):
    return Gait(period=period, stride=stride, stance_frac=0.62, lift=lift, bob=bob, sway=0.022,
                lean=lean, hip_yaw=5.0, hip_roll=3.2, crouch=crouch)


@clip("walk_lowready", 1.10, True, "Low-ready walk cycle (in place).")
def walk_lowready(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    g = _walk_gait()
    info = _locomotion_body(P, t, g)
    # weapon: low-ready, stabilised with slight double-frequency sway
    w = info["w"]
    sway_yaw = 2.2 * math.sin(w + 0.6)
    sway_pitch = 1.6 * math.sin(2 * w + 0.3)
    sway_roll = 1.8 * math.sin(w + 1.3)
    # Carry slightly forward during the walk to clear the torso throughout the gait.
    pos = V(poses.LOWREADY_POS) + V((0.004 * math.sin(w), -0.015, 0.007 * math.cos(2 * w)))
    Wm = P.weapon_attached(pos, poses.LOWREADY_ANG[0] + sway_yaw, poses.LOWREADY_ANG[1] + sway_pitch,
                           poses.LOWREADY_ANG[2] + sway_roll, frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)


@clip("walk_ads", 1.10, True, "ADS walk / strafe cycle (in place).")
def walk_ads(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 1.10
    g = Gait(period=per, stride=0.95, stance_frac=0.62, lift=0.060, bob=0.014, sway=0.018,
             lean=0.0, hip_yaw=4.0, hip_roll=2.8, crouch=0.0)
    ph = (t / per) % 1.0
    w = 2 * math.pi * ph
    b = poses.ADS_BODY
    # The ADS upper body stays RIGID (same angles as poses.ads_body): only the stride bob moves it
    # vertically, so the shoulder pocket keeps its exact position under the stock (no sliding).
    bob = -g.bob * math.cos(2 * w) - 0.25 * g.bob
    P.body(hips_off=(0.0, 0.03 + 0.10 * b["crouch"] + b["hips_dy"], -b["crouch"] + bob),
           hips=(1.5 + b["lean"] * 0.15, b["hip_yaw"], 0.0),
           spine=(b["lean"] * 0.2, b["sp_yaw"], 0.0),
           spine1=(b["lean"] * 0.3, b["sp1_yaw"], 0.0),
           spine2=(b["lean"] * 0.2, b["sp2_yaw"], 0.0),
           neck=b["neck"], head=b["head"], clav_r=b["shoulder_r"], clav_l=b["shoulder_l"])
    feet = g.foot_positions(t)
    for side in ("Left", "Right"):
        pos, yaw, pitch, roll = feet[side]
        # bladed ADS stance: left foot forward, right foot turned out
        if side == "Left":
            pos = V((pos.x, pos.y - 0.165, pos.z)); yaw = poses.ADS_FOOT_L_YAW; pole = (0.20, -1.0, 0.0)
        else:
            pos = V((pos.x - 0.02, pos.y + 0.155, pos.z)); yaw = poses.ADS_FOOT_R_YAW; pole = (-0.26, -1.0, 0.0)
        P.leg(side, pos, foot_yaw=yaw, foot_pitch=pitch, foot_roll=roll * 0.5, knee_pole=pole)
    Wm, rs, d = poses.ads_weapon(P, sway=(0.0012 * math.sin(w + 0.5), 0, 0.001 * math.cos(2 * w)),
                                 yaw=poses.ADS_YAW + 0.25 * math.sin(w + 0.4),
                                 pitch=poses.ADS_PITCH + 0.2 * math.cos(2 * w))
    P.grip_right(Wm)
    P.grip_left(Wm, curls=poses.ADS_LEFT_CURL)
    P.trigger_finger(0.0)


# ---------------------------------------------------------------------------------------
def _run_arm_free_swing(P, t, period, amp=1.0, elbows=95.0, side="Left", phase=0.5, shoulder_pump=0.0,
                        lean=10.0, hand_curl=(70, 80, 50), gun_hand_side="Right"):
    """Pump one arm like a runner (free arm). The arm swings opposite to the same-side leg."""
    ph = ((t / period) + phase) % 1.0
    w = 2 * math.pi * ph
    sgn = 1.0 if side == "Left" else -1.0
    # forward swing means hand moves to -Y
    fwd = math.cos(w)  # +1 forward, -1 back
    # shoulder pitch: rotate arm about +X? forward swing = top forward (-Y) = positive pitch in euler_quat
    sh_pitch = lean * 0.6 + 34.0 * amp * fwd
    sh_yaw = -sgn * (6.0 + 4.0 * amp * fwd)   # slight inward
    P.rig.set_delta(f"{side}Clav", euler_quat(pitch=4.0 * fwd * amp, yaw=-sgn * 3.0 * fwd * amp))
    # upper arm: set absolute direction from shoulder: swing forward/back and slightly out
    S = P.rig.pos(f"{side}Arm")
    # direction: from shoulder toward elbow; forward=-Y, down=-Z, out=+sgn X
    pitch_rad = math.radians(sh_pitch)
    # angle from straight-down: 0 = hanging, 90 = horizontal forward
    a = math.radians(62.0 - 26.0 * amp * fwd + lean * 0.4)  # baseline arm angle from straight-down
    # Let's define arm direction in the YZ plane: down & forward: elbow = S + L*(0, -sin(a), -cos(a)) + out
    out = 0.10 * sgn
    dir_u = V((out * 0.4, -math.sin(a) * 0.78, -math.cos(a) * 0.78 + 0.10)).normalized()
    # elbow flexion depends on swing: more when forward
    flex = elbows * (0.66 + 0.22 * (0.5 + 0.5 * fwd)) * amp
    # upper arm orientation: rotate rest bone direction (along +X for L) to dir_u
    P.rig.orient_y(f"{side}Arm", dir_u)
    E = P.rig.pos(f"{side}Arm") + dir_u * P.rig.length[f"{side}Arm"]
    # forearm: from elbow toward wrist: continue with flex: rotate dir_u by flex about axis perpendicular to plane (X axis * -sgn)
    # plane normal is X-ish: bending forearm forward (toward -Y/up)
    bend_axis = V((sgn, 0, 0)) if side == "Left" else V((sgn, 0, 0))
    # elbow bends so the forearm goes from pointing down to pointing forward/up: rotate dir_u by -flex about +X for left arm
    q = Quaternion(V((1, 0, 0)), math.radians(-flex)) if True else None
    # for the right arm rotating about +X by -flex also brings the forearm forward/up (same world axis) -> use sign by testing
    dir_f = (q @ dir_u).normalized()
    # keep the forearm from crossing the body: tilt inwards a bit (yaw)
    yawq = Quaternion(V((0, 0, 1)), math.radians(sgn * -12.0 * (0.5 + 0.5 * fwd)))
    dir_f = (yawq @ dir_f).normalized()
    P.rig.orient_y(f"{side}ForeArm", dir_f)
    Wp = P.rig.pos(f"{side}ForeArm") + dir_f * P.rig.length[f"{side}ForeArm"]
    # hand: continues the forearm, slightly curled toward the body
    dir_h = (Quaternion(V((1, 0, 0)), math.radians(sgn * 0.0)) @ dir_f).normalized()
    P.rig.orient_y(f"{side}Hand", dir_h)
    P.hands.curl_fingers(side, dict(Index=(hand_curl[0] - 10, hand_curl[1] - 8, hand_curl[2]), Middle=hand_curl, Ring=hand_curl, Pinky=hand_curl, Thumb=(24, 16, 10)))


def _run_body(P, t, period, lean=12.0, stride_yaw=6.0, bob=0.03, swx=0.012, crouch=0.05, rise=0.012):
    """Running torso + hips motion (no legs). Returns phase info."""
    ph = (t / period) % 1.0
    w = 2 * math.pi * ph
    # vertical: two bounces per stride cycle
    b = -bob * math.cos(2 * w) - bob * 0.35
    sx = swx * math.sin(w)
    pyaw = stride_yaw * math.cos(w)
    proll = 3.0 * math.sin(w)
    P.body(hips_off=(sx, 0.04, -crouch + b), hips=(lean * 0.5 + 2.0, pyaw, proll),
           spine=(lean * 0.25, -pyaw * 0.35, -proll * 0.35), spine1=(lean * 0.2, -pyaw * 0.5, -proll * 0.3),
           spine2=(lean * 0.12, -pyaw * 0.25, 0), neck=(-lean * 0.35, pyaw * 0.6, 0), head=(-lean * 0.3, pyaw * 0.45, -proll * 0.25))
    return dict(w=w, ph=ph, bob=b, pyaw=pyaw, proll=proll)


RUN_FOOT_L = V((0.125, 0.0, Z_ANKLE))
RUN_FOOT_R = V((-0.155, 0.0, Z_ANKLE))


def _run_legs(P, t, period, stride=1.9, lift=0.24, stance=0.36, xl=0.125, xr=-0.155, base_y=0.02):
    res = {}
    for side, off, x, yaw0 in (("Left", 0.0, xl, -4.0), ("Right", 0.5, xr, 4.0)):
        p = leg_phase(t, period, off)
        y, z, pitch, roll = foot_cycle(p, stride, stance, lift)
        # running: toes hang down, higher knee lift; foot pitches with shin
        pos = V((x, base_y + y, Z_ANKLE + z))
        if p >= stance:
            u = (p - stance) / (1.0 - stance)
            # pull the heel up behind during early swing
            z += 0.045 * math.sin(math.pi * min(1.0, u * 1.6)) if u < 0.62 else 0.0
            pitch = pitch * 1.15 + 18.0 * bell(min(1.0, u * 1.4))
        res[side] = (pos, yaw0, pitch)
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        pos, yaw0, pitch = res[side]
        P.leg(side, pos, foot_yaw=yaw0, foot_pitch=pitch, knee_pole=(0.05 * sgn, -1.0, 0.0))


@clip("run_lowready", 0.68, True, "Run cycle holding the rifle in low-ready (in place).")
def run_lowready(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 0.68
    info = _run_body(P, t, per, lean=15.0, stride_yaw=7.0, bob=0.035, swx=0.014, crouch=0.06)
    _run_legs(P, t, per, stride=1.95, lift=0.25, stance=0.36)
    w = info["w"]
    # weapon held low-ready, angled across the body, rocking with the stride
    pos = V(poses.RUN_POS) + V((0.004 * math.sin(w), 0, 0.010 * math.cos(2 * w)))
    ang = (poses.RUN_ANG[0] + 1.5 * math.sin(w + 0.4), poses.RUN_ANG[1] + 1.5 * math.cos(2 * w),
           poses.RUN_ANG[2] + 1.5 * math.sin(w + 1.0))
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)


@clip("sprint", 0.58, True, "Full sprint: rifle up at high-ready, left arm pumping.")
def sprint(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 0.58
    info = _run_body(P, t, per, lean=22.0, stride_yaw=9.0, bob=0.04, swx=0.016, crouch=0.075)
    _run_legs(P, t, per, stride=2.25, lift=0.30, stance=0.34)
    w = info["w"]
    # Right hand keeps the rifle tucked high & diagonal across the chest
    pos = V(poses.SPRINT_POS) + V((0.004 * math.sin(w), 0, 0.015 * math.cos(2 * w)))
    ang = (poses.SPRINT_ANG[0] + 0.3 * math.sin(w + 0.3), poses.SPRINT_ANG[1] + 0.45 * math.cos(2 * w + 0.4),
           poses.SPRINT_ANG[2] + 2.75 * math.sin(w + 1.1))
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm, curls=dict(Index=(36, 50, 30), Middle=(66, 80, 48), Ring=(68, 82, 50), Pinky=(70, 84, 52), Thumb=(22, 14, 8)))
    P.trigger_finger(0.0, extended=True)  # finger off the trigger, along the receiver
    # left arm pumps
    _run_arm_free_swing(P, t, per, amp=0.80, elbows=92.0, side="Left", phase=0.0, hand_curl=(78, 86, 55))


@clip("walk_crouch", 1.30, True, "Tactical crouch-walk holding the rifle low-ready (in place).")
def walk_crouch(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 1.30
    g = Gait(period=per, stride=0.95, stance_frac=0.66, lift=0.055, bob=0.016, sway=0.018, lean=14.0,
             hip_yaw=4.5, hip_roll=3.0, crouch=0.26)
    info = _locomotion_body(P, t, g)
    w = info["w"]
    # extra forward torso lean typical of a crouch walk
    P.rig.set_delta("Spine1", euler_quat(pitch=10.0, yaw=0.6 * math.sin(w), roll=0.0))
    pos = V(poses.CROUCHREADY_POS) + V((0.004 * math.sin(w), 0, 0.008 * math.cos(2 * w)))
    ang = (poses.CROUCHREADY_ANG[0] + 2.6 * math.sin(w + 0.6), poses.CROUCHREADY_ANG[1] + 1.8 * math.cos(2 * w),
           poses.CROUCHREADY_ANG[2] + 2.2 * math.sin(w + 1.2))
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)


@clip("idle_crouch", 4.0, True, "Crouched tactical idle with rifle low-ready.")
def idle_crouch(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 4.0
    br = loop_noise0(t, per, seed=51)
    sw = _idle_sway(t, per, 1.0, seed=5)
    poses.neutral_body(P, crouch=0.30, bob=0.0018 * br, swx=sw[0], swy=sw[1], sp_pitch=-0.5 * br,
                       lean=15.0, sp1_pitch=8.0, sp2_pitch=4.0, look_pitch=-4.0, look_yaw=1.0 * loop_noise0(t, per, 7))
    poses.plant_stand(P, foot_l=poses.CROUCH_FOOT_L, foot_r=poses.CROUCH_FOOT_R,
                      yaw_l=poses.CROUCH_FOOT_L_YAW, yaw_r=poses.CROUCH_FOOT_R_YAW,
                      pole_l=0.30, pole_r=-0.30)
    pos = V(poses.CROUCHREADY_POS) + V((0, 0, 0.003 * br))
    ang = (poses.CROUCHREADY_ANG[0] + 0.7 * loop_noise0(t, per, 31), poses.CROUCHREADY_ANG[1] + 0.8 * br,
           poses.CROUCHREADY_ANG[2] + 0.6 * loop_noise0(t, per, 33))
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)


@clip("idle_ads_crouch", 4.0, True, "Crouched ADS hold.")
def idle_ads_crouch(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 4.0
    br = loop_noise0(t, per, seed=61)
    Wm, rs, d = poses.ads_pose(P, sway=(0.0012 * loop_noise0(t, per, 62), 0, 0.0016 * br), bob=0.001 * br,
                               yaw=0.3 * loop_noise0(t, per, 63), pitch=0.28 * br, ads_crouch=True, trigger=0.0)
    P.trigger_finger(0.0)


@clip("walk_ads_crouch", 1.30, True, "Crouch-walk while aiming down sights (in place).")
def walk_ads_crouch(P, t):
    P.rig.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    per = 1.30
    g = Gait(period=per, stride=0.85, stance_frac=0.66, lift=0.05, bob=0.014, sway=0.012,
             lean=0.0, hip_yaw=3.6, hip_roll=2.4, crouch=0.0)
    ph = (t / per) % 1.0
    w = 2 * math.pi * ph
    b = poses.ADS_BODY
    # same crouch deltas as poses.ads_body(ads_crouch=True): +0.28 crouch, +6 deg lean
    crouch = b["crouch"] + 0.28
    lean = b["lean"] + 6.0
    bob = -g.bob * math.cos(2 * w) - 0.25 * g.bob
    P.body(hips_off=(0.0, 0.03 + 0.10 * crouch + b["hips_dy"], -crouch + bob),
           hips=(1.5 + lean * 0.15, b["hip_yaw"], 0.0),
           spine=(lean * 0.2, b["sp_yaw"], 0.0),
           spine1=(lean * 0.3, b["sp1_yaw"], 0.0),
           spine2=(lean * 0.2, b["sp2_yaw"], 0.0),
           neck=b["neck"], head=b["head"], clav_r=b["shoulder_r"], clav_l=b["shoulder_l"])
    feet = g.foot_positions(t)
    for side in ("Left", "Right"):
        pos, yaw, pitch, roll = feet[side]
        if side == "Left":
            pos = V((pos.x, pos.y - 0.165, pos.z)); yaw = poses.ADS_FOOT_L_YAW; pole = (0.24, -1.0, 0.0)
        else:
            pos = V((pos.x - 0.02, pos.y + 0.155, pos.z)); yaw = poses.ADS_FOOT_R_YAW; pole = (-0.30, -1.0, 0.0)
        P.leg(side, pos, foot_yaw=yaw, foot_pitch=pitch, foot_roll=roll * 0.5, knee_pole=pole)
    Wm, rs, d = poses.ads_weapon(P, sway=(0.0012 * math.sin(w + 0.5), 0, 0.001 * math.cos(2 * w)),
                                 yaw=poses.ADS_CROUCH_YAW + 0.25 * math.sin(w + 0.4),
                                 pitch=poses.ADS_CROUCH_PITCH + 0.2 * math.cos(2 * w), ads_crouch=True)
    P.grip_right(Wm)
    P.grip_left(Wm, curls=poses.ADS_LEFT_CURL)
    P.trigger_finger(0.0)
