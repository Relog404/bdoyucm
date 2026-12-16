"""Reload clips (7 variants) + reload helpers.

Bodycam-style reload model (from the v0.8 research):
  * calm / stressed states: stressed clips are slower, hunched, shaky and fumble
  * tactical reload (mag stowed, chambered round stays) vs empty reload (mag + bolt rack)
  * speed reload (old magazine dropped)
  * crouch reload

Every clip starts and ends in the low-ready idle pose so the clips can be chained
with `idle_lowready` in-game. Reload clips expose `clip_events` (shot-style events the
game can use to sync prop swaps / sounds).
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
from anim_core import Track, bell, clamp, ease_in, ease_out, lerp, loop_noise, pulse, smooth, smooth_noise, smoother, window  # noqa: E402
from clips_locomotion import ONESHOT_CLIPS, LOOP_CLIPS, register_clip  # noqa: E402
from pose_kit import rot_x_deg  # noqa: E402
from rig_solver import euler_quat  # noqa: E402

V = Vector

# ---------------------------------------------------------------------------------------
# Reload working stance (calibrated: calib_reload2/3 + rk renders)
# ---------------------------------------------------------------------------------------
RELOAD_POS = V((-0.1226, -0.1776, 1.3971))
RELOAD_ANG = (69.8, 21.8, 4.2)
RELOAD_CROUCH = 0.10
RELOAD_LEAN = 15.0
RELOAD_LOOK = 20.0

# Rack stance: rifle a bit higher & more upright so the charging handle is easy to reach
RACK_POS = V((-0.085, -0.233, 1.379))
RACK_ANG = (81.3, 20.4, 14.5)

# fingers relax while the left hand travels between two holds (fraction of uncurl at mid)
MID_OPEN = 0.55
# mid-flight finger tilt (world axes) per hand segment: lifts the fingers over the receiver
SEG_FLIFT = {"over->guard": (0.0, 0.0, 1.5)}
SIDE_FRAC = 0.55
SEG_ARC_LOCAL = {"side->bolt0": (0.0, 0.12, 0.16), "mag_seated->side": (0.0, -0.10, 0.04)}
SEG_OPEN = {"side->bolt0": 0.95, "guard->mag_grab": 1.0, "mag_seated->guard": 1.0}

# hand grasp on a magazine (calibrated)
MAG_GRAB_LOCAL = V((0.0, 0.118, -0.085))
MAG_F = V((0.55, 0.25, 0.79)).normalized()
MAG_D = V((-0.80, 0.35, 0.45)).normalized()
MAG_WRIST_LOCAL = MAG_GRAB_LOCAL - MAG_F * 0.085 - MAG_D * 0.02
MAG_BOTTOM_LOCAL = V((0.0, 0.118, -0.165))

# pouch holding the spare magazine (rest space, attached to Spine1)
POUCH = V((0.065, -0.275, 1.310))
POUCH_ANG = (10.0, -5.0, 15.0)

# front catch of the magazine well: rocking pivot for insert / removal (gun-local)
MAG_PIVOT = V((0.0, 0.150, 0.006))
MAG_OUT_OFF = V((0.0, 0.030, -0.090))
MAG_OUT_ROT = 14.0
MAG_WELL_OFF = V((0.0, 0.006, -0.030))
MAG_WELL_ROT = 24.0

# mid-point offsets of the carried-magazine bezier (world axes, metres) — tuned so the
# old/new magazine arcs in front of the chest instead of through it
CARRY_OLD_CTRL = (-0.140, -0.120, 0.160)
CARRY_FRESH_CTRL = (-0.100, -0.140, -0.060)

# dropped (speed reload) magazine: initial velocity in WORLD axes, m/s (+X left, -Y forward).
# It has to leave the well forward/left of the body, not straight down through the belly.
DROP_VEL_W = (0.80, -0.60, 0.0)

# bolt / charging handle (gun-local). Grasp calibrated so neither the palm nor the
# curled fingers cut the receiver while the charging handle is pulled back.
BOLT_TRAVEL = 0.072
BOLT_F = V((0.79, 0.58, -0.21)).normalized()
BOLT_D = V((0.13, 0.18, 0.97)).normalized()
BOLT_DEPTH = 0.041
BOLT_DOFF = 0.048
BOLT_GRASP_OFF = V((-0.014, 0.0, 0.004))     # gun-local: a touch inward so the thumb clears the receiver
BOLT_WRIST_OFF = -BOLT_F * BOLT_DEPTH + BOLT_D * BOLT_DOFF + BOLT_GRASP_OFF

# runtime tuning overrides (used by the offline calibrators; empty in normal runs)
_TUNE = {}

# curls presets
CURL_GUARD = dict(rig_def.CURL_L)
CURL_MAG = dict(Index=(30.4, 38.4, 22.4), Middle=(33.6, 41.6, 24.0), Ring=(35.2, 43.2, 25.6), Pinky=(36.8, 44.8, 27.2), Thumb=(20.8, 14.4, 8.0))
CURL_MAG_SLAP = dict(Index=(14, 18, 10), Middle=(16, 20, 12), Ring=(18, 22, 14), Pinky=(20, 24, 16), Thumb=(16, 12, 8))
CURL_BOLT = dict(Index=(46.8, 52.7, 30.6), Middle=(51.0, 56.1, 34.0), Ring=(52.7, 57.8, 35.7), Pinky=(40.8, 44.6, 28.1), Thumb=(17.0, 11.0, 6.5))
CURL_OPEN = dict(Index=(10, 12, 6), Middle=(12, 14, 8), Ring=(14, 16, 10), Pinky=(16, 18, 12), Thumb=(12, 8, 4))
# relaxed grip used as the left hand comes off the charging handle
BOLT_CURL_OPEN = dict(Index=(28, 32, 18), Middle=(32, 36, 20), Ring=(34, 38, 22), Pinky=(36, 40, 24), Thumb=(20, 14, 8))


# ---------------------------------------------------------------------------------------
# matrix helpers
# ---------------------------------------------------------------------------------------
def _R(yaw, pitch, roll):
    m = Matrix(rig_def.rot_z(math.radians(yaw))) @ Matrix(rot_x_deg(pitch)) @ Matrix(rig_def.rot_y(math.radians(roll)))
    return m.to_4x4()


def gun_frame(Wm, off=(0, 0, 0), rot=(0, 0, 0), pivot=None):
    """Frame = Wm @ T(off) @ [Pivot] @ R(rot) in gun-local axes."""
    T = Matrix.Translation(V(off))
    R = _R(*rot) if any(rot) else Matrix.Identity(4)
    if pivot is not None:
        Pv = Matrix.Translation(V(pivot))
        R = Pv @ R @ Pv.inverted()
    return Wm @ T @ R


def pouch_frame(D1, off=(0.0, 0.0, 0.0)):
    """Spine1-attached frame whose magazine grab point sits at POUCH (+off, rest axes)."""
    R = _R(*POUCH_ANG)
    p = (POUCH + V(off)) - (R.to_3x3() @ MAG_GRAB_LOCAL)
    M = R.copy()
    M.translation = p
    return D1 @ M


def frame_blend(A, B, u):
    t = A.translation.lerp(B.translation, u)
    q = A.to_quaternion().slerp(B.to_quaternion(), u)
    M = q.to_matrix().to_4x4()
    M.translation = t
    return M


def bezier_frame(A, B, ctrl, u):
    """Quadratic bezier for the position, slerp for the orientation."""
    a = A.translation
    b = B.translation
    p = a * (1 - u) ** 2 + ctrl * 2 * u * (1 - u) + b * u * u
    q = A.to_quaternion().slerp(B.to_quaternion(), smooth(u))
    M = q.to_matrix().to_4x4()
    M.translation = p
    return M


# ---------------------------------------------------------------------------------------
# hand states: (wrist_world, f_world, d_world, curls, pole)
# ---------------------------------------------------------------------------------------
def hs(wrist, f, d, curls, pole):
    f = V(f)
    d = V(d)
    fl = f.length
    f = f / fl if fl > 1e-9 else V((0, -1, 0))
    d = d - f * d.dot(f)
    dl = d.length
    d = d / dl if dl > 1e-9 else V((1, 0, 0))
    return (V(wrist), f, d, curls, V(pole))


def hs_blend(A, B, u, lift=(0, 0, 0), open_mid=0.0, f_lift=(0, 0, 0)):
    w = A[0].lerp(B[0], u)
    b = 4.0 * u * (1.0 - u)
    if any(lift):
        w = w + V(lift) * b
    f = A[1].lerp(B[1], u)
    d = A[2].lerp(B[2], u)
    if any(f_lift):
        # tilt the fingers (world axes) at mid-flight — e.g. lift them over the receiver
        f = f + V(f_lift) * b
        d = d + V((0.0, 0.0, 1.0)) * max(0.0, V(f_lift).z) * b * 0.5
    # open_mid: the fingers uncurl while the hand travels between two holds (0..1)
    op = 1.0 - open_mid * 4.0 * u * (1.0 - u)
    curls = {}
    for k in A[3]:
        ca, cb = A[3][k], B[3].get(k, A[3][k])
        curls[k] = tuple((ca[i] + (cb[i] - ca[i]) * u) * op for i in range(3))
    pole = A[4].lerp(B[4], u)
    return hs(w, f, d, curls, pole)


def hs_from_frame(frame, grab_local, f_local, d_local, curls, pole, depth, doff):
    """Hand gripping a point: wrist = grasp - F*depth + D*doff (all in frame space)."""
    R = frame.to_3x3()
    wrist = frame @ (V(grab_local) - V(f_local) * depth + V(d_local) * doff)
    return hs(wrist, R @ V(f_local), R @ V(d_local), curls, pole)


def _apply_hand(P, side, state):
    wrist, f, d, curls, pole = state
    r = P.rig
    r.ik2(f"{side}Arm", f"{side}ForeArm", wrist, pole=pole)
    P.hands.apply_hand(side, wrist, f, d)
    P.hands.curl_fingers(side, curls)


# ---------------------------------------------------------------------------------------
# attachments
# ---------------------------------------------------------------------------------------
POLE_GUARD = V((0.75, 0.35, -0.55))
POLE_MAG = V((0.50, 0.60, -0.40))
POLE_POUCH = V((0.75, 0.40, -0.45))
POLE_WELL = V((0.80, 0.25, -0.45))
POLE_OVER = V((0.82, 0.42, -0.32))
POLE_RETURN = V((0.80, 0.25, -0.40))
POLE_BOLT = V((0.0, -0.60, 0.80))     # gun-local: elbow up and back (clears the receiver)


def att_guard(P, c):
    W = c["Wm"]
    g = rig_def.GRIP_L
    R = W.to_3x3()
    return hs(W @ V(g["wrist"]), R @ V(g["F"]), R @ V(g["D"]), CURL_GUARD, POLE_GUARD)


MAG_DEPTH = 0.068
MAG_DOFF = -0.066


def att_mag_frame(P, c, frame, curls=None):
    return hs_from_frame(frame, MAG_GRAB_LOCAL, MAG_F, MAG_D, curls or CURL_MAG, POLE_MAG, MAG_DEPTH, MAG_DOFF)


def att_mag_at(P, c, frame):
    """Hand on the magazine at a specific frame (pouch / well / seated)."""
    return hs_from_frame(frame, MAG_GRAB_LOCAL, MAG_F, MAG_D, CURL_MAG, POLE_MAG, MAG_DEPTH, MAG_DOFF)


def att_bolt(P, c, pull, curls=None):
    W = c["Wm"]
    R = W.to_3x3()
    knob = V(rig_def.GUN_BOLT_HANDLE) + V((0.0, -BOLT_TRAVEL * pull, 0.0))
    wrist = knob - BOLT_F * BOLT_DEPTH + BOLT_D * BOLT_DOFF + BOLT_GRASP_OFF
    return hs(W @ wrist, R @ BOLT_F, R @ BOLT_D, curls or CURL_BOLT, R @ POLE_BOLT)


OVER_WRIST_LOCAL = V((0.120, 0.180, 0.160))
OVER_F = V((0.79, 0.58, -0.21)).normalized()
OVER_D = V((0.13, 0.18, 0.97)).normalized()
OVER_POLE_LOCAL = V((0.0, -0.20, 1.00))    # gun-local: elbow above the receiver, clear of it


SIDE_WRIST_LOCAL = V((-0.010, 0.150, 0.190))
SIDE_F = V((0.80, -0.27, 0.21)).normalized()
SIDE_D = V((-0.01, 0.36, 0.96))
SIDE_POLE_LOCAL = V((0.0, -0.30, 0.88))


def att_side(P, c, curls=None):
    """Left hand on the LEFT side of the receiver, halfway between the magazine well
    and the charging handle (it goes around the magazine, not through it)."""
    W = c["Wm"]
    R = W.to_3x3()
    d = V(SIDE_D) - SIDE_F * V(SIDE_D).dot(SIDE_F)
    return hs(W @ SIDE_WRIST_LOCAL, R @ SIDE_F, R @ d.normalized(), curls or BOLT_CURL_OPEN,
              R @ SIDE_POLE_LOCAL)


def att_over(P, c, curls=None):
    """Left hand just off the charging handle, on the way back to the handguard
    (does not cross in front of the face / receiver)."""
    W = c["Wm"]
    R = W.to_3x3()
    return hs(W @ OVER_WRIST_LOCAL, R @ OVER_F, R @ OVER_D, curls or BOLT_CURL_OPEN, R @ OVER_POLE_LOCAL)


# ---------------------------------------------------------------------------------------
# spec builder
# ---------------------------------------------------------------------------------------
def make_spec(
    dur,
    t_ready, t_grab, t_rel, t_out, t_pouch, t_fresh, t_well, t_ins, t_seat,
    t_guard, t_lower_start,
    mode="stow",               # "stow" or "drop"
    rack=None,                 # dict(start=, grab=, pull=, full=, rel=, ret=) or None
    rack_slip=None,            # (t_slip, t_regrab) fumble during the bolt pull
    ins_fumble=None,           # (t_hit, t_bounce, t_retry) fumble during the insert
    stress=0.0,
    crouch_base=0.025,
    crouch_work=RELOAD_CROUCH,
    lean_work=RELOAD_LEAN,
    glance=False,
    seed=1,
    lift=(0.0, 0.0, 0.0),      # rest-space offset + angle delta of the reload hold (crouched clips)
    pouch_off=(0.0, 0.0, 0.0),  # rest-space offset of the spare-mag pouch (crouched clips)
    fresh_ctrl=CARRY_FRESH_CTRL,  # bezier control offset for the fresh mag on its way to the well
):
    s = dict(dur=dur, t_ready=t_ready, t_grab=t_grab, t_rel=t_rel, t_out=t_out, t_pouch=t_pouch,
             t_fresh=t_fresh, t_well=t_well, t_ins=t_ins, t_seat=t_seat, t_guard=t_guard,
             t_lower_start=t_lower_start, mode=mode, rack=rack, rack_slip=rack_slip,
             ins_fumble=ins_fumble, stress=stress, crouch_base=crouch_base,
             crouch_work=crouch_work, lean_work=lean_work, glance=glance, seed=seed, lift=tuple(lift),
             pouch_off=tuple(pouch_off), fresh_ctrl=tuple(fresh_ctrl))
    lift = tuple(lift)

    # ---- body tracks -------------------------------------------------------------
    look0 = -2.0
    keys_look = [(0.0, look0), (t_ready * 0.55, look0 + (2.0 if glance else RELOAD_LOOK * 0.55)),
                 (t_ready * 0.9, RELOAD_LOOK + 2.0 * stress)]
    if glance:
        keys_look = [(0.0, look0), (0.10, look0 + 1.0), (0.18, 3.0), (0.26, RELOAD_LOOK + 2.0 * stress)]
    keys_look += [(t_seat + 0.05, RELOAD_LOOK + 2.0 * stress),
                  (t_lower_start + 0.05, RELOAD_LOOK * 0.75),
                  (min(dur - 0.05, t_lower_start + 0.42), look0)]
    s["look"] = Track(keys_look)

    keys_crouch = [(0.0, crouch_base), (t_ready, crouch_base + crouch_work - 0.025),
                   (t_rel + 0.1, crouch_base + crouch_work - 0.015),
                   (t_ins + 0.05 * (t_seat - t_ins), crouch_base + crouch_work + 0.012 + 0.02 * stress),
                   (t_seat + 0.15, crouch_base + crouch_work - 0.010),
                   (t_lower_start, crouch_base + crouch_work - 0.02),
                   (dur, crouch_base)]
    s["crouch"] = Track(keys_crouch)

    keys_lean = [(0.0, 5.0), (t_ready, lean_work), (t_out, lean_work + 1.5),
                 (t_ins, lean_work + 2.5 + 3.0 * stress), (t_seat + 0.12, lean_work + 0.5),
                 (t_lower_start, lean_work - 1.0), (dur, 5.0)]
    s["lean"] = Track(keys_lean)

    # ---- weapon tracks -----------------------------------------------------------
    steps = 0.0
    # the working hold (and the rack hold) can be shifted up/closer for the crouched clip
    RL_POS = RELOAD_POS + V(lift)
    RL_ANG = (RELOAD_ANG[0] + lift[3] if len(lift) > 3 else RELOAD_ANG[0], RELOAD_ANG[1], RELOAD_ANG[2])
    RK_POS = RACK_POS + V(lift[:3])
    wp = [(0.0, poses.LOWREADY_POS), (0.055, poses.LOWREADY_POS + V((0, 0.004, -0.012))),
          (t_ready, RL_POS)]
    wa = [(0.0, poses.LOWREADY_ANG), (0.055, (poses.LOWREADY_ANG[0] - 2.0, poses.LOWREADY_ANG[1] - 2.0, poses.LOWREADY_ANG[2])),
          (t_ready, RL_ANG)]
    # small settling bump when the rifle arrives in the reload hold
    # mid-point of the low-ready -> reload hold raise: the rifle comes UP toward the chest
    # first (it hangs at belt height in low-ready, so the direct line would cut the belly)
    t_mid_in = 0.055 + (t_ready - 0.055) * 0.5
    wp.append((t_mid_in, poses.LOWREADY_POS.lerp(RELOAD_POS, 0.5) + V((0.0, -0.06, 0.04))))
    wa.append((t_mid_in, tuple(poses.LOWREADY_ANG[i] + (RELOAD_ANG[i] - poses.LOWREADY_ANG[i]) * 0.5 for i in range(3))))
    wp.append((t_ready + 0.07, RL_POS + V((0, 0.003, -0.004))))
    wp.append((t_ready + 0.16, RL_POS))
    wa.append((t_ready + 0.07, (RL_ANG[0] + 1.2, RL_ANG[1] - 1.5, RL_ANG[2])))
    wa.append((t_ready + 0.16, RL_ANG))
    # ... and the same arc on the way back down to low-ready
    t_mid_out = t_lower_start + (dur - 0.04 - t_lower_start) * 0.5
    wp.append((t_mid_out, RELOAD_POS.lerp(poses.LOWREADY_POS, 0.5) + V((0.0, -0.06, 0.04))))
    wa.append((t_mid_out, tuple(RELOAD_ANG[i] + (poses.LOWREADY_ANG[i] - RELOAD_ANG[i]) * 0.5 for i in range(3))))
    if rack is not None:
        wp += [(rack["start"], RL_POS), (rack["grab"], RK_POS), (rack["rel"] + 0.02, RK_POS)]
        wa += [(rack["start"], RL_ANG), (rack["grab"], RACK_ANG), (rack["rel"] + 0.02, RACK_ANG),
               (rack["rel"] + 0.10, (RACK_ANG[0] - 1.5, RACK_ANG[1] - 2.0, RACK_ANG[2]))]
        wp.append((rack["rel"] + 0.10, RK_POS + V((0, 0.004, -0.008))))
    wp += [(t_lower_start, RL_POS), (dur - 0.04, poses.LOWREADY_POS), (dur, poses.LOWREADY_POS)]
    wa += [(t_lower_start, RL_ANG), (dur - 0.04, poses.LOWREADY_ANG), (dur, poses.LOWREADY_ANG)]
    s["wpos"] = Track(sorted(wp, key=lambda k: k[0]))
    s["wang"] = Track(sorted(wa, key=lambda k: k[0]))

    # ---- hand segments -----------------------------------------------------------
    segs = []
    t_lift_grab = t_grab - 0.16 - 0.04 * stress
    segs.append((0.0, t_ready - 0.05, "guard", "guard", None))
    segs.append((t_ready - 0.05, t_grab, "guard", "mag_grab", (-0.01, 0.14, -0.25)))
    segs.append((t_grab, t_rel - 0.07, "mag_grab", "mag_grab", None))
    segs.append((t_rel - 0.07, t_out, "mag_grab", "mag_grab", None))
    if mode == "stow":
        segs.append((t_out, t_pouch, "mag_grab", "mag_grab", (-0.03, -0.07, 0.01)))
        segs.append((t_pouch, t_fresh, "mag_pouch", "fresh", (0.0, -0.01, -0.005)))
    else:
        segs.append((t_out - 0.01, t_fresh, "mag_grab", "fresh", (-0.02, -0.07, 0.03)))
    if ins_fumble is not None:
        t_hit, t_bounce, t_retry = ins_fumble
        segs.append((t_fresh, t_well, "fresh", "fresh", (-0.02, -0.06, 0.03)))
        segs.append((t_well, t_hit, "fresh", "fresh", None))
        segs.append((t_hit, t_bounce, "fresh", "fresh", None))
        segs.append((t_bounce, t_retry, "fresh", "fresh", None))
        segs.append((t_retry, t_seat, "fresh", "fresh", None))
    else:
        segs.append((t_fresh, t_well, "fresh", "fresh", (-0.02, -0.06, 0.03)))
        segs.append((t_well, t_seat, "fresh", "fresh", None))
    if rack is None:
        segs.append((t_seat, t_seat + 0.10, "mag_seated", "mag_seated", None))
        segs.append((t_seat + 0.10, t_guard, "mag_seated", "guard", (-0.04, 0.14, -0.20)))
        segs.append((t_guard, dur, "guard", "guard", None))
    else:
        segs.append((t_seat, rack["start"], "mag_seated", "mag_seated", None))
        t_side = rack["start"] + SIDE_FRAC * (rack["grab"] - rack["start"])
        segs.append((rack["start"], t_side, "mag_seated", "side", (-0.03, -0.02, 0.03)))
        segs.append((t_side, rack["grab"], "side", "bolt0", (0.0, 0.0, 0.04)))  # lift tuned below
        segs.append((rack["grab"], rack["pull"], "bolt0", "bolt0", None))
        segs.append((rack["pull"], rack["full"], "bolt0", "bolt1", None))
        segs.append((rack["full"], rack["rel"], "bolt1", "bolt1", None))
        segs.append((rack["rel"], rack["rel"] + 0.09, "bolt1", "over", (0.0, 0.0, 0.015)))
        segs.append((rack["rel"] + 0.09, rack["ret"], "over", "guard", (0.0, 0.06, 0.06)))
        segs.append((rack["ret"], dur, "guard", "guard", None))
    s["segs"] = segs

    # ---- magazine slide-out (gun-local) ------------------------------------------
    # u from 0..1 over (t_rel, t_out)
    s["t_lift_grab"] = t_lift_grab
    return s


# ---------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------
def _seg_at(segs, t):
    for (t0, t1, a, b, arc) in segs:
        if t0 <= t < t1:
            u = (t - t0) / max(t1 - t0, 1e-6)
            return a, b, clamp(u), arc
    # past the end -> last state
    t0, t1, a, b, arc = segs[-1]
    return b, b, 1.0, arc


def _slide_u(spec, t):
    """0..1 progress of the magazine sliding out of the well."""
    return smooth(clamp((t - spec["t_rel"]) / max(spec["t_out"] - spec["t_rel"], 1e-6)))


def _insert_u(spec, t):
    if t <= spec["t_ins"]:
        return 0.0
    if t >= spec["t_seat"]:
        return 1.0
    if spec["ins_fumble"] is None:
        return smooth((t - spec["t_ins"]) / (spec["t_seat"] - spec["t_ins"]))
    t_hit, t_bounce, t_retry = spec["ins_fumble"]
    if t < t_hit:
        return 0.46 * smooth((t - spec["t_ins"]) / (t_hit - spec["t_ins"]))
    if t < t_bounce:
        return 0.46 - 0.24 * smooth((t - t_hit) / (t_bounce - t_hit))
    if t < t_retry:
        return 0.22 + 0.06 * smooth((t - t_bounce) / (t_retry - t_bounce))
    return 0.28 + 0.72 * smooth((t - t_retry) / (spec["t_seat"] - t_retry))


def _insert_lat(spec, t):
    """Lateral (gun-local X) offset of the fresh mag while fumbling."""
    if spec["ins_fumble"] is None:
        return 0.0
    t_hit, t_bounce, t_retry = spec["ins_fumble"]
    keys = [(spec["t_ins"], 0.0), (t_hit, 0.0), (t_bounce, 0.014), (t_retry, 0.012), (t_retry + 0.10, 0.0), (spec["t_seat"], 0.0)]
    return Track(keys).at(t)


def _mag_frame(spec, t, Wm, D1):
    """Frame of the OLD (seated) magazine, or None when it is gone."""
    if t < spec["t_rel"]:
        return Wm
    if t < spec["t_out"]:
        u = _slide_u(spec, t)
        off = MAG_OUT_OFF * u
        rot = MAG_OUT_ROT * u
        return gun_frame(Wm, off, (0, rot, 0), pivot=MAG_PIVOT)
    rel_frame = gun_frame(Wm, MAG_OUT_OFF, (0, MAG_OUT_ROT, 0), pivot=MAG_PIVOT)
    if spec["mode"] == "drop":
        tau = t - spec["t_rel"]
        # free-fall out of the well, tumbling (velocity is given in world axes)
        fall = V((0.0, 0.0, -0.5 * 5.2 * tau * tau))
        woff = V(DROP_VEL_W) * tau + fall
        loff = Wm.to_3x3().inverted() @ woff
        f = gun_frame(Wm, MAG_OUT_OFF + loff,
                      (6.0 * tau * 40.0, MAG_OUT_ROT + 60.0 * tau * 2.0, 25.0 * tau * 2.0))
        return f
    tp = spec["t_pouch"]
    po = spec.get("pouch_off", (0.0, 0.0, 0.0))
    if t < tp:
        u = (t - spec["t_out"]) / max(tp - spec["t_out"], 1e-6)
        B = pouch_frame(D1, po)
        ctrl = (rel_frame.translation + B.translation) * 0.5 + V(CARRY_OLD_CTRL)
        return bezier_frame(rel_frame, B, ctrl, u)
    return pouch_frame(D1, po)


def _fresh_frame(spec, t, Wm, D1):
    """Frame of the FRESH magazine, or None when it is not out yet."""
    if t < spec["t_fresh"] - 0.015:
        return None
    A = pouch_frame(D1, spec.get("pouch_off", (0.0, 0.0, 0.0)))
    well = gun_frame(Wm, MAG_WELL_OFF, (0, MAG_WELL_ROT, 0), pivot=MAG_PIVOT)
    if t < spec["t_well"]:
        u = smooth(clamp((t - (spec["t_fresh"] - 0.015)) / max(spec["t_well"] - spec["t_fresh"] + 0.015, 1e-6)))
        ctrl = (A.translation + well.translation) * 0.5 + V(spec.get("fresh_ctrl", CARRY_FRESH_CTRL))
        return bezier_frame(A, well, ctrl, u)
    if t < spec["t_ins"]:
        # hover at the well, with a tiny wobble for stressed clips
        wob = 0.004 * spec["stress"] * math.sin((t - spec["t_well"]) * 26.0)
        return gun_frame(Wm, MAG_WELL_OFF + V((wob, 0, 0.004 * spec["stress"] * math.sin((t - spec["t_well"]) * 19.0))),
                         (0, MAG_WELL_ROT, 0), pivot=MAG_PIVOT)
    if t >= spec["t_seat"]:
        return Wm
    u = _insert_u(spec, t)
    lat = _insert_lat(spec, t)
    off = MAG_WELL_OFF * (1 - u)
    off.x += lat
    rot = MAG_WELL_ROT * (1 - u)
    # tiny seat bounce
    return gun_frame(Wm, off, (0, rot, 0), pivot=MAG_PIVOT)


def reload_at(P, t, spec):
    r = P.rig
    r.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)

    stress = spec["stress"]
    seed = spec["seed"]
    dur = spec["dur"]

    # ---- body ------------------------------------------------------------------
    crouch = spec["crouch"].at(t)
    lean = spec["lean"].at(t)
    look = spec["look"].at(t)
    tw = window(t, 0.0, dur, 0.40, 0.40)
    br = 0.5 * smooth_noise(t, seed=seed + 3, rate=0.7) * tw
    # torso yaw offsets + stress tension fade in/out so the clip starts and ends in the exact
    # idle_lowready body pose
    P.body(hips_off=(0.003 * br + 0.002 * stress * tw * smooth_noise(t, seed=seed + 5, rate=5.0), 0.10 * crouch,
                     -crouch + 0.002 * br),
           hips=(lean * 0.35,
                 3.0 * tw * pulse(clamp((t - spec["t_grab"]) / max(dur - spec["t_grab"], 1e-6)), 0.35, 0.7)
                 - 2.0 * stress * tw * smooth_noise(t, seed=seed + 7, rate=3.0), 0.0),
           spine=(lean * 0.4, 2.0 * tw, 0.0),
           spine1=(lean * 0.2 + 3.0 + 2.0 * tw + 1.0 * stress * tw, 2.0 * tw, 0.0),
           spine2=(2.0 + 1.5 * stress * tw, 1.0 * tw, 0.0),
           neck=(-3.0 + look * 0.4, 0.0, 0.0),
           head=(-5.0 + look * 0.6, 0.5 * tw * math.sin(t * 0.5), 0.0))
    poses.plant_stand(P, foot_l=spec.get("foot_l", poses.FOOT_L), foot_r=spec.get("foot_r", poses.FOOT_R),
                      yaw_l=spec.get("yaw_l", poses.FOOT_L_YAW), yaw_r=spec.get("yaw_r", poses.FOOT_R_YAW))

    # ---- weapon ----------------------------------------------------------------
    wpos = V(spec["wpos"].at(t))
    wang = spec["wang"].at(t)
    wang = (wang[0], wang[1], wang[2])
    # jolts: mag release, slide-out stop, seat, bolt release
    def jolt(t0, amp, per=0.16, tau=0.09):
        dt = t - t0
        if dt <= 0:
            return 0.0
        return amp * math.exp(-dt / tau) * math.sin(2 * math.pi * dt / per)
    jpos = V((0, 0, -0.004 * jolt(spec["t_rel"], 1.0) - 0.003 * jolt(spec["t_out"], 1.0) - 0.004 * jolt(spec["t_seat"], 1.4)))
    jang = (1.5 * jolt(spec["t_rel"], 1.0) - 1.2 * jolt(spec["t_seat"], 1.4), -1.2 * jolt(spec["t_out"], 1.0) + 1.0 * jolt(spec["t_seat"], 1.4), 0.8 * jolt(spec["t_rel"], 1.0))
    if spec["ins_fumble"] is not None:
        jang = (jang[0] + 2.0 * jolt(spec["ins_fumble"][0], 1.0), jang[1] - 1.6 * jolt(spec["ins_fumble"][0], 1.0), jang[2])
    if spec["rack"] is not None:
        rc = spec["rack"]
        jpos += V((0, 0, 0.005 * jolt(rc["full"], 1.0, 0.14, 0.08) + 0.006 * jolt(rc["rel"], 1.5, 0.12, 0.07)))
        jang = (jang[0] + 2.5 * jolt(rc["full"], 1.0, 0.14, 0.08) + 3.0 * jolt(rc["rel"], 1.5, 0.12, 0.07),
                jang[1] + 1.8 * jolt(rc["rel"], 1.2, 0.12, 0.07), jang[2])
    # stress tremble + breathing
    if stress > 0:
        tr = 0.55 * stress * tw
        jang = (jang[0] + tr * smooth_noise(t, seed=seed + 11, rate=6.0),
                jang[1] + tr * smooth_noise(t, seed=seed + 12, rate=7.0),
                jang[2] + 0.6 * tr * smooth_noise(t, seed=seed + 13, rate=5.0))
        jpos += V((0.0008 * stress * tw * smooth_noise(t, seed=seed + 14, rate=6.0), 0, 0.0008 * stress * tw * smooth_noise(t, seed=seed + 15, rate=6.5)))
    jpos += V((0.0, 0.0, 0.0015 * br))

    Wm = P.weapon_attached(wpos + jpos, wang[0] + jang[0], wang[1] + jang[1], wang[2] + jang[2], frame="Spine2")
    D1 = P.frame_delta("Spine1")

    # ---- right hand ------------------------------------------------------------
    P.grip_right(Wm)
    # trigger finger: extended to press the mag catch paddle before the mag releases
    press = window(t, spec["t_rel"] - 0.16, spec["t_rel"] + 0.07, 0.07, 0.06)
    idx_relaxed = tuple(rig_def.CURL_R["Index"])
    idx_ext = (6.0, 8.0, 5.0)
    P.hands.curl_fingers("Right", dict(Index=tuple(idx_relaxed[i] + (idx_ext[i] - idx_relaxed[i]) * press for i in range(3))))
    # mag catch paddle
    P.part_in_gun("Weapon_MagRelease", (0.0, 0.0, 0.0), (0.0, 24.0 * press, 0.0), pivot=(0.0, 0.066, -0.020))

    # ---- bolt -------------------------------------------------------------------
    bolt_pull = 0.0
    if spec["rack"] is not None:
        rc = spec["rack"]
        if t >= rc["pull"] and t < rc["rel"]:
            if spec["rack_slip"] is not None and t >= spec["rack_slip"][0]:
                t_slip, t_regrab = spec["rack_slip"]
                if t < t_regrab:
                    bolt_pull = 0.52
                else:
                    u = smooth((t - t_regrab) / max(rc["full"] - t_regrab, 1e-6))
                    bolt_pull = 0.52 + 0.48 * u
            else:
                bolt_pull = 0.55 * smooth((t - rc["pull"]) / max(rc["full"] - rc["pull"], 1e-6)) if spec["rack_slip"] is not None else smooth((t - rc["pull"]) / max(rc["full"] - rc["pull"], 1e-6))
        elif t >= rc["rel"]:
            u = clamp((t - rc["rel"]) / 0.045)
            bolt_pull = 1.0 - smooth(u)
    P.part_in_gun("Weapon_Bolt", (0.0, -BOLT_TRAVEL * bolt_pull, 0.0), (0, 0, 0))

    # ---- magazines ---------------------------------------------------------------
    mf = _mag_frame(spec, t, Wm, D1)
    ff = _fresh_frame(spec, t, Wm, D1)
    mag_local = P._gun_local_rest("Weapon_Mag")
    seated = True
    # old magazine visibility
    mag_scale = 1.0
    if spec["mode"] == "drop":
        tau = t - spec["t_rel"]
        if tau > 0.17:
            mag_scale = 0.001
    else:
        if t >= spec["t_pouch"] - 0.02:
            mag_scale = 0.001
    if mf is not None and mag_scale > 0.5:
        if t < spec["t_rel"]:
            pass  # seated (reset_parts already puts it there)
        else:
            P.mag_pose(mf @ mag_local)
    P.set_part_scale("Weapon_Mag", mag_scale)

    # fresh magazine visibility
    fresh_scale = 0.001
    if ff is not None:
        if t < spec["t_seat"]:
            fresh_scale = 1.0
            P.fresh_mag_pose(ff @ mag_local)
        else:
            # seated: hand over to the seated magazine at the exact same frame
            fresh_scale = 0.001
            P.mag_pose(ff @ mag_local)
            P.set_part_scale("Weapon_Mag", 1.0)
    P.set_part_scale("Weapon_MagB", fresh_scale)

    # ---- left hand ----------------------------------------------------------------
    po = spec.get("pouch_off", (0.0, 0.0, 0.0))
    a, b, u, arc = _seg_at(spec["segs"], t)
    if _TUNE.get("arc"):
        arc = _TUNE["arc"].get(f"{a}->{b}", arc)
    fl = SEG_FLIFT.get(f"{a}->{b}", (0.0, 0.0, 0.0))
    mo = SEG_OPEN.get(f"{a}->{b}", MID_OPEN)
    segkey = f"{a}->{b}"
    if segkey in SEG_ARC_LOCAL:
        # lift expressed in gun-local axes (rotates with the rifle)
        arc = tuple(V(arc or (0, 0, 0)) + Wm.to_3x3() @ V(SEG_ARC_LOCAL[segkey]))
    if segkey in _TUNE.get("arc_local", {}):
        arc = tuple(V(arc or (0, 0, 0)) + Wm.to_3x3() @ V(_TUNE["arc_local"][segkey]))
    ue = smooth(u)

    def att(name):
        if name == "guard":
            return att_guard(P, {"Wm": Wm})
        if name == "mag_grab":
            # the hand follows the old magazine (in gun / sliding / carried / at pouch)
            if mf is None:
                mf2 = _mag_frame(spec, min(t, spec["t_out"]), Wm, D1)
            else:
                mf2 = mf
            return att_mag_at(P, None, mf2)
        if name == "mag_pouch":
            return att_mag_at(P, None, pouch_frame(D1, po))
        if name == "mag_seated":
            return att_mag_at(P, None, Wm)
        if name == "fresh":
            if ff is None:
                ff2 = pouch_frame(D1, po)
            else:
                ff2 = ff
            return att_mag_at(P, None, ff2)
        if name == "bolt0":
            return att_bolt(P, {"Wm": Wm}, 0.0)
        if name == "bolt1":
            return att_bolt(P, {"Wm": Wm}, 1.0)
        if name == "clear":
            return att_clear(P, {"Wm": Wm})
        if name == "side":
            return att_side(P, {"Wm": Wm})
        if name == "over":
            return att_over(P, {"Wm": Wm})
        return att_guard(P, {"Wm": Wm})

    A = att(a)
    B = att(b)
    if a == b and arc is None:
        state = B
    else:
        state = hs_blend(A, B, ue if a != b else 0.0, lift=arc or (0, 0, 0), open_mid=mo, f_lift=fl)
    # hand-on-bolt: pull state must follow the actual bolt_pull
    if spec["rack"] is not None and t >= spec["rack"]["pull"] and t < spec["rack"]["rel"] + 0.09:
        if a in ("bolt0", "bolt1") or b in ("bolt0", "bolt1"):
            if b in ("bolt0", "bolt1"):
                state = att_bolt(P, {"Wm": Wm}, bolt_pull)
                # open the fingers as the bolt is released
                rel_open = clamp((t - spec["rack"]["rel"]) / 0.07)
                if rel_open > 0:
                    state = hs(state[0], state[1], state[2], CURL_OPEN, state[4])
            elif a == "bolt1" and b == "over":
                state = hs_blend(att_bolt(P, {"Wm": Wm}, bolt_pull), att_over(P, {"Wm": Wm}), ue, lift=arc)
    # stressed: hand tremble (not on the handguard hold: it only needs to be steady there)
    if stress > 0 and not (a == b == "guard"):
        w = state[0]
        w = w + V((0.0012 * stress * tw * smooth_noise(t, seed=seed + 21, rate=7.0),
                   0.0012 * stress * tw * smooth_noise(t, seed=seed + 22, rate=6.0),
                   0.0012 * stress * tw * smooth_noise(t, seed=seed + 23, rate=6.5)))
        state = (w, state[1], state[2], state[3], state[4])
    _apply_hand(P, "Left", state)


# ---------------------------------------------------------------------------------------
# clip registration
# ---------------------------------------------------------------------------------------
def _reload_fn(spec):
    def fn(P, t):
        reload_at(P, t, spec)
    fn.spec = spec
    return fn


def _events(spec):
    ev = [(spec["t_rel"], "mag_release"), (spec["t_out"], "mag_out"), (spec["t_seat"], "mag_seat")]
    if spec["mode"] == "stow":
        ev.append((spec["t_pouch"], "mag_stow"))
    else:
        ev.append((spec["t_rel"] + 0.12, "mag_drop"))
    ev.append((spec["t_fresh"], "mag_grab"))
    if spec["rack"] is not None:
        ev.append((spec["rack"]["pull"], "bolt_pull"))
        ev.append((spec["rack"]["rel"], "bolt_release"))
    if spec["ins_fumble"] is not None:
        ev.append((spec["ins_fumble"][0], "ins_fumble"))
    return sorted(ev)


# =======================================================================================
# 1. calm tactical reload (mag stowed, chambered round stays -> no rack)
# =======================================================================================
_spec_calm_tac = make_spec(
    dur=3.00, t_ready=0.30, t_grab=0.50, t_rel=0.58, t_out=0.80, t_pouch=1.12, t_fresh=1.24,
    t_well=1.74, t_ins=1.80, t_seat=2.04, t_guard=2.42, t_lower_start=2.58,
    mode="stow", rack=None, stress=0.0, seed=101)

# 2. calm empty reload (stow + bolt rack)
_spec_calm_empty = make_spec(
    dur=3.42, t_ready=0.30, t_grab=0.50, t_rel=0.58, t_out=0.80, t_pouch=1.12, t_fresh=1.24,
    t_well=1.72, t_ins=1.78, t_seat=2.02,
    t_guard=2.95, t_lower_start=3.02,
    mode="stow",
    rack=dict(start=2.06, grab=2.28, pull=2.36, full=2.50, rel=2.60, ret=2.90),
    stress=0.0, seed=102)

# 3. calm speed reload (drop the old mag, fresh from pouch, bolt rack)
_spec_calm_speed = make_spec(
    dur=2.72, t_ready=0.24, t_grab=0.38, t_rel=0.44, t_out=0.52, t_pouch=0.52, t_fresh=0.72,
    t_well=1.10, t_ins=1.16, t_seat=1.36,
    t_guard=2.24, t_lower_start=2.32,
    mode="drop",
    rack=dict(start=1.40, grab=1.60, pull=1.66, full=1.80, rel=1.90, ret=2.20),
    stress=0.0, seed=103)

# 4. stressed tactical reload (fumble at pouch, misses the mag well once)
_spec_stressed_tac = make_spec(
    dur=3.92, t_ready=0.38, t_grab=0.62, t_rel=0.72, t_out=0.98, t_pouch=1.40, t_fresh=1.62,
    t_well=2.24, t_ins=2.30, t_seat=2.76,
    t_guard=3.28, t_lower_start=3.44,
    mode="stow", rack=None,
    ins_fumble=(2.505, 2.585, 2.635),
    stress=1.0, seed=104, glance=True)

# 5. stressed empty reload (insert fumble + bolt slip)
_spec_stressed_empty = make_spec(
    dur=4.46, t_ready=0.38, t_grab=0.62, t_rel=0.72, t_out=0.98, t_pouch=1.40, t_fresh=1.62,
    t_well=2.24, t_ins=2.30, t_seat=2.76,
    t_guard=3.94, t_lower_start=4.04,
    mode="stow",
    rack=dict(start=2.80, grab=3.04, pull=3.12, full=3.44, rel=3.56, ret=3.90),
    rack_slip=(3.26, 3.38),
    ins_fumble=(2.505, 2.585, 2.635),
    stress=1.0, seed=105, glance=True)

# 6. stressed speed reload (drop, pouch fumble, insert fumble, rack)
_spec_stressed_speed = make_spec(
    dur=3.24, t_ready=0.28, t_grab=0.42, t_rel=0.48, t_out=0.56, t_pouch=0.56, t_fresh=0.84,
    t_well=1.40, t_ins=1.46, t_seat=1.90,
    t_guard=2.76, t_lower_start=2.84,
    mode="drop",
    rack=dict(start=1.94, grab=2.14, pull=2.20, full=2.34, rel=2.44, ret=2.72),
    ins_fumble=(1.60, 1.67, 1.72),
    stress=1.0, seed=106, glance=True)

# 7. crouched empty reload
_spec_crouch_empty = make_spec(
    dur=3.60, t_ready=0.32, t_grab=0.54, t_rel=0.62, t_out=0.86, t_pouch=1.20, t_fresh=1.32,
    t_well=1.84, t_ins=1.90, t_seat=2.16,
    t_guard=3.12, t_lower_start=3.20,
    mode="stow",
    rack=dict(start=2.20, grab=2.42, pull=2.50, full=2.64, rel=2.74, ret=3.06),
    stress=0.15, seed=107, crouch_base=0.30, crouch_work=0.40, lean_work=18.0,
    lift=(0.04, -0.04, 0.04), pouch_off=(0.04, 0.02, 0.06))

for _name, _spec, _desc in [
    ("reload_calm_tactical", _spec_calm_tac, "Calm tactical reload: stow the old mag in the pouch, fresh mag in, no bolt rack (round chambered)."),
    ("reload_calm_empty", _spec_calm_empty, "Calm empty reload: stow old mag, insert fresh mag, rack the bolt."),
    ("reload_calm_speed", _spec_calm_speed, "Calm speed reload: drop the old mag, fresh mag from pouch, rack the bolt."),
    ("reload_stressed_tactical", _spec_stressed_tac, "Stressed tactical reload: shaky, glance up, fumbles the magazine on the mag well once."),
    ("reload_stressed_empty", _spec_stressed_empty, "Stressed empty reload: insert fumble, bolt handle slip, re-grip and rack."),
    ("reload_stressed_speed", _spec_stressed_speed, "Stressed speed reload: drops the mag, fumbles the insert, racks the bolt."),
    ("reload_crouch_empty", _spec_crouch_empty, "Crouched empty reload with bolt rack."),
]:
    if _name == "reload_crouch_empty":
        _spec["foot_l"] = poses.CROUCH_FOOT_L
        _spec["foot_r"] = poses.CROUCH_FOOT_R
        _spec["yaw_l"] = poses.CROUCH_FOOT_L_YAW
        _spec["yaw_r"] = poses.CROUCH_FOOT_R_YAW
    _fn = _reload_fn(_spec)
    register_clip(_name, _fn, _spec["dur"], loop=False, desc=_desc, events=_events(_spec))
