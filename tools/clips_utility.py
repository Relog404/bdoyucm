"""Utility / non-combat clips: weapon inspect, magazine check.

Bodycam v0.8 ships an `inspect` and a `mag-check` loop for each weapon; these are the
AK equivalents. Both start/end in the low-ready idle pose so the game can blend them
in from `idle_lowready`.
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
from anim_core import Track, bell, clamp, pulse, smooth, smooth_noise, smoother, window  # noqa: E402
from clips_locomotion import register_clip, clip  # noqa: E402
from pose_kit import rot_x_deg  # noqa: E402

V = Vector


def _looks(keys):
    return Track(keys)


# =======================================================================================
# inspect: roll the rifle left/right to look at the receiver, bolt and selector
# =======================================================================================
INSP_HOLD_POS = V((-0.150, -0.300, 1.350))
INSP_HOLD_ANG = (67.0, -8.0, 31.0)
INSP_POS_OFF = (  # (time, offset from the hold position)
    (0.36, (0.004, -0.001, -0.012)),
    (0.55, (0.006, -0.001, -0.007)),
    (1.05, (0.002, 0.002, 0.008)),
    (1.55, (-0.004, -0.001, 0.003)),
    (1.95, (-0.002, 0.002, -0.005)),
    (2.35, (0.002, 0.002, -0.017)),
    (2.48, (0.066, -0.051, 0.003)),   # lowering toward low-ready
)
INSP_ANG_OFF = (  # (time, angle delta from the hold angle)
    (0.36, (0.0, 0.0, 35.2)),       # rolled: left side of the receiver up toward the eyes
    (0.60, (-2.0, 2.0, 40.0)),      # held there (roll continues a little)
    (1.08, (-12.0, 4.0, -36.8)),    # rolled the other way: bolt carrier + selector
    (1.30, (-14.0, 6.0, -30.4)),
    (1.58, (-2.0, 10.0, 3.2)),      # top of the receiver
    (1.90, (4.0, 0.0, 11.2)),
    (2.28, (10.0, -14.0, 12.8)),
    (2.48, (-5.8, -6.0, -6.1)),     # lowering toward low-ready
)


def inspect(P, t):
    r = P.rig
    r.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    dur = 3.0

    # body: light crouch + lean, eyes follow the rifle.
    # NOTE: at t=0 and t=end this must equal the idle_lowready body pose
    # (neutral_body: lean=5, sp1_pitch=3, sp2_pitch=2, look_pitch=-2).
    crouch = Track([(0.0, 0.025), (0.30, 0.07), (2.55, 0.07), (dur, 0.025)]).at(t)
    lean = Track([(0.0, 5.0), (0.30, 11.0), (2.55, 11.0), (dur, 5.0)]).at(t)
    sp1 = Track([(0.0, 3.0), (0.30, 4.0), (2.55, 4.0), (dur, 3.0)]).at(t)
    look_pitch = Track([(0.0, -2.0), (0.32, 8.0), (1.15, 6.0), (1.75, 4.0), (2.25, 7.0), (2.6, 3.0), (dur, -2.0)]).at(t)
    look_yaw = Track([(0.0, 0.0), (0.42, 7.0), (0.82, 8.0), (1.30, -6.0), (1.78, -5.0), (2.10, 2.0), (2.45, 0.0), (dur, 0.0)]).at(t)
    tw = window(t, 0.0, dur, 0.30, 0.30)
    br = 0.6 * smooth_noise(t, seed=301, rate=0.8) * tw
    P.body(hips_off=(0.0, 0.10 * crouch, -crouch + 0.0015 * br),
           hips=(lean * 0.35, 2.0 * tw, 0.0),
           spine=(lean * 0.4, 1.0 * tw, 0.0), spine1=(lean * 0.2 + sp1, 1.0 * tw, 0.0), spine2=(2.0, 1.0 * tw, 0.0),
           neck=(-3.0 + look_pitch * 0.4, look_yaw * 0.45, 0.0), head=(-5.0 + look_pitch * 0.6, look_yaw * 0.55, 0.0))
    poses.plant_stand(P)

    # weapon path: low ready -> inspect front-left -> roll to right side -> top -> front -> low ready
    pos = Track([
        (0.0, poses.LOWREADY_POS),
        (0.06, poses.LOWREADY_POS + V((0, 0.004, -0.010))),
    ] + [(k, V(INSP_HOLD_POS) + V(o)) for k, o in INSP_POS_OFF] + [
        (2.62, poses.LOWREADY_POS),
        (3.0, poses.LOWREADY_POS),
    ]).at(t)
    ang = Track([
        (0.0, poses.LOWREADY_ANG),
        (0.06, (poses.LOWREADY_ANG[0] - 2.0, poses.LOWREADY_ANG[1] - 2.0, poses.LOWREADY_ANG[2])),
    ] + [(k, (INSP_HOLD_ANG[0] + d[0], INSP_HOLD_ANG[1] + d[1], INSP_HOLD_ANG[2] + d[2])) for k, d in INSP_ANG_OFF] + [
        (2.62, poses.LOWREADY_ANG),
        (3.0, poses.LOWREADY_ANG),
    ]).at(t)
    # subtle hand-driven wobble
    pos = V(pos) + V((0.002 * tw * smooth_noise(t, 311, 2.0), 0, 0.002 * tw * smooth_noise(t, 312, 2.0)))
    Wm = P.weapon_attached(pos, ang[0] + 1.0 * tw * smooth_noise(t, 313, 1.5), ang[1] + 1.0 * tw * smooth_noise(t, 314, 1.7),
                           ang[2] + 1.2 * tw * smooth_noise(t, 315, 1.6), frame="Spine2")
    P.grip_right(Wm)
    # left hand stays on the handguard; thumb runs along it while rolling
    twi = window(t, 0.05, dur - 0.05, 0.15, 0.15)
    P.grip_left(Wm, curls=dict(Index=(42 - 4 * twi, 48 - 4 * twi, 30 - 4 * twi), Middle=(46 - 2 * twi, 52 - 2 * twi, 32 - 2 * twi),
                               Ring=(50 - 2 * twi, 54 - 2 * twi, 34 - 2 * twi), Pinky=(54 - 2 * twi, 56 - 2 * twi, 36 - 2 * twi),
                               Thumb=(28 + 2 * twi, 18 + 4 * twi, 10 + 4 * twi)))
    # trigger finger: extended (index straight) only in the middle of the clip; relaxed at the ends
    ext = window(t, 0.05, dur - 0.05, 0.12, 0.12)
    P.hands.curl_fingers("Right", dict(Index=tuple(28 + (6 - 28) * ext for _ in [0]) if False else (28 - 22 * ext, 45 - 37 * ext, 25 - 20 * ext)))


# =======================================================================================
# mag_check: raise, tap the magazine twice, verify, return to low-ready
# =======================================================================================
MAGC_HOLD_POS = V((-0.115, -0.288, 1.358))
MAGC_HOLD_ANG = (76.0, 5.0, 10.0)
# palm under the magazine bottom (gun-local): direction of the hand, its "down" axis and wrist offset
MAGC_BOT_F = (0.40, 0.50, 0.30)
MAGC_BOT_D = (-0.30, 0.80, 0.20)
MAGC_BOT_OFF = (0.06, 0.01, -0.02)
# hand-travel arcs (gun-relative offsets) while it moves handguard <-> magazine bottom
MAGC_LIFT_IN = (-0.11, 0.09, -0.10)
MAGC_LIFT_OUT = (-0.09, 0.05, -0.08)
MAGC_OPEN_IN = 1.0   # fingers relax mid-flight (fraction of uncurl at mid)
MAGC_OPEN_OUT = 1.0


def mag_check(P, t):
    r = P.rig
    r.reset()
    P.reset_parts(mag_visible=True, fresh_visible=False, bolt=0.0)
    dur = 2.0

    # body (matches idle_lowready at both ends)
    crouch = Track([(0.0, 0.025), (0.24, 0.085), (1.72, 0.085), (dur, 0.025)]).at(t)
    lean = Track([(0.0, 5.0), (0.24, 13.0), (1.72, 13.0), (dur, 5.0)]).at(t)
    sp1 = Track([(0.0, 3.0), (0.24, 4.0), (1.72, 4.0), (dur, 3.0)]).at(t)
    look_pitch = Track([(0.0, -2.0), (0.26, 9.0), (0.95, 11.0), (1.30, 9.0), (1.62, 3.0), (dur, -2.0)]).at(t)
    tw = window(t, 0.0, dur, 0.28, 0.28)
    tw = window(t, 0.0, dur, 0.28, 0.28)
    br = 0.6 * smooth_noise(t, seed=321, rate=0.8) * tw
    P.body(hips_off=(0.0, 0.10 * crouch, -crouch + 0.0015 * br),
           hips=(lean * 0.35, 3.0 * tw, 0.0),
           spine=(lean * 0.4, 2.0 * tw, 0.0), spine1=(lean * 0.2 + sp1, 2.0 * tw, 0.0), spine2=(2.0, 1.0 * tw, 0.0),
           neck=(-3.0 + look_pitch * 0.4, 0.0, 0.0), head=(-5.0 + look_pitch * 0.6, 0.0, 0.0))
    poses.plant_stand(P)

    # taps on the magazine bottom: two quick pushes up
    def tap(t0, amp=0.012, tau=0.05):
        dt = t - t0
        if dt <= 0:
            return 0.0
        return amp * math.exp(-dt / tau) * math.sin(2 * math.pi * dt / 0.11)

    tap_z = tap(0.84, 0.012) + tap(1.02, 0.010)
    hp = V(MAGC_HOLD_POS)
    pos = Track([
        (0.0, poses.LOWREADY_POS),
        (0.06, poses.LOWREADY_POS + V((0, 0.004, -0.010))),
        (0.25, hp + V((0.0, -0.002, -0.003))),
        (0.45, hp + V((0.0, 0.003, 0.002))),
        (0.75, hp + V((-0.001, 0.003, 0.005))),
        (1.25, hp + V((-0.001, 0.003, 0.002))),
        (1.42, hp + V((-0.001, 0.0, -0.010))),
        (1.74, poses.LOWREADY_POS),
        (dur, poses.LOWREADY_POS),
    ]).at(t)
    pos = V(pos) + V((0.0, 0.0, tap_z + 0.0015 * br))
    ang = Track([
        (0.0, poses.LOWREADY_ANG),
        (0.06, (poses.LOWREADY_ANG[0] - 2.0, poses.LOWREADY_ANG[1] - 2.0, poses.LOWREADY_ANG[2])),
        (0.25, tuple(MAGC_HOLD_ANG)),
        (1.42, tuple(MAGC_HOLD_ANG)),
        (1.74, poses.LOWREADY_ANG),
        (dur, poses.LOWREADY_ANG),
    ]).at(t)
    ang = (ang[0], ang[1] + 24.0 * (tap_z / 0.012) * 0.5, ang[2] + 8.0 * (tap_z / 0.012) * 0.5)
    Wm = P.weapon_attached(pos, *ang, frame="Spine2")
    P.grip_right(Wm)

    # left hand: handguard -> mag bottom (tap) -> handguard
    from clips_reload import (CURL_MAG_SLAP, POLE_MAG, MAG_BOTTOM_LOCAL, hs, hs_blend, _apply_hand, att_guard)
    R = Wm.to_3x3()
    state_hg = att_guard(P, {"Wm": Wm})
    # palm under / behind the mag bottom, fingers flat against it
    f_bot = V(MAGC_BOT_F).normalized()
    d_bot = V(MAGC_BOT_D).normalized()
    wrist_bot = MAG_BOTTOM_LOCAL - f_bot * 0.075 + d_bot * 0.03 + V(MAGC_BOT_OFF)
    state_mag = hs(Wm @ wrist_bot, R @ f_bot, R @ d_bot, CURL_MAG_SLAP, POLE_MAG)

    if t < 0.25:
        state = state_hg
    elif t < 0.62:
        state = hs_blend(state_hg, state_mag, smoother((t - 0.25) / 0.37), lift=MAGC_LIFT_IN, open_mid=MAGC_OPEN_IN)
    elif t < 1.22:
        # taps: tiny follow-through on the hand
        w = state_mag[0] + V((0, 0, tap_z))
        state = (w, state_mag[1], state_mag[2], CURL_MAG_SLAP if t > 0.78 else state_mag[3], state_mag[4])
    elif t < 1.56:
        state = hs_blend(state_mag, state_hg, smoother((t - 1.22) / 0.34), lift=MAGC_LIFT_OUT, open_mid=MAGC_OPEN_OUT)
    else:
        state = state_hg
    _apply_hand(P, "Left", state)
    ext = window(t, 0.05, dur - 0.05, 0.12, 0.12)
    P.hands.curl_fingers("Right", dict(Index=(28 - 22 * ext, 45 - 37 * ext, 25 - 20 * ext)))


register_clip("inspect", inspect, 3.0, loop=False,
              desc="Weapon inspect: roll the AK to look over the receiver, bolt carrier and selector.",
              events=[(0.36, "inspect_start"), (1.08, "inspect_roll_right"), (2.62, "inspect_end")])
register_clip("mag_check", mag_check, 2.0, loop=False,
              desc="Magazine check: raise the rifle, double-tap the magazine bottom, return to low-ready.",
              events=[(0.25, "mag_check_start"), (0.84, "mag_tap"), (1.02, "mag_tap"), (1.74, "mag_check_end")])
