"""Base stances, gait cycles and shared motion helpers for the animation clips.

Conventions: the operator faces -Y, left is +X, Z up, ground z=0. Angles in degrees.
"""
import math
import os
import sys

from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rig_def  # noqa: E402
from rig_solver import euler_quat, deg  # noqa: E402

X0 = rig_def.X0
V = Vector

# ---------------------------------------------------------------------------------------
# Rest-space reference points (ground = 0)
# ---------------------------------------------------------------------------------------
ANKLE_L = V(rig_def.J["Ankle"])                    # (0.157, 0.060, 0.118)
ANKLE_R = V(rig_def.mirror(rig_def.J["Ankle"]))    # (-0.207, 0.060, 0.118)

# Base standing feet placement (slightly wider than rest, toes out ~6 deg)
FOOT_L_STAND = V((0.150, 0.050, ANKLE_L.z))
FOOT_R_STAND = V((-0.190, 0.050, ANKLE_R.z))
FOOT_L_STAND_YAW = -7.0
FOOT_R_STAND_YAW = 7.0

# Low-ready weapon pose (trigger reference, armature space) - calibrated
LOWREADY_POS = V((0.000, -0.210, 1.150))
LOWREADY_ANG = (45.0, -20.0, 15.0)   # yaw, pitch, roll

# ADS placement: rear-sight notch in front of the right eye
ADS_YAW, ADS_PITCH, ADS_ROLL = 0.0, 0.0, 0.0


def wrap_pi(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def leg_phase(t, period, offset=0.0):
    return ((t / period) + offset) % 1.0


def foot_cycle(phase, stride, stance_frac, lift, foot_len=0.24):
    """Return (y, z, pitch_deg, roll_deg) offsets for one foot.

    phase 0 = heel strike (front). Stance until stance_frac, then swing.
    Forward is -Y. `stride` is the distance travelled by the body per full gait cycle
    (stride = speed * period); the planted foot therefore travels stride*stance_frac
    backwards relative to the body while in contact.
    """
    p = phase % 1.0
    travel = stride * stance_frac          # foot displacement relative to body during stance
    half = travel * 0.5
    if p < stance_frac:
        u = p / stance_frac
        y = -half + travel * u
        # heel strike -> flat -> toe off
        if u < 0.12:
            pitch = -14.0 * (1 - u / 0.12) ** 1.5   # toes up at heel strike
            lift_z = foot_len * 0.35 * abs(math.sin(math.radians(pitch)))
        elif u < 0.62:
            pitch = 0.0
            lift_z = 0.0
        else:
            pitch = 30.0 * ((u - 0.62) / 0.38) ** 1.6  # push off, toes down
            lift_z = foot_len * 0.42 * abs(math.sin(math.radians(pitch)))
        return y, lift_z, pitch, 0.0
    u = (p - stance_frac) / (1.0 - stance_frac)
    # swing: ease in-out from back (+half) to front (-half)
    s = u * u * (3 - 2 * u)
    y = half - travel * s
    arc = math.sin(math.pi * u) ** 1.15
    z = lift * arc
    # toes hang slightly, then lift toes for the next heel strike
    if u < 0.5:
        pitch = 30.0 * (1 - u / 0.5) ** 1.4 - 6.0 * (u / 0.5)
    else:
        v = (u - 0.5) / 0.5
        pitch = -6.0 - 8.0 * v
    return y, z, pitch, 0.0


def arms_swing_free(P, swing, side="Left"):
    """For free-arm locomotion (sprint): swing one arm by phase value in [-1, 1]."""
    pass  # implemented in stance functions


# ---------------------------------------------------------------------------------------
# Planted stance (idle / aiming / firing)
# ---------------------------------------------------------------------------------------
class Stance:
    """Base body stance with planted feet. Subclasses/callers add sway & weapon."""

    def __init__(self, crouch=0.0, hip_x=0.0, hip_y=0.0, lean=(2, 0, 0), spine1=(6, 0, 0), spine2=(4, 0, 0),
                 neck=(-3, 0, 0), head=(-4, 0, 0), foot_l=None, foot_r=None, foot_l_yaw=FOOT_L_STAND_YAW,
                 foot_r_yaw=FOOT_R_STAND_YAW, knee_out_l=0.0, knee_out_r=0.0, hip_yaw=0.0):
        self.crouch = crouch
        self.hip_x = hip_x
        self.hip_y = hip_y
        self.lean = lean
        self.spine1 = spine1
        self.spine2 = spine2
        self.neck = neck
        self.head = head
        self.foot_l = V(foot_l) if foot_l is not None else FOOT_L_STAND.copy()
        self.foot_r = V(foot_r) if foot_r is not None else FOOT_R_STAND.copy()
        self.foot_l_yaw = foot_l_yaw
        self.foot_r_yaw = foot_r_yaw
        self.knee_out_l = knee_out_l
        self.knee_out_r = knee_out_r
        self.hip_yaw = hip_yaw

    def apply(self, P, sway=(0, 0, 0), hip_bob=0.0, foot_pitch_l=0.0, foot_pitch_r=0.0):
        crouch = self.crouch
        # hips: drop + shift back when crouching keeps balance over the feet
        hips_off = (self.hip_x + sway[0], self.hip_y + 0.10 * crouch + sway[1],
                    -crouch + hip_bob + sway[2])
        P.body(hips_off=hips_off, hips=(self.lean[0] * 0.4, self.hip_yaw, self.lean[2] * 0.4),
               spine=(self.lean[0] * 0.6, 0, self.lean[2] * 0.6),
               spine1=self.spine1, spine2=self.spine2, neck=self.neck, head=self.head)
        # feet stay planted on the ground; knees track over the toes with a pole offset
        sgn_l = 1.0
        P.leg("Left", self.foot_l, foot_yaw=self.foot_l_yaw, foot_pitch=foot_pitch_l,
              knee_pole=(0.16 + self.knee_out_l, -1.0, 0.0), hip_roll=self.knee_out_l * 20)
        P.leg("Right", self.foot_r, foot_yaw=self.foot_r_yaw, foot_pitch=foot_pitch_r,
              knee_pole=(-0.16 - self.knee_out_r, -1.0, 0.0), hip_roll=-self.knee_out_r * 20)


# ---------------------------------------------------------------------------------------
# Locomotion gait: in-place cycles with foot IK
# ---------------------------------------------------------------------------------------
class Gait:
    """In-place locomotion cycle (walk/run/sprint/crouch-walk)."""

    def __init__(self, period, stride, stance_frac=0.62, lift=0.07, bob=0.022, sway=0.020,
                 lean=4.0, hip_yaw=4.0, hip_roll=3.0, counter_yaw=3.5, crouch=0.0,
                 stance_w=None, step_height_pitch=1.0, foot_roll=0.0, base_y=0.0):
        self.period = period
        self.stride = stride
        self.stance_frac = stance_frac
        self.lift = lift
        self.bob = bob
        self.sway = sway
        self.lean = lean
        self.hip_yaw = hip_yaw
        self.hip_roll = hip_roll
        self.counter_yaw = counter_yaw
        self.crouch = crouch
        self.pitch_scale = step_height_pitch
        self.foot_roll = foot_roll
        self.base_y = base_y

    def foot_positions(self, t):
        """Return dict leg -> (pos, yaw, pitch, roll, lift_frac)."""
        res = {}
        for side, off, foot_rest, yaw0, sgn in (
                ("Left", 0.0, FOOT_L_STAND, FOOT_L_STAND_YAW, 1.0),
                ("Right", 0.5, FOOT_R_STAND, FOOT_R_STAND_YAW, -1.0)):
            p = leg_phase(t, self.period, off)
            y, z, pitch, roll = foot_cycle(p, self.stride, self.stance_frac, self.lift)
            pos = V((foot_rest.x, foot_rest.y + self.base_y + y, foot_rest.z + z))
            res[side] = (pos, yaw0, pitch * self.pitch_scale, roll * self.foot_roll)
        return res

    def apply(self, P, t):
        """Pose hips + legs for time t; returns hip info useful for spine/arms."""
        ph = (t / self.period) % 1.0
        w = 2 * math.pi * ph
        # double-frequency vertical bob (peaks at mid-stance, dips at double support)
        bob = -self.bob * math.cos(2 * w) - 0.25 * self.bob
        # lateral shift toward the stance leg
        swx = self.sway * math.sin(w)
        # pelvis yaw: left leg forward (start of left stance) => pelvis rotates right side forward
        pyaw = self.hip_yaw * math.cos(w)
        # pelvis roll: drops on the swing side
        proll = self.hip_roll * math.sin(w)
        hips_off = (swx, 0.0, -self.crouch + bob)
        P.body(hips_off=hips_off, hips=(self.lean * 0.35, pyaw, proll),
               spine=(self.lean * 0.35, -pyaw * 0.35, -proll * 0.35),
               spine1=(self.lean * 0.2, -pyaw * 0.45, -proll * 0.3), spine2=(self.lean * 0.1, -pyaw * 0.2, 0),
               neck=(-self.lean * 0.45, pyaw * 0.5, 0), head=(-self.lean * 0.4, pyaw * 0.35, -proll * 0.25))
        feet = self.foot_positions(t)
        for side, foot_rest, sgn in (("Left", FOOT_L_STAND, 1.0), ("Right", FOOT_R_STAND, -1.0)):
            pos, yaw, pitch, roll = feet[side]
            P.leg(side, pos, foot_yaw=yaw, foot_pitch=pitch, foot_roll=roll,
                  knee_pole=(0.14 * sgn, -1.0, 0.0))
        return dict(bob=bob, swx=swx, pyaw=pyaw, proll=proll, ph=ph)


# ---------------------------------------------------------------------------------------
# Weapon helpers
# ---------------------------------------------------------------------------------------
def lowready_weapon(P, t, bob_x=0.0, bob_y=0.0, bob_z=0.0, sway_yaw=0.0, sway_pitch=0.0, sway_roll=0.0,
                    frame="Spine2", pos=None, ang=None):
    """Attach the rifle in low-ready with additive sway; returns world matrix."""
    p = V(pos) if pos is not None else LOWREADY_POS
    a = ang if ang is not None else LOWREADY_ANG
    p = V((p[0] + bob_x, p[1] + bob_y, p[2] + bob_z))
    return P.weapon_attached(p, a[0] + sway_yaw, a[1] + sway_pitch, a[2] + sway_roll, frame=frame)


def hold_both(P, Wm, trigger=0.0, extra_l=None):
    """Grip the rifle with both hands (standard carry)."""
    P.grip_right(Wm, curls=None)
    P.grip_left(Wm, curls=extra_l)
    P.trigger_finger(trigger)
