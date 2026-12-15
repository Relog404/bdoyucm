"""Named body/weapon poses (low-ready, aim, reload working poses) as pose functions.

Every function poses `Poser P` at time-normalised progress or explicit params.
Poses are described in REST-space where possible so they stay valid under any body lean
(weapon & hands are attached through the torso frame delta).
"""
import math
import os
import sys

from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rig_def  # noqa: E402
from rig_solver import euler_quat  # noqa: E402

X0 = rig_def.X0
V = Vector

# ---------------------------------------------------------------------------------------
# Stand stance presets (rest space)
# ---------------------------------------------------------------------------------------
FOOT_L = V((0.150, 0.045, 0.118))      # planted ankle positions
FOOT_R = V((-0.195, 0.045, 0.118))
FOOT_L_YAW, FOOT_R_YAW = -7.0, 7.0

# ADS stance (bladed: left foot forward, right foot back & turned out)
ADS_FOOT_L = V((0.150, -0.130, 0.118))
ADS_FOOT_R = V((-0.215, 0.200, 0.118))
ADS_FOOT_L_YAW, ADS_FOOT_R_YAW = -6.0, 30.0

# Crouch stance (kneeling-ish deep crouch, feet planted, toes out a bit)
CROUCH_FOOT_L = V((0.175, -0.070, 0.118))
CROUCH_FOOT_R = V((-0.210, 0.150, 0.118))
CROUCH_FOOT_L_YAW, CROUCH_FOOT_R_YAW = -10.0, 18.0

# Low-ready weapon pose (rest space, trigger reference origin + yaw/pitch/roll)
LOWREADY_POS = V((0.000, -0.210, 1.150))
LOWREADY_ANG = (45.0, -20.0, 15.0)

# Sights: rear notch (gun-local) and front-post top; used for ADS line
GUN_FRONT_SIGHT = V((0.0, 0.600, 0.0975))


def neutral_body(P, crouch=0.0, lean=0.0, swx=0.0, swy=0.0, bob=0.0, hip_yaw=0.0, hip_roll=0.0,
                 sp_yaw=0.0, sp_roll=0.0, sp_pitch=0.0, sp1_pitch=0.0, sp1_yaw=0.0, sp2_pitch=0.0, sp2_yaw=0.0,
                 neck=(-3.0, 0, 0), head=(-5.0, 0, 0), look_yaw=0.0, look_pitch=0.0, look_roll=0.0):
    """Generic torso+arms-setup body. Head/neck look adjustments are additive."""
    P.body(hips_off=(swx, swy + 0.10 * crouch, -crouch + bob),
           hips=(lean * 0.35 + sp_pitch * 0.35, hip_yaw, hip_roll + sp_roll * 0.35),
           spine=(lean * 0.4 + sp_pitch * 0.4, sp_yaw * 0.35, sp_roll * 0.4),
           spine1=(lean * 0.2 + sp1_pitch, sp1_yaw, sp_roll * 0.3),
           spine2=(sp2_pitch, sp2_yaw, 0),
           neck=(neck[0] + look_pitch * 0.4, neck[1] + look_yaw * 0.45, neck[2] + look_roll * 0.4),
           head=(head[0] + look_pitch * 0.6, head[1] + look_yaw * 0.55, head[2] + look_roll * 0.6))


def plant_stand(P, foot_l=None, foot_r=None, yaw_l=None, yaw_r=None, pitch_l=0.0, pitch_r=0.0,
                pole_l=0.16, pole_r=-0.16, foot_z_fix=True):
    fl = V(foot_l) if foot_l is not None else FOOT_L
    fr = V(foot_r) if foot_r is not None else FOOT_R
    P.leg("Left", fl, foot_yaw=FOOT_L_YAW if yaw_l is None else yaw_l, foot_pitch=pitch_l,
          knee_pole=(pole_l, -1.0, 0.0))
    P.leg("Right", fr, foot_yaw=FOOT_R_YAW if yaw_r is None else yaw_r, foot_pitch=pitch_r,
          knee_pole=(pole_r, -1.0, 0.0))


def plant_ads(P, foot_l=None, foot_r=None, pitch_l=0.0, pitch_r=0.0):
    P.leg("Left", V(foot_l) if foot_l is not None else ADS_FOOT_L, foot_yaw=ADS_FOOT_L_YAW, foot_pitch=pitch_l,
          knee_pole=(0.20, -1.0, 0.0))
    P.leg("Right", V(foot_r) if foot_r is not None else ADS_FOOT_R, foot_yaw=ADS_FOOT_R_YAW, foot_pitch=pitch_r,
          knee_pole=(-0.26, -1.0, 0.0))


# ---------------------------------------------------------------------------------------
# Low ready idle / walk base
# ---------------------------------------------------------------------------------------
def lowready_pose(P, sway=(0, 0, 0), bob=0.0, crouch=0.02, look_yaw=0.0, look_pitch=0.0, frame="Spine2",
                  w_sway=(0, 0, 0), feet=None):
    """Body in low-ready + both hands on the rifle. Returns world weapon matrix."""
    neutral_body(P, crouch=crouch, bob=bob, swx=sway[0], swy=sway[1], sp_pitch=sway[2],
                 lean=5.0, sp1_pitch=3.0, sp2_pitch=2.0, look_yaw=look_yaw, look_pitch=look_pitch)
    if feet is None:
        plant_stand(P)
    else:
        plant_stand(P, *feet)
    Wm = P.weapon_attached(V(LOWREADY_POS) + V((0, 0, 0)), *[a for a in LOWREADY_ANG], frame=frame)
    # additive weapon sway in rest frame
    if any(w_sway):
        base = rig_def.weapon_matrix(LOWREADY_POS, *LOWREADY_ANG)
        p = V(LOWREADY_POS) + V((0, 0, 0))
        Wm = P.weapon_attached(p, LOWREADY_ANG[0] + w_sway[0], LOWREADY_ANG[1] + w_sway[1], LOWREADY_ANG[2] + w_sway[2], frame=frame)
    P.grip_right(Wm)
    P.grip_left(Wm)
    P.trigger_finger(0.0)
    return Wm


# ---------------------------------------------------------------------------------------
# ADS: aim down sights (calibrated: lean 24, bladed stance, butt at shoulder)
# ---------------------------------------------------------------------------------------
ADS_BODY = dict(crouch=0.06, lean=24.0, hip_yaw=-18.0, neck=(4.0, 8.0, 0.0), head=(6.0, 6.0, 0.0),
                sp_yaw=-6.0, sp1_yaw=-7.0, sp2_yaw=-4.0)
ADS_EYE_RELIEF = 0.14
ADS_DROP = 0.012


def ads_body(P, sway=(0, 0, 0), bob=0.0, recoil_pitch=0.0, recoil_back=0.0, look_pitch=0.0, look_yaw=0.0,
             crouch_delta=0.0, feet=None, ads_crouch=False):
    """Bladed aiming stance. sway=(x, y, crouch_delta); recoil in degrees / metres."""
    b = ADS_BODY
    crouch = b["crouch"] + crouch_delta + (0.30 if ads_crouch else 0.0)
    lean = b["lean"] + (12.0 if ads_crouch else 0.0)
    P.body(hips_off=(sway[0], 0.03 + sway[1] + 0.10 * crouch, -crouch + bob),
           hips=(1.5 + lean * 0.15 + recoil_pitch * 0.25, b["hip_yaw"] + look_yaw * 0.1, 0),
           spine=(lean * 0.2 + recoil_pitch * 0.3, b["sp_yaw"], 0),
           spine1=(lean * 0.3 + recoil_pitch * 0.25, b["sp1_yaw"], 0),
           spine2=(lean * 0.2 + recoil_pitch * 0.25, b["sp2_yaw"], 0),
           neck=(b["neck"][0] + look_pitch * 0.4, b["neck"][1] + look_yaw * 0.45, 0),
           head=(b["head"][0] + look_pitch * 0.6, b["head"][1] + look_yaw * 0.55, 0))
    if feet is not None:
        plant_ads(P, *feet)
    else:
        plant_ads(P)
    return dict(crouch=crouch, lean=lean)


def ads_eye(P):
    r = P.rig
    r.eval_down("Camera_ADS")
    return r.P["Camera_ADS"].translation.copy()


def ads_weapon(P, sway=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0, recoil_back=0.0, recoil_up=0.0,
               eye_relief=ADS_EYE_RELIEF, drop=ADS_DROP, x_off=0.0, target=None):
    """Anchor the rifle's rear sight at eye_relief in front of the right eye; return world matrix."""
    e = ads_eye(P) if target is None else V(target)
    R = rig_def.weapon_rot(yaw, pitch, roll)
    d = V(rig_def.mat_vec(R, (0, 1, 0)))
    rs_t = e + d * eye_relief + V((x_off + sway[0], sway[1] - recoil_back * d.y, -drop + sway[2] + recoil_up))
    M = P.weapon_attached_anchor(rig_def.GUN_REAR_SIGHT, rs_t, yaw=yaw, pitch=pitch, roll=roll, frame="World")
    return M, rs_t, d


def ads_pose(P, sway=(0, 0, 0), bob=0.0, yaw=0.0, pitch=0.0, roll=0.0, recoil_pitch=0.0, recoil_back=0.0,
             eye_relief=ADS_EYE_RELIEF, drop=ADS_DROP, trigger=0.0, ads_crouch=False, feet=None,
             crouch_delta=0.0, look_pitch=0.0, look_yaw=0.0, x_off=0.0, extra_l=None):
    ads_body(P, sway=sway, bob=bob, recoil_pitch=recoil_pitch, recoil_back=recoil_back, look_pitch=look_pitch,
             look_yaw=look_yaw, crouch_delta=crouch_delta, feet=feet, ads_crouch=ads_crouch)
    Wm, rs_t, d = ads_weapon(P, yaw=yaw, pitch=pitch + recoil_pitch * 0.5, roll=roll,
                             recoil_back=recoil_back, x_off=x_off, eye_relief=eye_relief, drop=drop)
    P.grip_right(Wm)
    P.grip_left(Wm, curls=extra_l)
    P.trigger_finger(trigger)
    return Wm, rs_t, d
