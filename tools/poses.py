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
# Low-ready weapon pose (rest space, trigger reference origin + yaw/pitch/roll), calibrated
# against the body mesh: rifle clears the belly by ~3.6 cm, muzzle down-left in front.
LOWREADY_POS = V((-0.0181, -0.2817, 1.2762))
LOWREADY_ANG = (55.5, -20.0, 18.9)

# Crouched low-ready hold (rest space, attached to Spine2) for the crouch clips
# (tools/opt_hold calibration): rifle clear of the crouched thigh/torso with 1.2-1.9 cm margin
CROUCHREADY_POS = V((-0.0093, -0.2851, 1.2796))
CROUCHREADY_ANG = (67.7, -5.8, 30.3)

# Running low-ready hold: rifle carried higher & more level so the knees/thighs clear it
RUN_POS = V((-0.010, -0.280, 1.340))
RUN_ANG = (60.0, -5.0, 15.0)

# Sprint high-ready hold (one-handed): rifle across the chest, muzzle up-left
SPRINT_POS = V((-0.0103, -0.2753, 1.2792))
SPRINT_ANG = (70.1, -4.6, 4.1)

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
# ADS: aim down sights
# ---------------------------------------------------------------------------------------
# Eye-referenced holds calibrated against the skinned operator, including recoil and crouch.
# Standing and crouching use slightly different offsets to account for shoulder deformation.
ADS_BODY = dict(crouch=0.1085, lean=22.12122895, hip_yaw=-58.81592123, hips_dy=-0.0078,
                neck=(6.88843408, 19.01536378, 0.0), head=(-1.65333105, 33.47054905, 0.0),
                sp_yaw=0.02458822, sp1_yaw=0.02458822, sp2_yaw=0.02458822,
                shoulder_r=(2.2766, 7.1951, -6.5177), shoulder_l=(3.6361, -2.07605, 14.94526875))
ADS_EYE_RELIEF = 0.2923610414
ADS_DROP = 0.0163011978
ADS_X_OFF = -0.0110131423
ADS_YAW, ADS_PITCH, ADS_ROLL = -8.7562437353, -8.4068434704, 2.8838384404
ADS_CROUCH_EYE_RELIEF = 0.2818610414
ADS_CROUCH_DROP = 0.0103011978
ADS_CROUCH_X_OFF = -0.0065131423
ADS_CROUCH_YAW, ADS_CROUCH_PITCH, ADS_CROUCH_ROLL = -7.2562437353, -7.1568434704, 0.3838384404
# Slightly relax the support thumb as the weapon is raised into the ADS hold.
ADS_LEFT_CURL = {"Thumb": (12.5, 8.0, 0.0)}


def ads_body(P, sway=(0, 0, 0), bob=0.0, recoil_pitch=0.0, recoil_back=0.0, look_pitch=0.0, look_yaw=0.0,
             crouch_delta=0.0, feet=None, ads_crouch=False, shoulder_extra=(0.0, 0.0, 0.0)):
    """Bladed aiming stance. sway=(x, y, crouch_delta); recoil in degrees / metres."""
    b = ADS_BODY
    crouch = b["crouch"] + crouch_delta + (0.28 if ads_crouch else 0.0)
    lean = b["lean"] + (6.0 if ads_crouch else 0.0)
    sr = tuple(b["shoulder_r"][i] + shoulder_extra[i] for i in range(3))
    P.body(hips_off=(sway[0], 0.03 + 0.10 * crouch + b["hips_dy"], -crouch + bob),
           hips=(1.5 + lean * 0.15 + recoil_pitch * 0.25, b["hip_yaw"] + look_yaw * 0.1, 0),
           spine=(lean * 0.2 + recoil_pitch * 0.3, b["sp_yaw"], 0),
           spine1=(lean * 0.3 + recoil_pitch * 0.25, b["sp1_yaw"], 0),
           spine2=(lean * 0.2 + recoil_pitch * 0.25, b["sp2_yaw"], 0),
           neck=(b["neck"][0] + look_pitch * 0.4, b["neck"][1] + look_yaw * 0.45, 0),
           head=(b["head"][0] + look_pitch * 0.6, b["head"][1] + look_yaw * 0.55, 0),
           clav_r=sr, clav_l=b["shoulder_l"])
    if feet is not None:
        plant_ads(P, *feet)
    else:
        plant_ads(P)
    return dict(crouch=crouch, lean=lean)


def ads_eye(P):
    r = P.rig
    r.eval_down("Camera_ADS")
    return r.P["Camera_ADS"].translation.copy()


def ads_weapon(P, sway=(0, 0, 0), yaw=None, pitch=None, roll=None, recoil_back=0.0, recoil_up=0.0,
               eye_relief=None, drop=None, x_off=None, target=None, ads_crouch=False):
    """Place the rifle for ADS; return (weapon matrix, rear-sight world point, barrel direction).

    The *seated* (zero recoil) pose puts the rear sight on the sight line at `eye_relief` in
    front of the right eye.  Any extra motion (recoil pitch / back-kick / breathing sway) pivots
    around the stock butt (the shoulder pocket) instead of the rear sight: a real rifle butt
    stays seated in the shoulder, and pivoting at the eye would swing the stock into the collar.
    """
    base_yaw, base_pitch, base_roll = ((ADS_CROUCH_YAW, ADS_CROUCH_PITCH, ADS_CROUCH_ROLL)
                                      if ads_crouch else (ADS_YAW, ADS_PITCH, ADS_ROLL))
    yaw = base_yaw if yaw is None else yaw
    pitch = base_pitch if pitch is None else pitch
    roll = base_roll if roll is None else roll
    x_off = (ADS_CROUCH_X_OFF if ads_crouch else ADS_X_OFF) if x_off is None else x_off
    eye_relief = (ADS_CROUCH_EYE_RELIEF if ads_crouch else ADS_EYE_RELIEF) if eye_relief is None else eye_relief
    drop = (ADS_CROUCH_DROP if ads_crouch else ADS_DROP) if drop is None else drop
    e = ads_eye(P) if target is None else V(target)
    # zero-recoil seated pose (eye-anchored)
    R0 = rig_def.weapon_rot(base_yaw, base_pitch, base_roll)
    d0 = V(rig_def.mat_vec(R0, (0, 1, 0)))
    rs0 = e + d0 * eye_relief + V((x_off, 0, -drop))
    M0 = rig_def.anchor_matrix(rig_def.GUN_REAR_SIGHT, rs0, base_yaw, base_pitch, base_roll)
    moved = (abs(yaw - base_yaw) + abs(pitch - base_pitch) + abs(roll - base_roll) > 1e-9
             or abs(recoil_back) + abs(recoil_up) + abs(sway[0]) + abs(sway[1]) + abs(sway[2]) > 1e-12)
    if not moved:
        P.rig.pose_pos_rot("Weapon", M0.translation, M0.to_3x3())
        return M0, rs0, d0
    R = rig_def.weapon_rot(yaw, pitch, roll)
    d = V(rig_def.mat_vec(R, (0, 1, 0)))
    butt0 = M0 @ V(rig_def.GUN_BUTT)
    butt_t = butt0 + V((sway[0], sway[1] - recoil_back * d.y, sway[2] + recoil_up))
    t = butt_t - V(rig_def.mat_vec(R, rig_def.GUN_BUTT))
    M = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = R[i][j]
        M[i][3] = t[i]
    P.rig.pose_pos_rot("Weapon", M.translation, M.to_3x3())
    return M, M @ V(rig_def.GUN_REAR_SIGHT), d


def ads_pose(P, sway=(0, 0, 0), bob=0.0, yaw=0.0, pitch=0.0, roll=0.0, recoil_pitch=0.0, recoil_back=0.0,
             eye_relief=None, drop=None, trigger=0.0, ads_crouch=False, feet=None,
             crouch_delta=0.0, look_pitch=0.0, look_yaw=0.0, x_off=None, extra_l=None, shoulder_extra=(0.0, 0.0, 0.0)):
    ads_body(P, sway=sway, bob=bob, recoil_pitch=recoil_pitch, recoil_back=recoil_back, look_pitch=look_pitch,
             look_yaw=look_yaw, crouch_delta=crouch_delta, feet=feet, ads_crouch=ads_crouch,
             shoulder_extra=shoulder_extra)
    base_yaw, base_pitch, base_roll = ((ADS_CROUCH_YAW, ADS_CROUCH_PITCH, ADS_CROUCH_ROLL)
                                      if ads_crouch else (ADS_YAW, ADS_PITCH, ADS_ROLL))
    Wm, rs_t, d = ads_weapon(P, yaw=base_yaw + yaw, pitch=base_pitch + pitch + recoil_pitch * 0.5,
                             roll=base_roll + roll, recoil_back=recoil_back, x_off=x_off,
                             eye_relief=eye_relief, drop=drop, ads_crouch=ads_crouch)
    P.grip_right(Wm)
    curls = dict(ADS_LEFT_CURL)
    if extra_l:
        curls.update(extra_l)
    P.grip_left(Wm, curls=curls)
    P.trigger_finger(trigger)
    return Wm, rs_t, d
