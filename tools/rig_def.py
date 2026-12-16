"""Skeleton + constants for the Bodycam-style SWAT / AK-74M animation pack.

Coordinate conventions (Blender armature space, metres, Z-up):
  * the operator faces -Y, his LEFT side is +X, ground plane is z = 0
  * X0 is the symmetry plane of the operator mesh

Weapon local frame (metres):
  * origin at the trigger reference point
  * +Y = muzzle direction, +Z = top of the rifle, +X = rifle's RIGHT side
  * stock butt at y = -0.31, rear sight at y = +0.172, muzzle at y = +0.63

Source AK model: Sketchfab "AK-74M" by SeveN (CC-BY-4.0), 1 unit = 1 cm, muzzle at +Y.
"""

import math

from mathutils import Matrix, Vector

Z_OFFSET = 0.2248          # source operator mesh has the soles at z = 0.2248 -> shift to ground
X0 = -0.025                # symmetry plane of the operator mesh
EYE_R = (-0.068, -0.158, 1.685)   # right-eye camera anchor (rest pose, armature space)
GUN_SCALE = 0.1006         # source cm units -> real metres (rifle is 0.94 m long)
GUN_ORIGIN = (0.0, -1.55, 0.45)   # trigger reference point in source gun space (Blender axes)

FPS = 30                   # all clips are authored at 30 fps


def mirror(p):
    return (2 * X0 - p[0], p[1], p[2])


# --------------------------------------------------------------------------------------
# Joint positions, LEFT side (x > X0), armature space (ground = 0)
# --------------------------------------------------------------------------------------
J = {
    # spine chain
    "Hips":    (X0, 0.012, 0.955),
    "Spine":   (X0, 0.014, 1.045),
    "Spine1":  (X0, 0.018, 1.155),
    "Spine2":  (X0, 0.022, 1.275),
    "Neck":    (X0, 0.022, 1.435),
    "Head":    (X0, 0.026, 1.545),
    "HeadTop": (X0, 0.026, 1.820),
    # arm (left)
    "Clav":     (X0 + 0.030, 0.010, 1.372),
    "Shoulder": (0.168, 0.022, 1.372),
    "Elbow":    (0.410, 0.026, 1.324),
    "Wrist":    (0.603, -0.058, 1.258),
    "Knuckle":  (0.700, -0.066, 1.242),
    # fingers (left) - 3 phalanges + tip each
    "Thumb1":  (0.607, -0.052, 1.247),
    "Thumb2":  (0.619, -0.085, 1.232),
    "Thumb3":  (0.632, -0.115, 1.216),
    "Thumb4":  (0.645, -0.140, 1.202),
    "Index1":  (0.699, -0.115, 1.238),
    "Index2":  (0.721, -0.116, 1.231),
    "Index3":  (0.745, -0.116, 1.223),
    "Index4":  (0.766, -0.116, 1.213),
    "Middle1": (0.701, -0.087, 1.241),
    "Middle2": (0.723, -0.087, 1.234),
    "Middle3": (0.747, -0.087, 1.227),
    "Middle4": (0.766, -0.087, 1.218),
    "Ring1":   (0.700, -0.051, 1.245),
    "Ring2":   (0.722, -0.051, 1.238),
    "Ring3":   (0.745, -0.051, 1.231),
    "Ring4":   (0.765, -0.051, 1.222),
    "Pinky1":  (0.698, -0.021, 1.248),
    "Pinky2":  (0.716, -0.021, 1.242),
    "Pinky3":  (0.733, -0.021, 1.236),
    "Pinky4":  (0.749, -0.021, 1.229),
    # leg (left)
    "Hip":   (0.092, 0.012, 0.955),
    "Knee":  (0.126, 0.045, 0.510),
    "Ankle": (0.157, 0.060, 0.118),
    "Ball":  (0.157, -0.085, 0.038),
    "Toe":   (0.157, -0.175, 0.030),
}

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")

WEAPON_BONES = ("Weapon", "Weapon_Mag", "Weapon_Bolt", "Weapon_Trigger",
                "Weapon_Selector", "Weapon_MagRelease")

# gun-local (metres) definition of the weapon sub-bones: name -> (head, tail)
GUN_SUB_BONES = {
    "Weapon_Mag":        ((0.0, 0.108, 0.018), (0.0, 0.118, -0.150)),
    "Weapon_Bolt":       ((0.026, 0.110, 0.052), (0.026, 0.220, 0.052)),
    "Weapon_Trigger":    ((0.0, 0.024, 0.004), (0.0, 0.024, -0.020)),
    "Weapon_Selector":   ((0.021, 0.002, 0.036), (0.021, 0.098, 0.036)),
    "Weapon_MagRelease": ((0.0, 0.066, -0.020), (0.0, 0.066, -0.042)),
}

# gun geometry anchor points (gun-local metres) used by the animation system
GUN_MUZZLE = (0.0, 0.633, 0.055)
GUN_BOLT_HANDLE = (0.032, 0.130, 0.051)     # charging handle (right side of receiver)
GUN_MAG_GRAB = (0.0, 0.118, -0.075)         # where the support hand holds the magazine
GUN_MAG_SEAT = (0.0, 0.118, 0.010)          # magazine seated position (top of mag)
GUN_SELECTOR_KNOB = (0.024, 0.088, 0.040)
GUN_GRIP = (0.0, -0.034, -0.050)            # centre of pistol grip
GUN_HANDGUARD = (0.0, 0.262, 0.030)         # centre of lower handguard
GUN_REAR_SIGHT = (0.0, 0.176, 0.085)
GUN_BUTT = (0.0, -0.314, -0.012)
GUN_EJECTION = (0.030, 0.105, 0.060)
GUN_MAG_BOTTOM = (0.0, 0.118, -0.165)

# right-hand grip on the pistol grip: wrist position + hand basis in gun-local coords
# (re-calibrated by tools/calibrate_grips.py: zero hand/rifle triangle intersections)
GRIP_R = dict(
    wrist=(0.0405, -0.0579, -0.0447),
    F=(0.337, 0.904, 0.262),   # wrist -> knuckles: forward/up/right
    D=(0.901, -0.229, -0.369),  # back of the hand faces right/rear
)
# left-hand support grip on the handguard (fingers under the handguard, thumb on the left side)
GRIP_L = dict(
    wrist=(-0.0534, 0.2150, -0.0360),
    F=(-0.177, -0.928, -0.329),
    D=(-0.944, 0.066, 0.324),
)
# finger curls (mcp, pip, dip degrees) that go with the grips above
CURL_R = dict(Index=(25.8, 41.4, 23.0), Middle=(57.0, 71.8, 41.4), Ring=(60.7, 73.6, 44.2), Pinky=(62.6, 75.4, 46.0),
              Thumb=(9.3, 6.2, 4.1))
CURL_L = dict(Index=(32.3, 37.0, 23.1), Middle=(35.4, 40.0, 24.6), Ring=(38.5, 41.6, 26.2), Pinky=(41.6, 43.1, 27.7),
              Thumb=(12.5, 8.0, 4.5))


def _bone(name, head, tail, parent=None, deform=True, connect=False):
    return dict(name=name, head=tuple(head), tail=tuple(tail), parent=parent,
                deform=deform, connect=connect)


# --------------------------------------------------------------------------------------
# Weapon orientation helpers
# --------------------------------------------------------------------------------------
def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0, s], [0, 1, 0], [-s, 0, c]]


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def mat_vec(m, v):
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def weapon_rot(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """R maps weapon-local (x right, y muzzle, z up) -> armature space.

    yaw   > 0 : muzzle turns to the operator's LEFT (+X)
    pitch > 0 : muzzle goes UP
    roll  > 0 : rifle rolls clockwise seen from behind (top tilts RIGHT, -X)
    """
    R0 = rot_z(math.pi)  # gun-local -> armature when pointing straight forward (-Y)
    return mat_mul(rot_z(math.radians(yaw_deg)),
                   mat_mul(rot_x(math.radians(-pitch_deg)),
                           mat_mul(rot_y(math.radians(roll_deg)), R0)))


def weapon_matrix(pos, yaw=0.0, pitch=0.0, roll=0.0):
    """4x4 armature-space matrix for the weapon with origin at the trigger reference."""
    R = weapon_rot(yaw, pitch, roll)
    m = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            m[i][j] = R[i][j]
        m[i][3] = pos[i]
    return m


def anchor_matrix(anchor_local, target_arm, yaw=0.0, pitch=0.0, roll=0.0):
    """Weapon pose that places gun-local anchor point at target_arm (armature space)."""
    R = weapon_rot(yaw, pitch, roll)
    off = mat_vec(R, anchor_local)
    pos = [target_arm[i] - off[i] for i in range(3)]
    return weapon_matrix(pos, yaw, pitch, roll)


# Default low-ready pose (calibrated in render tests): trigger reference position.
GUN_REST_POS = (-0.025 + 0.070, -0.235, 1.115)
GUN_REST_ANGLES = (20.0, -32.0, 14.0)  # yaw, pitch, roll


def weapon_rest_matrix():
    return weapon_matrix(GUN_REST_POS, *GUN_REST_ANGLES)


# --------------------------------------------------------------------------------------
# Bone list
# --------------------------------------------------------------------------------------
def build_bones():
    b = []
    b.append(_bone("Root", (X0, 0.0, 0.0), (X0, -0.25, 0.0), None, deform=False))
    b.append(_bone("Hips", J["Hips"], J["Spine"], "Root"))
    b.append(_bone("Spine", J["Spine"], J["Spine1"], "Hips", connect=True))
    b.append(_bone("Spine1", J["Spine1"], J["Spine2"], "Spine", connect=True))
    b.append(_bone("Spine2", J["Spine2"], J["Neck"], "Spine1", connect=True))
    b.append(_bone("Neck", J["Neck"], J["Head"], "Spine2", connect=True))
    b.append(_bone("Head", J["Head"], J["HeadTop"], "Neck", connect=True))
    # aiming camera at the operator's right eye (for ADS clips in first person)
    b.append(_bone("Camera_ADS", EYE_R, (EYE_R[0], EYE_R[1] - 0.12, EYE_R[2]), "Head", deform=False))
    # Bodycam-style chest-mounted camera (parented to the chest bone)
    b.append(_bone("Camera_FPV", (X0, -0.272, 1.330), (X0, -0.472, 1.330), "Spine2", deform=False))

    for side, sgn in (("Left", 1), ("Right", -1)):
        def P(key, _sgn=sgn):
            p = J[key]
            return p if _sgn > 0 else mirror(p)

        b.append(_bone(f"{side}Clav", P("Clav"), P("Shoulder"), "Spine2"))
        b.append(_bone(f"{side}Arm", P("Shoulder"), P("Elbow"), f"{side}Clav", connect=True))
        b.append(_bone(f"{side}ForeArm", P("Elbow"), P("Wrist"), f"{side}Arm", connect=True))
        b.append(_bone(f"{side}Hand", P("Wrist"), P("Knuckle"), f"{side}ForeArm", connect=True))
        for fn in FINGERS:
            prev = f"{side}Hand"
            for i in range(1, 4):
                nm = f"{side}{fn}{i}"
                b.append(_bone(nm, P(f"{fn}{i}"), P(f"{fn}{i+1}"), prev, connect=(i > 1)))
                prev = nm
        b.append(_bone(f"{side}UpLeg", P("Hip"), P("Knee"), "Hips"))
        b.append(_bone(f"{side}Leg", P("Knee"), P("Ankle"), f"{side}UpLeg", connect=True))
        b.append(_bone(f"{side}Foot", P("Ankle"), P("Ball"), f"{side}Leg", connect=True))
        b.append(_bone(f"{side}Toe", P("Ball"), P("Toe"), f"{side}Foot", connect=True))

    W = weapon_rest_matrix()

    def wp(v):
        return tuple(W @ Vector(v))

    b.append(_bone("Weapon", wp((0, 0, 0)), wp((0, 0.22, 0)), "Root"))
    for nm in WEAPON_BONES[1:]:
        h, tl = GUN_SUB_BONES[nm]
        b.append(_bone(nm, wp(h), wp(tl), "Weapon"))

    # extra "fresh magazine" bone (duplicate mag mesh, hidden until a reload needs it)
    b.append(_bone("Weapon_MagB", wp(GUN_SUB_BONES["Weapon_Mag"][0]), wp(GUN_SUB_BONES["Weapon_Mag"][1]), "Weapon"))
    return b


# Gun part (empty/node name in ak-74m.glb) -> bone
GUN_PART_TO_BONE = {
    "Magazine_low_16": "Weapon_Mag",
    "Bolt_low_9": "Weapon_Bolt",
    "Trigger_low_8": "Weapon_Trigger",
    "Fire_Selector_low_22": "Weapon_Selector",
    "Magazine_Relese_low_6": "Weapon_MagRelease",
}
