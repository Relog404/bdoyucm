"""High-level pose kit: body stance, weapon placement and world-space hand grips.

Built on rig_solver.Rig. Every pose function writes channels into the Rig state;
`apply_channels(arm, rig)` pushes them to Blender pose bones.
"""
import math
import sys
import os

from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rig_def  # noqa: E402
from rig_solver import Rig, HandInfo, euler_quat, deg  # noqa: E402

X0 = rig_def.X0
V = Vector


def rot_x_deg(a):
    import math
    c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
    return [[1, 0, 0], [0, c, -s], [0, s, c]]


def q_pitch(a):
    return Quaternion((1, 0, 0), deg(a))


def q_yaw(a):
    return Quaternion((0, 0, 1), deg(a))


def q_roll(a):
    return Quaternion((0, 1, 0), deg(a))


class Poser:
    def __init__(self, arm):
        self.arm = arm
        self.rig = Rig(arm)
        self.hands = HandInfo(self.rig)

    # ------------------------------------------------------------------ body
    def root(self, x=0.0, y=0.0, z=0.0, yaw=0.0):
        """Translate + yaw the whole character (armature space)."""
        r = self.rig
        r.eval_down("Root")
        base = r.P["Root"]
        q = q_yaw(yaw)
        M = (Matrix.Translation((x, y, z)) @ q.to_matrix().to_4x4() @ Matrix.Translation(-0.0 * V((0, 0, 0))))
        M.translation = V((x, y, z)) + base.translation
        r.pose_pos_rot("Root", M.translation, q.to_matrix() @ base.to_3x3())

    def body(self, hips_off=(0, 0, 0), hips=(0, 0, 0), spine=(0, 0, 0), spine1=(0, 0, 0),
             spine2=(0, 0, 0), neck=(0, 0, 0), head=(0, 0, 0), clav_l=(0, 0, 0), clav_r=(0, 0, 0)):
        """Apply body deltas. Angles are (pitch, yaw, roll) degrees, armature space.

        hips_off: extra translation of the hips relative to the root.
        """
        r = self.rig
        # Idempotent: always derive the hips position from the parent (Root) chain, not from a
        # previously posed hips, so calling body() twice in one frame does not accumulate offsets.
        r.refresh("Hips")
        r.eval_down("Hips")
        hp = r.P["Hips"].translation + V(hips_off)
        r.pose_pos_rot("Hips", hp, euler_quat(*hips).to_matrix() @ r.rest_rot["Hips"])
        r.set_delta("Spine", euler_quat(*spine))
        r.set_delta("Spine1", euler_quat(*spine1))
        r.set_delta("Spine2", euler_quat(*spine2))
        r.set_delta("Neck", euler_quat(*neck))
        r.set_delta("Head", euler_quat(*head))
        r.set_delta("LeftClav", euler_quat(*clav_l))
        r.set_delta("RightClav", euler_quat(*clav_r))

    def leg(self, side, foot_pos, foot_yaw=0.0, foot_pitch=0.0, foot_roll=0.0, knee_pole=None,
            hip_yaw=0.0, hip_roll=0.0, hip_pitch=0.0):
        """IK a leg so the ankle sits at `foot_pos` (armature space) with the given foot rotation."""
        r = self.rig
        up = f"{side}UpLeg"
        r.eval_down(up)
        ankle_rest = r.rest[f"{side}Foot"].translation
        # rotate the up-leg around the hip first (splay), IK follows
        r.set_delta(up, euler_quat(pitch=hip_pitch, yaw=hip_yaw, roll=hip_roll))
        # knee points forward (-Y) and slightly outwards
        if knee_pole is None:
            sgn = 1 if side == "Left" else -1
            knee_pole = (sgn * 0.22, -1.0, 0.0)
        # the ankle target is the foot bone head
        E, T = r.ik2(up, f"{side}Leg", foot_pos, pole=knee_pole)
        # orient the foot: absolute rotation applied to the rest foot orientation
        r.set_rot(f"{side}Foot", euler_quat(pitch=foot_pitch, yaw=foot_yaw, roll=foot_roll).to_matrix() @ r.rest_rot[f"{side}Foot"])
        # toe stays aligned unless set separately
        return E, T

    def foot_flat(self, side, pos, yaw=0.0):
        self.leg(side, pos, foot_yaw=yaw, foot_pitch=0.0)

    # ------------------------------------------------------------------ weapon
    def weapon(self, pos, yaw=0.0, pitch=0.0, roll=0.0):
        """Place the rifle: `pos` is the trigger-reference origin (armature space)."""
        r = self.rig
        M = rig_def.weapon_matrix(pos, yaw, pitch, roll)
        r.pose_pos_rot("Weapon", M.translation, M.to_3x3())
        return M

    def weapon_at(self, anchor_local, target, yaw=0.0, pitch=0.0, roll=0.0):
        """Place the rifle so gun-local `anchor_local` sits at armature-space `target`."""
        r = self.rig
        M = rig_def.anchor_matrix(anchor_local, target, yaw, pitch, roll)
        r.pose_pos_rot("Weapon", M.translation, M.to_3x3())
        return M

    def weapon_matrix(self):
        r = self.rig
        r.eval_down("Weapon")
        return r.P["Weapon"].copy()

    # ------------------------------------------------------------------ attached weapon
    def frame_delta(self, frame="Spine2"):
        """World delta matrix D of a body frame: pose(frame) @ rest(frame)^-1."""
        r = self.rig
        if frame == "World":
            return Matrix.Identity(4)
        r.eval_down(frame)
        if frame == "Camera_FPV":
            return r.P[frame] @ r.rest[frame].inverted()
        return r.P[frame] @ r.rest[frame].inverted()

    def weapon_attached(self, pos, yaw=0.0, pitch=0.0, roll=0.0, frame="Spine2"):
        """Place the rifle relative to a rest-space pose and attach it to a body frame.

        `pos,yaw,pitch,roll` describe the pose in REST armature space; the frame delta
        (hips offset, spine lean, bob...) is then applied so the weapon rides the torso.
        Returns the final armature-space matrix.
        """
        r = self.rig
        base = rig_def.weapon_matrix(pos, yaw, pitch, roll)
        M = self.frame_delta(frame) @ base
        r.pose_pos_rot("Weapon", M.translation, M.to_3x3())
        return M

    def weapon_attached_anchor(self, anchor_local, target_rest, yaw=0.0, pitch=0.0, roll=0.0, frame="Spine2"):
        """Attach the rifle so a gun-local anchor lands on `target_rest` (rest armature space)."""
        base = rig_def.anchor_matrix(anchor_local, target_rest, yaw, pitch, roll)
        r = self.rig
        M = self.frame_delta(frame) @ base
        r.pose_pos_rot("Weapon", M.translation, M.to_3x3())
        return M

    def sub_bone(self, name, loc=(0, 0, 0), rot=(0, 0, 0)):
        """Offset a weapon sub-bone in gun-local metres / degrees (pitch, yaw, roll)."""
        r = self.rig
        r.eval_down(name)
        par = r.parent[name]
        pm = r.P[par] if par in r.P else None
        if pm is None:
            r.eval_down(par)
            pm = r.P[par]
        # rest local matrix of the sub-bone (relative to Weapon)
        loc_rest = r.local_rest[name]
        dloc = Matrix.Translation(V(loc))
        drot = euler_quat(*rot).to_matrix().to_4x4()
        # apply offset in gun-local axes
        world = pm @ (dloc @ drot @ loc_rest)
        r.pose_pos_rot(name, world.translation, world.to_3x3())

    # ------------------------------------------------------------------ hands
    def _gun_hand(self, side, wrist_local, f_local, d_local, Wm, pole=None):
        """Solve IK for one arm so the hand matches the given gun-local grip frame."""
        r = self.rig
        R = Wm.to_3x3()
        wrist = Wm @ V(wrist_local)
        f_w = (R @ V(f_local))
        d_w = (R @ V(d_local))
        sgn = 1 if side == "Left" else -1
        if pole is None:
            pole = (sgn * 0.75, 0.35, -0.55) if side == "Left" else (-0.55, 0.65, -0.55)
        r.eval_down(f"{side}Arm")
        E, T = r.ik2(f"{side}Arm", f"{side}ForeArm", wrist, pole=pole)
        self.hands.apply_hand(side, T, f_w, d_w)
        return E, T, wrist

    def grip_right(self, Wm=None, curls=None):
        """Right hand on the pistol grip; trigger finger is separate."""
        if Wm is None:
            Wm = self.weapon_matrix()
        g = rig_def.GRIP_R
        self._gun_hand("Right", g["wrist"], g["F"], g["D"], Wm)
        c = dict(rig_def.CURL_R)
        if curls:
            c.update(curls)
        self.hands.curl_fingers("Right", c)

    def grip_left(self, Wm=None, curls=None):
        """Left hand supporting the handguard from below."""
        if Wm is None:
            Wm = self.weapon_matrix()
        g = rig_def.GRIP_L
        self._gun_hand("Left", g["wrist"], g["F"], g["D"], Wm)
        c = dict(rig_def.CURL_L)
        if curls:
            c.update(curls)
        self.hands.curl_fingers("Left", c)

    def left_free(self, wrist_pos, f_world, d_world, curls=None):
        """Place the left hand freely in world space (for mag changes, charge, etc.)."""
        r = self.rig
        sgn = 1
        r.ik2("LeftArm", "LeftForeArm", V(wrist_pos), pole=(0.55, 0.65, -0.55))
        self.hands.apply_hand("Left", V(wrist_pos), V(f_world), V(d_world))
        c = dict(Index=(35, 40, 25), Middle=(40, 45, 28), Ring=(45, 48, 30), Pinky=(48, 50, 32), Thumb=(22, 15, 8))
        if curls:
            c.update(curls)
        self.hands.curl_fingers("Left", c)

    def right_free(self, wrist_pos, f_world, d_world, curls=None):
        r = self.rig
        r.ik2("RightArm", "RightForeArm", V(wrist_pos), pole=(-0.55, 0.65, -0.55))
        self.hands.apply_hand("Right", V(wrist_pos), V(f_world), V(d_world))
        c = dict(Index=(35, 40, 25), Middle=(40, 45, 28), Ring=(45, 48, 30), Pinky=(48, 50, 32), Thumb=(22, 15, 8))
        if curls:
            c.update(curls)
        self.hands.curl_fingers("Right", c)

    def trigger_finger(self, pull=0.0, extended=False):
        """0 = relaxed along the receiver, 1 = full pull on the trigger."""
        if extended:
            self.hands.curl_fingers("Right", dict(Index=(6, 8, 5)))
        else:
            self.hands.curl_fingers("Right", dict(Index=(28 + 26 * pull, 45 + 18 * pull, 25 + 10 * pull)))

    # ------------------------------------------------------------------ weapon parts (gun-local frame)
    def _gun_local_rest(self, name):
        inv = getattr(self, "_glr_cache", None)
        if inv is None:
            W_rest = rig_def.weapon_rest_matrix()
            inv = {n: W_rest.inverted() @ self.rig.rest[n] for n in
                   list(rig_def.WEAPON_BONES) + ["Weapon_MagB"]}
            self._glr_cache = inv
        return inv[name]

    def part_in_gun(self, name, offset=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), pivot=None):
        """Pose a weapon sub-bone (mag, bolt...) relative to the gun-local frame.

        offset: metres in gun-local axes (+Y muzzle, +Z up, +X right)
        rot   : degrees (yaw about Z, pitch about X [+ = bottom swings toward muzzle], roll about Y)
        pivot : optional gun-local pivot point for the rotation (default: bone origin)
        Returns the resulting world matrix.
        """
        r = self.rig
        r.eval_down("Weapon")
        Wm = r.P["Weapon"]
        R = Matrix.Identity(4)
        if any(rot):
            import math
            ry = Matrix(rig_def.rot_z(math.radians(rot[0]))).to_4x4()
            rx = Matrix(rot_x_deg(rot[1])).to_4x4()
            rr = Matrix(rig_def.rot_y(math.radians(rot[2]))).to_4x4()
            R = ry @ rx @ rr
        T = Matrix.Translation(Vector(offset))
        if pivot is not None:
            Pv = Matrix.Translation(Vector(pivot))
            T = T @ Pv @ R @ Pv.inverted()
        else:
            T = T @ R
        M = Wm @ T @ self._gun_local_rest(name)
        r.pose_pos_rot(name, M.translation, M.to_3x3())
        return M

    def part_world(self, name, offset=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), pivot=None):
        """Compute the world matrix of a sub-bone without storing it (for queries)."""
        r = self.rig
        r.eval_down("Weapon")
        Wm = r.P["Weapon"]
        R = Matrix.Identity(4)
        if any(rot):
            import math
            ry = Matrix(rig_def.rot_z(math.radians(rot[0]))).to_4x4()
            rx = Matrix(rot_x_deg(rot[1])).to_4x4()
            rr = Matrix(rig_def.rot_y(math.radians(rot[2]))).to_4x4()
            R = ry @ rx @ rr
        T = Matrix.Translation(Vector(offset))
        if pivot is not None:
            Pv = Matrix.Translation(Vector(pivot))
            T = T @ Pv @ R @ Pv.inverted()
        else:
            T = T @ R
        return Wm @ T @ self._gun_local_rest(name)

    def set_part_world(self, name, M_world):
        """Set a sub-bone to an absolute world matrix."""
        r = self.rig
        r.pose_pos_rot(name, M_world.translation, M_world.to_3x3())

    def gun_world(self, local_pos):
        """World position of a gun-local point under the current weapon pose."""
        r = self.rig
        r.eval_down("Weapon")
        return r.P["Weapon"] @ Vector(local_pos)

    def gun_matrix(self):
        r = self.rig
        r.eval_down("Weapon")
        return r.P["Weapon"].copy()

    def reset_parts(self, mag_visible=True, fresh_visible=False, bolt=0.0):
        """Standard weapon part state (every clip calls this so no state leaks between clips)."""
        r = self.rig
        self.part_in_gun("Weapon_Trigger", (0, 0, 0), (0.0, 0.0, 0.0))
        self.part_in_gun("Weapon_Selector", (0, 0, 0), (0, 0, 0))
        self.part_in_gun("Weapon_MagRelease", (0, 0, 0), (0, 0, 0))
        self.part_in_gun("Weapon_Bolt", (0.0, -float(bolt), 0.0), (0, 0, 0))
        self.part_in_gun("Weapon_Mag", (0, 0, 0), (0, 0, 0))
        self.part_in_gun("Weapon_MagB", (0, 0, 0), (0, 0, 0))
        r.set_scale("Weapon_Mag", 1.0 if mag_visible else 0.001)
        r.set_scale("Weapon_MagB", 1.0 if fresh_visible else 0.001)
        for nm in ("Weapon_Bolt", "Weapon_Trigger", "Weapon_Selector", "Weapon_MagRelease"):
            r.set_scale(nm, 1.0)

    def set_part_scale(self, name, s):
        self.rig.set_scale(name, float(s))

    # ------------------------------------------------------------------ hand on object
    def hand_on(self, side, M_obj, wrist_local, f_local, d_local, curls=None, pole=None):
        """Pose a hand so it grips a carried object whose world matrix is M_obj.

        wrist_local / f_local / d_local are expressed in the object's local frame.
        """
        r = self.rig
        R = M_obj.to_3x3()
        wrist = M_obj @ Vector(wrist_local)
        f_w = R @ Vector(f_local)
        d_w = R @ Vector(d_local)
        sgn = 1 if side == "Left" else -1
        if pole is None:
            pole = (sgn * 0.8, 0.45, -0.35)
        r.ik2(f"{side}Arm", f"{side}ForeArm", wrist, pole=pole)
        self.hands.apply_hand(side, wrist, f_w, d_w)
        if curls is not None:
            self.hands.curl_fingers(side, curls)
        return wrist

    # ------------------------------------------------------------------ weapon parts
    def mag_pose(self, world_matrix):
        """Set the seated magazine bone to an absolute armature-space matrix."""
        r = self.rig
        r.eval_down("Weapon_Mag")
        r.pose_pos_rot("Weapon_Mag", world_matrix.translation, world_matrix.to_3x3())

    def fresh_mag_pose(self, world_matrix):
        """Set the fresh/spare magazine bone (Weapon_MagB) to an absolute matrix."""
        r = self.rig
        r.eval_down("Weapon_MagB")
        r.pose_pos_rot("Weapon_MagB", world_matrix.translation, world_matrix.to_3x3())

    def mag_rest_in_gun(self):
        """Snap Weapon_Mag back to its seated (rest) local position under the weapon."""
        r = self.rig
        r.eval_down("Weapon")
        W = r.P["Weapon"]
        M = W @ r.local_rest["Weapon_Mag"]
        r.pose_pos_rot("Weapon_Mag", M.translation, M.to_3x3())

    def fresh_mag_in_gun(self):
        r = self.rig
        r.eval_down("Weapon")
        W = r.P["Weapon"]
        M = W @ r.local_rest["Weapon_MagB"]
        r.pose_pos_rot("Weapon_MagB", M.translation, M.to_3x3())

    def mag_world_rest(self):
        r = self.rig
        r.eval_down("Weapon")
        return r.P["Weapon"] @ r.local_rest["Weapon_Mag"]

    # ------------------------------------------------------------------ output
    def channels(self):
        return self.rig.channels()

    def scale_dict(self):
        return self.rig.scale_dict()

    def apply(self):
        ch = self.rig.channels()
        sc = self.rig.scales
        for pb in self.arm.pose.bones:
            q, l = ch.get(pb.name, (Quaternion((1, 0, 0, 0)), V((0, 0, 0))))
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = q
            pb.location = l
            sv = sc.get(pb.name, 1.0)
            pb.scale = (sv, sv, sv)
