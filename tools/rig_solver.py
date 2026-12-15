"""Procedural pose solver for the OperatorRig armature (pure math, no depsgraph).

Coordinate conventions (armature space, metres, Z-up, character faces -Y, left = +X):
  * x0 = rig_def.X0 is the symmetry plane
  * weapon-local frame: +Y muzzle, +Z top, +X rifle right side, origin = trigger reference

The solver computes armature-space pose matrices parent-first and keeps the local
channel values (quaternion + location) that Blender needs for keyframing.
"""
import math
import sys
import os

from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import rig_def  # noqa: E402

X0 = rig_def.X0

# Flexion axis for finger curls in the REST armature space: rotating a finger
# toward the palm (-Z) equals a rotation about armature +Y for the left hand and
# about -Y for the right hand.
THUMB_OPP_AXIS_REST = Vector((1, 0, 0))


def deg(a):
    return math.radians(a)


def euler_quat(pitch=0.0, yaw=0.0, roll=0.0):
    """World-space rotation delta from intuitive body angles (degrees).

    pitch > 0 : top tips FORWARD (-Y)      (bowing / leaning forward)
    yaw   > 0 : turns to the character's LEFT (+X)
    roll  > 0 : tilts to the character's RIGHT (-X)
    """
    q = Quaternion((0, 0, 1), deg(yaw)) @ Quaternion((1, 0, 0), deg(pitch)) @ Quaternion((0, 1, 0), deg(-roll))
    # check: Rx(p) maps +Z -> (0, -sin p, cos p) => top goes to -Y (forward) for p>0. ok
    # Ry(a) maps +Z -> (sin a, 0, cos a): for roll>0 we use -a => top goes to -X (right). ok
    return q


def quat_from_axes(f, d):
    """Rotation that maps the rest hand basis (F0, D0, T0) onto (f, d, f x d)."""
    f = f.normalized()
    d = (d - f * d.dot(f)).normalized()
    t = f.cross(d)
    m = Matrix((f, d, t)).transposed()
    return m


class Rig:
    def __init__(self, arm):
        self.arm = arm
        data = arm.data
        self.names = [b.name for b in data.bones]
        self.rest = {b.name: b.matrix_local.copy() for b in data.bones}
        self.rest_rot = {b.name: b.matrix_local.to_3x3() for b in data.bones}
        self.rest_y = {n: (self.rest_rot[n] @ Vector((0, 1, 0))).normalized() for n in self.names}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in data.bones}
        self.length = {b.name: b.length for b in data.bones}
        self.local_rest = {}
        for b in data.bones:
            if b.parent:
                self.local_rest[b.name] = self.rest[b.parent.name].inverted() @ self.rest[b.name]
            else:
                self.local_rest[b.name] = self.rest[b.name].copy()
        self.children = {n: [] for n in self.names}
        for n, p in self.parent.items():
            if p:
                self.children[p].append(n)
        self.order = []
        def walk(n):
            self.order.append(n)
            for c in self.children[n]:
                walk(c)
        for n, p in self.parent.items():
            if p is None:
                walk(n)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.P = {}          # armature-space pose matrices
        self.ch_rot = {}     # local channel quaternions
        self.ch_loc = {}     # local channel locations
        self.scales = {}     # bone -> uniform scale (default 1)

    def _base(self, name):
        par = self.parent[name]
        if par is None:
            return self.local_rest[name].copy()
        if par not in self.P:
            self.eval_down(par)
        return self.P[par] @ self.local_rest[name]

    def eval_down(self, name):
        """Make sure `name` and all its ancestors are evaluated (identity channels)."""
        chain = []
        n = name
        while n is not None and n not in self.P:
            chain.append(n)
            n = self.parent[n]
        for n in reversed(chain):
            if n in self.P:
                continue
            base = self._base(n)
            self.P[n] = base
            self.ch_rot[n] = Quaternion((1, 0, 0, 0))
            self.ch_loc[n] = Vector((0, 0, 0))

    # ------------------------------------------------------------------ posing
    def refresh(self, name):
        """Drop cached pose of `name` and all descendants (so they re-evaluate from parents)."""
        if name in self.P:
            del self.P[name]
        for c in self.children[name]:
            self.refresh(c)
        self.ch_rot.pop(name, None)
        self.ch_loc.pop(name, None)

    def set_delta(self, name, q_delta):
        """Rotate the bone by q_delta expressed in armature space (around its head)."""
        self.refresh(name)
        base = self._base(name)
        rb = base.to_3x3()
        qb = rb.to_quaternion()
        ch = qb.inverted() @ q_delta @ qb
        rw = q_delta.to_matrix() @ rb
        P = rw.to_4x4()
        P.translation = base.translation.copy()
        self.P[name] = P
        self.ch_rot[name] = ch
        self.ch_loc[name] = Vector((0, 0, 0))
        self._invalidate_children(name)

    def set_rot(self, name, r_world):
        """Set absolute armature-space rotation (3x3) keeping hierarchy translation."""
        self.refresh(name)
        base = self._base(name)
        rb = base.to_3x3()
        ch = (rb.inverted() @ r_world).to_quaternion()
        P = r_world.to_4x4()
        P.translation = base.translation.copy()
        self.P[name] = P
        self.ch_rot[name] = ch
        self.ch_loc[name] = Vector((0, 0, 0))
        self._invalidate_children(name)

    def set_pos(self, name, pos):
        """Translate the bone head to `pos` (armature space); keeps current rotation or base."""
        self.refresh(name)
        base = self._base(name)
        rb = base.to_3x3()
        cur_rot = self.P[name].to_3x3() if name in self.P else rb
        cur_ch = self.ch_rot.get(name, Quaternion((1, 0, 0, 0)))
        loc = rb.inverted() @ (Vector(pos) - base.translation)
        P = cur_rot.to_4x4()
        P.translation = Vector(pos)
        self.P[name] = P
        self.ch_rot[name] = cur_ch
        self.ch_loc[name] = loc
        # children that were already evaluated were positioned with the old pivot -> re-evaluate
        self._invalidate_children(name)

    def _invalidate_children(self, name):
        for c in self.children[name]:
            if c in self.P:
                del self.P[c]
            self._invalidate_children(c)

    def pose_pos_rot(self, name, pos, r_world):
        """Set both translation and rotation."""
        self.refresh(name)
        base = self._base(name)
        rb = base.to_3x3()
        loc = rb.inverted() @ (Vector(pos) - base.translation)
        ch = (rb.inverted() @ r_world).to_quaternion()
        P = r_world.to_4x4()
        P.translation = Vector(pos)
        self.P[name] = P
        self.ch_rot[name] = ch
        self.ch_loc[name] = loc
        self._invalidate_children(name)

    def orient_y(self, name, direction):
        """Point the bone's +Y axis along `direction` (armature space), minimal swing."""
        d = Vector(direction).normalized()
        q = self.rest_y[name].rotation_difference(d)
        self.set_rot(name, q.to_matrix() @ self.rest_rot[name])

    # ------------------------------------------------------------------ queries
    def rot(self, name):
        self.eval_down(name)
        return self.P[name].to_3x3()

    def pos(self, name):
        self.eval_down(name)
        return self.P[name].translation.copy()

    # ------------------------------------------------------------------ IK
    def ik2(self, upper, lower, target, pole, clamp=True):
        """Analytic two-bone IK: place the tail of `lower` at `target`."""
        self.eval_down(upper)
        S = self.pos(upper)
        L1 = self.length[upper]
        L2 = self.length[lower]
        T = Vector(target)
        d = T - S
        dist = d.length
        maxd = (L1 + L2) * 0.9995
        mind = abs(L1 - L2) + 0.01
        if dist > maxd:
            T = S + d * (maxd / dist)
            dist = maxd
        elif dist < mind and clamp:
            T = S + (d.normalized() if dist > 1e-6 else Vector((0, 0, -1))) * mind
            dist = mind
        u = (T - S).normalized()
        a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
        h2 = max(L1 * L1 - a * a, 0.0)
        h = math.sqrt(h2)
        pv = Vector(pole)
        v = pv - u * pv.dot(u)
        if v.length < 1e-5:
            v = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
        v.normalize()
        E = S + u * a + v * h
        self.orient_y(upper, E - S)
        self.orient_y(lower, T - E)
        return E, T

    def set_scale(self, name, s):
        self.scales[name] = float(s)

    # ------------------------------------------------------------------ output
    def channels(self):
        """Return {bone: (quat, loc)} for all bones (defaults for unposed)."""
        out = {}
        for n in self.names:
            out[n] = (self.ch_rot.get(n, Quaternion((1, 0, 0, 0))),
                      self.ch_loc.get(n, Vector((0, 0, 0))))
        return out

    def scale_dict(self):
        return dict(self.scales)


# --------------------------------------------------------------------------------------
# Hand frames & grips
# --------------------------------------------------------------------------------------
class HandInfo:
    """Rest-space hand basis + finger metadata, derived from the armature rest pose."""

    def __init__(self, rig):
        self.rig = rig
        self.s = {}
        for side, sg in (("Right", -1), ("Left", 1)):
            J = rig_def.J
            def P(k, _sg=sg):
                p = J[k]
                return Vector(p if _sg > 0 else rig_def.mirror(p))
            wrist = rig.pos(f"{side}Hand").copy() if False else rig.rest[f"{side}Hand"].translation.copy()
            knuckle = rig.rest[f"{side}{'Middle' if False else ''}Hand"].translation.copy() + (rig.rest_rot[f"{side}Hand"] @ Vector((0, rig.length[f"{side}Hand"], 0)))
            F = (knuckle - wrist).normalized()
            D = (rig.rest_rot[f"{side}Hand"] @ Vector((0, 0, 1)))
            # bone local Z may have been rolled arbitrarily; derive dorsal from thumb direction instead:
            thumb_dir = (P("Thumb4") - P("Thumb1")).normalized()
            # dorsal = perpendicular to F, pointing away from palm. In rest pose palm faces -Z.
            D = Vector((0, 0, 1))
            D = (D - F * D.dot(F)).normalized()
            T = F.cross(D) if side == "Left" else D.cross(F)  # thumb side
            if T.dot(thumb_dir) < 0:
                T = -T
            self.s[side] = dict(wrist=wrist, F=F, D=D, T=T, thumb_dir=thumb_dir,
                                flex_sign=(1.0 if side == "Left" else -1.0))

    def hand_rotation(self, side, f_world, d_world):
        """World rotation W (3x3) mapping rest hand -> posed hand (absolute)."""
        info = self.s[side]
        F0, D0 = info["F"], info["D"]
        T0 = F0.cross(D0)
        B0 = Matrix((F0, D0, T0)).transposed()   # columns F0 D0 T0
        fw = Vector(f_world).normalized()
        dw = Vector(d_world)
        dw = (dw - fw * dw.dot(fw)).normalized()
        tw = fw.cross(dw)
        G = Matrix((fw, dw, tw)).transposed()
        return G @ B0.inverted()

    def apply_hand(self, side, wrist_pos, f_world, d_world):
        """Set hand world pos + orientation (absolute)."""
        rig = self.rig
        W = self.hand_rotation(side, f_world, d_world)
        r_world = W @ rig.rest_rot[f"{side}Hand"]
        rig.pose_pos_rot(f"{side}Hand", wrist_pos, r_world)
        return W

    # -- fingers -----------------------------------------------------------
    def curl_fingers(self, side, curls):
        """curls: dict finger -> (mcp, pip, dip) degrees. Order: Thumb, Index, Middle, Ring, Pinky."""
        rig = self.rig
        info = self.s[side]
        W = rig.rot(f"{side}Hand") @ rig.rest_rot[f"{side}Hand"].inverted()  # rest->posed rotation
        flex_axis = (W @ Vector((0, 1, 0))).normalized()
        sign = info["flex_sign"]
        for fn in rig_def.FINGERS:
            c = curls.get(fn, (0, 0, 0))
            for i in range(1, 4):
                bone = f"{side}{fn}{i}"
                ang = deg(c[i - 1]) * sign
                if fn == "Thumb":
                    # thumb: opposition toward the palm + small flexion
                    opp_axis = (W @ THUMB_OPP_AXIS_REST).normalized()
                    q = Quaternion(opp_axis, deg(c[i - 1]) * 1.0)
                    q = q @ Quaternion(flex_axis, ang * 0.35)
                else:
                    q = Quaternion(flex_axis, ang)
                rig.set_delta(bone, q)
