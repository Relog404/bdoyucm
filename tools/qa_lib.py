"""Shared geometry-clearance helpers: BVHs for torso / head / gun + signed distance tests.

Used by qa_check.py and calibrate_holds.py.
"""
import os
import sys

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import rig_def  # noqa: E402

FINGER_NAMES = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _core_group(nm):
    """Return (side, core) for a deform group name, else (None, None)."""
    for side in ("Left", "Right"):
        if nm.startswith(side):
            core = nm[len(side):]
            while core and core[-1].isdigit():
                core = core[:-1]
            return side, core
    return None, None


class BodyGeo:
    """Classified body vertices + BVH builders for a posed (evaluated) body."""

    def __init__(self, blend=None):
        if "OperatorRig" not in bpy.data.objects:
            bpy.ops.wm.open_mainfile(filepath=blend or os.path.join(ROOT, "work", "rigged.blend"))
        self.arm = bpy.data.objects["OperatorRig"]
        self.body = bpy.data.objects["Operator_Body"]
        self.head = bpy.data.objects["Operator_Head"]
        self.gun = bpy.data.objects["AK74M"]
        self.fresh = bpy.data.objects["AK_FreshMag"]
        self._classify()

    def _classify(self):
        body = self.body
        gidx = {g.index: g.name for g in body.vertex_groups}
        self.torso_idx = []      # no arm influence at all (spine, chest, hips, legs, neck)
        self.upperarm_idx = []   # upper-arm dominated
        self.forearm_idx = []    # forearm dominated
        self.hand_idx = []       # palm / back of hand
        self.finger_idx = []     # fingers
        self.not_hand_idx = []   # everything that must NOT touch the gun (torso + upper arm + forearm)
        for v in body.data.vertices:
            w = {"Arm": 0.0, "ForeArm": 0.0, "Hand": 0.0, "Finger": 0.0}
            for ge in v.groups:
                nm = gidx.get(ge.group, "")
                side, core = _core_group(nm)
                if side is None:
                    continue
                if core in FINGER_NAMES:
                    w["Finger"] += ge.weight
                elif core in ("ForeArm", "Hand", "Arm"):
                    w[core] += ge.weight
            arm = w["Arm"] + w["ForeArm"] + w["Hand"] + w["Finger"]
            if arm < 0.20:
                self.torso_idx.append(v.index)
            if w["Finger"] > 0.5:
                self.finger_idx.append(v.index)
            elif w["Hand"] > 0.5:
                self.hand_idx.append(v.index)
            elif w["ForeArm"] > 0.5:
                self.forearm_idx.append(v.index)
            elif w["Arm"] > 0.5:
                self.upperarm_idx.append(v.index)
            if w["Hand"] + w["Finger"] < 0.35:
                self.not_hand_idx.append(v.index)

    # ------------------------------------------------------------------ evaluation
    @staticmethod
    def _eval(obj):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ev.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        polys = [tuple(p.vertices) for p in me.polygons]
        ev.to_mesh_clear()
        return verts, polys

    def snapshot(self):
        """Evaluate every mesh now (call after posing) and return a GeoState."""
        bv, bp = self._eval(self.body)
        hv, hp = self._eval(self.head)
        gv, gp = self._eval(self.gun)
        return GeoState(bv, bp, hv, hp, gv, gp, self)


class GeoState:
    def __init__(self, bv, bp, hv, hp, gv, gp, geo):
        self.bv, self.bp, self.hv, self.hp, self.gv, self.gp = bv, bp, hv, hp, gv, gp
        self.geo = geo
        self._torso_bvh = None
        self._head_bvh = None
        self._gun_bvh = None

    def _sub_bvh(self, idx):
        m = {vi: k for k, vi in enumerate(idx)}
        vv = [self.bv[i] for i in idx]
        pp = [tuple(m[i] for i in p) for p in self.bp if all(i in m for i in p)]
        return BVHTree.FromPolygons(vv, pp)

    def torso_bvh(self):
        if self._torso_bvh is None:
            self._torso_bvh = self._sub_bvh(self.geo.torso_idx)
        return self._torso_bvh

    def not_hand_bvh(self):
        """Torso + upper arms + forearms (the parts the rifle must never cut through)."""
        return self._sub_bvh(self.geo.not_hand_idx)

    def head_bvh(self):
        if self._head_bvh is None:
            self._head_bvh = BVHTree.FromPolygons(self.hv, self.hp)
        return self._head_bvh

    def gun_bvh(self):
        if self._gun_bvh is None:
            self._gun_bvh = BVHTree.FromPolygons(self.gv, self.gp)
        return self._gun_bvh

    # ------------------------------------------------------------------ tests
    @staticmethod
    def sdist(bvh, p):
        """Unsigned distance from point p to the surface represented by bvh."""
        loc, nrm, idx, d = bvh.find_nearest(p)
        return None if loc is None else d

    def min_dist(self, bvh, samples=350, step_pts=None):
        """min distance of gun verts (+ optional world points) to a surface bvh.

        samples=None measures EVERY rifle vertex (exact); an int strides the vertex list.
        """
        worst = (1e9, None)
        step = 1 if not samples else max(1, len(self.gv) // samples)
        for i in range(0, len(self.gv), step):
            d = self.sdist(bvh, self.gv[i])
            if d is not None and d < worst[0]:
                worst = (d, "v%d" % i)
        if step_pts:
            for nm, wp in step_pts.items():
                d = self.sdist(bvh, wp)
                if d is not None and d < worst[0]:
                    worst = (d, nm)
        return worst

    def gun_vs_torso(self, samples=None, step_pts=None):
        return self.min_dist(self.torso_bvh(), samples=samples, step_pts=step_pts)

    def gun_vs_body(self, samples=None, step_pts=None):
        """Gun vs (torso + upper arms + forearms) — excludes the gripping hands. Exact (all verts)."""
        return self.min_dist(self.not_hand_bvh(), samples=samples, step_pts=step_pts)

    def gun_vs_head(self, samples=None):
        return self.min_dist(self.head_bvh(), samples=samples)

    def gun_overlap_body(self):
        """(gun, body-without-hands) polygon intersection count — hard fail if > 0."""
        return self.gun_bvh().overlap(self.not_hand_bvh())

    def gun_overlap_torso(self):
        return self.gun_bvh().overlap(self.torso_bvh())

    # ---------------------------------------------------------------- fingers
    # The gun mesh has outward normals (signed volume > 0), so the normal-sign test is
    # reliable for it: (p - nearest).normal < 0  =>  the point is inside the gun solid.
    def subset_bvh(self, idx):
        """BVH of the body polygons whose vertices all belong to `idx`."""
        return self._sub_bvh(idx)

    def tris_overlap_gun(self, idx):
        """Exact triangle-triangle intersections between body subset `idx` and the rifle."""
        return len(self.subset_bvh(idx).overlap(self.gun_bvh()))

    def fingers_overlap_gun(self):
        """Triangle intersections of fingers + palm with the rifle (the ground-truth test)."""
        return self.tris_overlap_gun(self.geo.finger_idx + self.geo.hand_idx)

    def fingers_vs_gun(self, idx=None, thresh=0.002):
        """(count, max_depth) of finger verts inside the gun solid."""
        bvh = self.gun_bvh()
        idx = self.geo.finger_idx if idx is None else idx
        n = 0
        dmax = 0.0
        for i in idx:
            p = self.bv[i]
            loc, nrm, fi, d = bvh.find_nearest(p)
            if loc is None or d < thresh:
                continue
            if (p - loc).dot(nrm) < 0:
                n += 1
                dmax = max(dmax, d)
        return n, dmax

    def part_vs_gun(self, idx, thresh=0.002):
        return self.fingers_vs_gun(idx=idx, thresh=thresh)

    def hand_vs_gun(self, thresh=0.002):
        return self.fingers_vs_gun(idx=self.geo.hand_idx, thresh=thresh)

    def finger_clearance(self, idx=None):
        """min distance from finger verts to the gun surface (positive = outside)."""
        bvh = self.gun_bvh()
        idx = self.geo.finger_idx if idx is None else idx
        dmin = 1e9
        for i in idx:
            loc, nrm, fi, d = bvh.find_nearest(self.bv[i])
            if loc is None:
                continue
            sgn = -d if (self.bv[i] - loc).dot(nrm) < 0 else d
            if sgn < dmin:
                dmin = sgn
        return dmin
