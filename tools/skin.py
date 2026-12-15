#!/usr/bin/env python3
"""Compute skin weights for the operator mesh (and rigid-bind the AK-74M), parent
everything to the armature and save work/rigged.blend.

The operator GLB ships without a skeleton, so weights are computed analytically:
inverse-distance blending to bone segments with region gates (side, z-height,
headgear rigid to Head, fingers restricted to their own hand).

Run:  LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/skin.py
"""
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rig_def  # noqa: E402

WORK = os.path.join(ROOT, "work")


def log(*a):
    print("[skin]", *a, flush=True)


def seg_dist(pts, a, b):
    """Distance from points (N,3) to segment a-b."""
    ab = b - a
    L2 = float(ab @ ab)
    t = np.clip(((pts - a) @ ab) / max(L2, 1e-12), 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


# skinning segment overrides (start, end) in armature space; defaults to bone head/tail
def skin_segments():
    J = rig_def.J
    X0 = rig_def.X0
    segs = {}
    segs["Hips"] = ((X0, 0.012, 0.880), (X0, 0.014, 1.045))
    segs["Spine"] = (J["Spine"], J["Spine1"])
    segs["Spine1"] = (J["Spine1"], J["Spine2"])
    segs["Spine2"] = (J["Spine2"], J["Neck"])
    segs["Neck"] = ((X0, 0.022, 1.435), (X0, 0.026, 1.545))
    segs["Head"] = ((X0, 0.026, 1.545), (X0, 0.026, 1.820))
    for side, sgn in (("Left", 1), ("Right", -1)):
        def P(k, _s=sgn):
            p = J[k]
            return np.array(p if _s > 0 else rig_def.mirror(p), dtype=np.float64)
        segs[f"{side}Clav"] = (P("Clav"), P("Shoulder"))
        segs[f"{side}Arm"] = (P("Shoulder"), P("Elbow"))
        segs[f"{side}ForeArm"] = (P("Elbow"), P("Wrist"))
        segs[f"{side}Hand"] = (P("Wrist"), P("Knuckle"))
        for fn in rig_def.FINGERS:
            for i in range(1, 4):
                segs[f"{side}{fn}{i}"] = (P(f"{fn}{i}"), P(f"{fn}{i+1}"))
        # thigh segment starts a bit above the hip joint so the buttock follows the thigh part-way
        hip = P("Hip")
        segs[f"{side}UpLeg"] = ((hip[0] * 0.92 + X0 * 0.08, hip[1], 0.900), P("Knee"))
        segs[f"{side}Leg"] = (P("Knee"), P("Ankle"))
        segs[f"{side}Foot"] = (P("Ankle"), P("Ball"))
        segs[f"{side}Toe"] = (P("Ball"), P("Toe"))
    return segs


def compute_weights(arm_obj, op):
    me = op.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    V = co.reshape(-1, 3)
    X0 = rig_def.X0
    segs = skin_segments()
    names = list(segs.keys())
    B = len(names)
    D = np.empty((n, B), dtype=np.float64)
    for j, nm in enumerate(names):
        a = np.array(segs[nm][0], dtype=np.float64)
        b = np.array(segs[nm][1], dtype=np.float64)
        D[:, j] = seg_dist(V, a, b)
    # ---- gates ---------------------------------------------------------------------
    G = np.ones((n, B), dtype=np.float64)
    x = V[:, 0]
    z = V[:, 2]
    side_of_vert = np.where(x >= X0, 1, -1)
    for j, nm in enumerate(names):
        if nm.startswith("Left"):
            s = 1
        elif nm.startswith("Right"):
            s = -1
        else:
            s = 0
        if s != 0:
            wrong = side_of_vert != s
            G[wrong, j] = 0.0
        # legs: fade out above the pelvis so hip pouches/belt stay on Hips
        if nm.endswith("UpLeg") or nm.endswith("Leg") or nm.endswith("Foot") or nm.endswith("Toe"):
            G[:, j] *= np.clip((1.00 - z) / 0.14, 0.0, 1.0)
        # arms: fade out in the torso core so the vest stays on the spine
        if nm.endswith("Arm") or nm.endswith("ForeArm") or nm.endswith("Hand"):
            G[:, j] *= np.clip((np.abs(x - X0) - 0.10) / 0.06, 0.0, 1.0)
        # head is dominated by the Head bone; fade Head weight near/below the neck base
        if nm == "Head":
            G[:, j] *= np.clip((z - 1.46) / 0.08, 0.0, 1.0)
        if nm == "Neck":
            G[:, j] *= np.clip((z - 1.30) / 0.06, 0.0, 1.0) * np.clip((1.72 - z) / 0.06, 0.0, 1.0)
        if nm in ("Spine2",):
            G[:, j] *= np.clip((1.66 - z) / 0.08, 0.0, 1.0)
        # fingers only matter very close to the hand
        if any(fnm in nm for fnm in rig_def.FINGERS):
            G[:, j] *= np.clip((np.abs(x - X0) - 0.50) / 0.06, 0.0, 1.0)
            if "Thumb" not in nm:
                G[:, j] *= np.clip((np.abs(x - X0) - 0.60) / 0.04, 0.0, 1.0)
    # ---- inverse distance weights --------------------------------------------------
    eps = 0.012
    W = G / np.power(D + eps, 4.0)
    # keep only the 4 strongest bones per vertex
    idx = np.argsort(-W, axis=1)[:, 4:]
    rows = np.arange(n)[:, None]
    W[rows, idx] = 0.0
    s = W.sum(axis=1, keepdims=True)
    # vertices with no valid candidate (should not happen): fallback to Spine1
    bad = (s[:, 0] <= 1e-12)
    if bad.any():
        log("fallback verts:", int(bad.sum()))
        W[bad, names.index("Spine1")] = 1.0
        s = W.sum(axis=1, keepdims=True)
    W /= s
    # ---- smoothing over mesh edges (2 passes), keeps side separation ------------------
    edges = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    # only smooth between vertices on the same side for limb bones? smoothing is safe globally
    def smooth(W, iters=2, lam=0.5):
        deg = np.zeros(n)
        np.add.at(deg, edges[:, 0], 1)
        np.add.at(deg, edges[:, 1], 1)
        deg = np.maximum(deg, 1)
        for _ in range(iters):
            acc = np.zeros_like(W)
            np.add.at(acc, edges[:, 0], W[edges[:, 1]])
            np.add.at(acc, edges[:, 1], W[edges[:, 0]])
            W = (1 - lam) * W + lam * (acc / deg[:, None])
            W = np.where(W < 0.004, 0.0, W)
            W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-12)
        return W
    W = smooth(W, iters=2, lam=0.5)
    return names, W


def write_weights(obj, names, W):
    me = obj.data
    for nm in names:
        if nm not in obj.vertex_groups:
            obj.vertex_groups.new(name=nm)
    for j, nm in enumerate(names):
        vg = obj.vertex_groups[nm]
        w = W[:, j]
        nz = np.nonzero(w > 0.003)[0]
        if len(nz) == 0:
            continue
        q = np.round(w[nz] * 200) / 200.0
        for val in np.unique(q):
            sel = nz[q == val]
            vg.add(sel.tolist(), float(val), "REPLACE")


def main():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "rigged_base.blend"))
    op = bpy.data.objects["Operator_Body"]
    head = bpy.data.objects["Operator_Head"]
    arm = bpy.data.objects["OperatorRig"]
    gun = bpy.data.objects["AK74M"]
    fresh = bpy.data.objects["AK_FreshMag"]

    names, W = compute_weights(arm, op)
    log("materials:", [m.name if m else "" for m in op.data.materials])
    write_weights(op, names, W)
    # headgear is rigidly bound to the Head bone
    Wh = np.zeros((len(head.data.vertices), len(names)))
    Wh[:, names.index("Head")] = 1.0
    write_weights(head, names, Wh)
    log("weights assigned; body verts:", len(op.data.vertices), "head verts:", len(head.data.vertices))

    # parent to armature
    for o in (op, head, gun, fresh):
        o.parent = arm
        o.matrix_parent_inverse = Matrix.Identity(4)
    for o in (op, head, gun, fresh):
        m = o.modifiers.new("Armature", "ARMATURE")
        m.object = arm
        m.use_deform_preserve_volume = False
    # gun/fresh already have weapon vertex groups (one group per vertex); ensure modifier binds by group name
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "rigged.blend"))
    log("saved rigged.blend")


if __name__ == "__main__":
    main()
