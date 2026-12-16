"""Geometry QA for the animation pack.

For every clip (sampled at 8 evenly spaced times) it measures:
  * body   — min clearance between the whole rifle and the *body* (torso + upper arms +
             forearms; the gripping hands are excluded) + polygon intersection count
  * key    — min clearance of 8 rifle key points (butt, stock, receiver, mag, muzzle ...)
             to the torso shell
  * head   — min clearance between the rifle and the head mesh
  * fingers— number / depth of finger vertices that are inside the rifle solid
  * move   — peak-to-peak translation and rotation of the rifle origin, sampled over the clip

Targets: body >= 1.0 cm, no body or finger intersections. Non-idle clips must have either
at least 1.5 cm of rifle translation or at least 2 degrees of rifle rotation. Idle clips
are deliberately exempt from this movement heuristic; subtle breathing is intentional.

Run:  LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/qa_check.py [clip ...]
"""
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rig_def  # noqa: E402
from pose_kit import Poser  # noqa: E402
import clips_locomotion as CL  # noqa: E402
import clips_combat as CC  # noqa: E402,F401
import clips_reload as CR  # noqa: E402,F401
import clips_utility as CU  # noqa: E402,F401
from qa_lib import BodyGeo  # noqa: E402

ROOT = os.path.dirname(HERE)

GUN_KEYS = {
    "butt": rig_def.GUN_BUTT,
    "stock_mid": (0.0, -0.20, -0.02),
    "rec_rear": (0.0, -0.07, 0.02),
    "rec_bottom": (0.0, 0.05, -0.02),
    "mag_bot": rig_def.GUN_MAG_BOTTOM,
    "hg_under": (0.0, 0.262, 0.003),
    "grip_bot": (0.0, -0.04, -0.10),
    "muzzle": rig_def.GUN_MUZZLE,
}


def rotation_range(rows):
    """Largest relative rifle rotation in degrees (quaternion signs are equivalent)."""
    return max(math.degrees(2 * math.acos(min(1.0, abs(a["gun_rotation"].dot(b["gun_rotation"])))))
               for a in rows for b in rows)


def movement_too_small(name, move, rotation):
    """A stable idle is valid; dynamic clips may move by rotation instead of translation."""
    return not name.startswith("idle_") and move < 0.015 and rotation < 2.0


class QA:
    def __init__(self, blend=None):
        bpy.ops.wm.open_mainfile(filepath=blend or os.path.join(ROOT, "work", "rigged.blend"))
        self.geo = BodyGeo()
        self.arm = self.geo.arm
        self.P = Poser(self.arm)
        self.clips = {}
        self.clips.update(CL.LOOP_CLIPS)
        self.clips.update(CL.ONESHOT_CLIPS)

    def set_pose(self, clip, t):
        P = self.P
        P.rig.reset()
        self.clips[clip](P, t)
        P.apply()
        bpy.context.view_layer.update()

    def measure(self, clip, t):
        self.set_pose(clip, t)
        st = self.geo.snapshot()
        Wm = self.P.gun_matrix()
        pts = {k: Wm @ Vector(lc) for k, lc in GUN_KEYS.items()}
        bsd, bnm = st.gun_vs_body(samples=None, step_pts=pts)   # exact: every rifle vertex
        ksd, knm = st.gun_vs_torso(samples=4, step_pts=pts)     # 8 key points + a few verts
        hsd, _ = st.gun_vs_head(samples=None)
        fov = st.fingers_overlap_gun()          # exact triangle-triangle intersection count
        fcl = st.finger_clearance()             # signed clearance of the closest finger vertex
        ovl = len(st.gun_overlap_body())
        hovl = len(st.gun_bvh().overlap(st.head_bvh()))
        return dict(body=bsd, body_name=bnm, key=ksd, key_name=knm, head=hsd,
                    fov=fov, fcl=fcl, ovl=ovl, hovl=hovl)

    def scan(self, clip, fracs=None, verbose=True):
        fn = self.clips[clip]
        dur = fn.clip_duration
        if fracs is None:
            fracs = [(i + 0.5) / 8.0 for i in range(8)]
        rows = []
        track = []
        rotations = []
        for fr in fracs:
            t = dur * fr
            m = self.measure(clip, t)
            m["t"] = t
            matrix = self.P.gun_matrix()
            m["gun_rotation"] = matrix.to_quaternion()
            rows.append(m)
            track.append(matrix.translation.copy())
        move = max((a - b).length for a in track for b in track)
        rotation = rotation_range(rows)
        if verbose:
            bb = min(rows, key=lambda r: r["body"])
            kk = min(rows, key=lambda r: r["key"])
            hh = min(rows, key=lambda r: r["head"])
            fp = max(rows, key=lambda r: r["fov"])
            ov = max(r["ovl"] for r in rows)
            ho = max(r["hovl"] for r in rows)
            print(f"{clip:24s} body {bb['body']*100:5.1f}cm/{bb['body_name']:<8s}@{bb['t']:.2f} "
                  f"ovl {ov:5d} head_ovl {ho:4d}  key {kk['key']*100:5.1f}cm/{kk['key_name']:<9s}  "
                  f"head {hh['head']*100:5.1f}  fing_ovl {fp['fov']:4d}  "
                  f"move {move*100:5.1f}cm/{rotation:4.1f}deg")
        return rows, move


def main():
    qa = QA()
    names = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None
    if not names:
        names = list(qa.clips.keys())
    g = qa.geo
    print(f"torso {len(g.torso_idx)}  upper-arm {len(g.upperarm_idx)}  forearm {len(g.forearm_idx)}  "
          f"hand {len(g.hand_idx)}  fingers {len(g.finger_idx)}")
    worst = []
    for nm in names:
        rows, move = qa.scan(nm)
        body = min(r["body"] for r in rows)
        key = min(r["key"] for r in rows)
        head = min(r["head"] for r in rows)
        fov = max(r["fov"] for r in rows)
        ovl = max(r["ovl"] for r in rows)
        hovl = max(r["hovl"] for r in rows)
        rotation = rotation_range(rows)
        worst.append((body, key, head, fov, ovl, hovl, move, rotation, nm))
    print("\n--- summary (cm; body>=1.0, ovl=0, fing_ovl=0; non-idle: move>=1.5cm or rotation>=2deg) ---")
    for body, key, head, fov, ovl, hovl, move, rotation, nm in sorted(worst):
        flag = "  <-- FIX" if (body < 0.010 or ovl > 0 or fov > 0 or movement_too_small(nm, move, rotation)) else ""
        print(f"{nm:24s} body {body*100:5.1f}  key {key*100:5.1f}  head {head*100:5.1f}  "
              f"fing_ovl {fov:4d}  ovl {ovl:5d}  head_ovl {hovl:5d}  "
              f"move {move*100:5.1f}cm/{rotation:4.1f}deg{flag}")


if __name__ == "__main__":
    main()
