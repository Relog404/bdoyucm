"""Bake every registered clip into a Blender Action and save `work/animated.blend`.

Usage:
    blender -b work/rigged.blend --python tools/bake_all.py
or with the bpy venv:
    LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/bake_all.py
"""
import json
import os
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from anim_core import FPS, bake_action  # noqa: E402
from pose_kit import Poser  # noqa: E402

WORK = os.path.join(ROOT, "work")


def load_clips():
    import clips_locomotion  # noqa: F401
    import clips_combat      # noqa: F401
    import clips_reload      # noqa: F401
    import clips_utility     # noqa: F401
    from clips_locomotion import CLIP_META, CLIP_ORDER, LOOP_CLIPS, ONESHOT_CLIPS
    return CLIP_META, CLIP_ORDER, LOOP_CLIPS, ONESHOT_CLIPS


def main():
    src = os.path.join(WORK, "rigged.blend")
    if not os.path.exists(src):
        print("missing", src)
        sys.exit(1)
    bpy.ops.wm.open_mainfile(filepath=src)
    scene = bpy.context.scene
    scene.render.fps = FPS
    arm = bpy.data.objects["OperatorRig"]
    P = Poser(arm)

    meta, order, loops, oneshots = load_clips()
    all_clips = {}
    all_clips.update(loops)
    all_clips.update(oneshots)

    # wipe any previous baked actions
    for act in list(bpy.data.actions):
        bpy.data.actions.remove(act)

    manifest = []
    t_all = time.time()
    for name in order:
        fn = all_clips[name]
        dur = fn.clip_duration
        loop = fn.clip_loop

        def pose_fn(t, _fn=fn):
            _fn(P, t)
            return P.channels(), P.scale_dict()

        t0 = time.time()
        act = bake_action(arm, name, pose_fn, dur, loop=loop)
        act["clip_desc"] = fn.clip_desc
        act.use_frame_range = True
        act.frame_start = 1.0
        act.frame_end = 1.0 + round(dur * FPS)
        manifest.append(dict(name=name, duration=float(dur), loop=bool(loop), desc=fn.clip_desc,
                             events=[list(e) for e in fn.clip_events], tags=fn.clip_tags))
        print(f"  baked {name:28s} {dur:5.2f}s  loop={loop}  ({time.time()-t0:.1f}s)")

    # pack metadata as text datablock inside the blend
    text = bpy.data.texts.new("CLIPS.json")
    text.write(json.dumps(dict(fps=FPS, clips=manifest), indent=1, ensure_ascii=False))

    # make the first clip active for a friendly open state
    arm.animation_data_create()
    first = bpy.data.actions.get(order[0])
    if first:
        arm.animation_data.action = first
        try:
            slot = first.slots[0] if len(first.slots) else first.slots.new(id_type="OBJECT", name=arm.name)
            arm.animation_data.action_slot = slot
        except Exception as e:  # pragma: no cover
            print("slot assign skipped:", e)
    scene.frame_start = 1
    scene.frame_end = 1 + round(all_clips[order[0]].clip_duration * FPS)

    out = os.path.join(WORK, "animated.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"saved {out}  actions={len(bpy.data.actions)}  total {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
