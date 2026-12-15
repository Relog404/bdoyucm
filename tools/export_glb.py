"""Export `work/animated.blend` to a GLB animation pack.

Usage:
    LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/export_glb.py [out.glb]
"""
import json
import os
import struct
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, "work")


def read_glb_json(path):
    with open(path, "rb") as f:
        magic, ver, length = struct.unpack("<4sII", f.read(12))
        clen, ctype = struct.unpack("<II", f.read(8))
        return json.loads(f.read(clen))


def main():
    out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(ROOT, "release", "swat_ak74m_animation_pack.glb")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(WORK, "animated.blend"))
    scene = bpy.context.scene
    scene.render.fps = 30

    # only export the rig + skinned meshes (no cameras/lights/helpers)
    keep = {"OperatorRig", "Operator_Body", "Operator_Head", "AK74M", "AK_FreshMag"}
    for o in list(bpy.data.objects):
        if o.name not in keep:
            try:
                bpy.data.objects.remove(o, do_unlink=True)
            except Exception:
                pass

    # the head geometry must be visible in the export (hide_render is only for FPV renders)
    for o in bpy.data.objects:
        o.hide_render = False
        o.hide_viewport = False

    t0 = time.time()
    bpy.ops.export_scene.gltf(
        filepath=out, export_format="GLB",
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
        export_frame_range=False,
        export_nla_strips=True,
        export_bake_animation=False,
        export_optimize_animation_size=False,
        export_anim_single_armature=True,
        export_reset_pose_bones=True,
        export_def_bones=False,
        export_apply=False,
        export_yup=True,
        export_skins=True,
        export_morph=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
        export_extras=True,
        export_cameras=False,
        export_lights=False,
        use_selection=False,
    )
    js = read_glb_json(out)
    anims = js.get("animations", [])
    print(f"exported {out}  {os.path.getsize(out)/1e6:.1f} MB  in {time.time()-t0:.1f}s")
    print(f"animations ({len(anims)}):")
    for a in anims:
        # duration from the max input accessor
        dur = 0.0
        for s in a["samplers"]:
            acc = js["accessors"][s["input"]]
            if "max" in acc:
                dur = max(dur, acc["max"][0])
        print(f"  {a['name']:28s} {dur:5.2f}s  channels={len(a['channels'])}")
    print("meshes:", [m.get("name") for m in js.get("meshes", [])])
    print("nodes:", len(js.get("nodes", [])), " skins:", len(js.get("skins", [])))
    # merge the baked metadata (events, descriptions) with the exported durations
    meta = {}
    txt = bpy.data.texts.get("CLIPS.json")
    if txt:
        try:
            for c in json.loads(txt.as_string()).get("clips", []):
                meta[c["name"]] = c
        except Exception as e:
            print("metadata parse failed:", e)
    clips = []
    for a in anims:
        dur = 0.0
        for s in a["samplers"]:
            acc = js["accessors"][s["input"]]
            if "max" in acc:
                dur = max(dur, acc["max"][0])
        m = meta.get(a["name"], {})
        clips.append(dict(name=a["name"], duration=round(dur, 3), loop=bool(m.get("loop", False)),
                          desc=m.get("desc", ""), events=m.get("events", []), channels=len(a["channels"])))
    clips.sort(key=lambda c: c["name"])
    with open(os.path.join(os.path.dirname(out), "clips.json"), "w") as f:
        json.dump(dict(fps=30, format="glTF 2.0 binary (.glb)", model="SWAT operator + AK-74M",
                       clips=clips), f, indent=1, ensure_ascii=False)
    print("manifest written:", os.path.join(os.path.dirname(out), "clips.json"))


if __name__ == "__main__":
    main()
