"""Render a quick demo reel of the animation pack to PNG frames + MP4.

Usage (bpy python):
    LD_LIBRARY_PATH=/tmp/xstubs/lib /tmp/bpyenv/bin/python tools/render_demo.py [out.mp4]

Cycles CPU, low samples: this is a preview reel, not a beauty render.
"""
import os
import subprocess
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import clips_locomotion as CL      # noqa: E402
import clips_combat as CC          # noqa: E402,F401
import clips_reload as CR          # noqa: E402,F401
import clips_utility as CU         # noqa: E402,F401
from pose_kit import Poser         # noqa: E402

import math
from mathutils import Vector

FPS = 15
W, H = 360, 420
SAMPLES = 6
OUT_MP4 = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(ROOT, "release", "demo_reel.mp4")
FRAMES_DIR = "/tmp/work/demo_frames"

# (clip, t0, t1, camera preset)
CAM_PRESETS = {
    "wide": ((1.15, -1.75, 1.45), (0.0, -0.10, 1.15), 46),
    "ads": ((1.05, -1.60, 1.42), (-0.05, -0.20, 1.25), 50),
    "close": ((0.85, -1.30, 1.40), (0.02, -0.15, 1.18), 58),
    "crouch": ((1.05, -1.65, 1.15), (0.0, -0.10, 0.90), 46),
    "side": ((2.6, -0.3, 1.15), (0.0, -0.05, 1.0), 46),
}

SEQUENCE = [
    ("idle_lowready", 0.0, 2.2, "wide"),
    ("ads_in", 0.0, 0.34, "ads"),
    ("idle_ads", 0.0, 1.5, "ads"),
    ("fire_ads_auto", 0.0, 1.45, "ads"),
    ("ads_out", 0.0, 0.30, "ads"),
    ("walk_lowready", 0.0, 2.2, "wide"),
    ("sprint", 0.0, 1.16, "wide"),
    ("walk_crouch", 0.0, 2.6, "crouch"),
    ("fire_crouch_ads_burst", 0.0, 1.0, "crouch"),
    ("idle_lowready", 0.0, 0.9, "crouch"),
    ("reload_calm_tactical", 0.0, 3.0, "close"),
    ("reload_stressed_empty", 0.0, 4.46, "close"),
    ("reload_calm_speed", 0.0, 2.72, "close"),
    ("inspect", 0.0, 3.0, "close"),
    ("mag_check", 0.0, 2.0, "close"),
]


def setup_render(scene):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = False
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("W")
        scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.48, 0.52, 0.58, 1)
    bg.inputs[1].default_value = 1.1
    if "Sun" not in bpy.data.objects:
        ld = bpy.data.lights.new("Sun", "SUN"); ld.energy = 5.5
        lo = bpy.data.objects.new("Sun", ld); scene.collection.objects.link(lo)
        lo.rotation_euler = (math.radians(45), 0, math.radians(25))
        ld2 = bpy.data.lights.new("Fill", "SUN"); ld2.energy = 1.5
        lo2 = bpy.data.objects.new("Fill", ld2); scene.collection.objects.link(lo2)
        lo2.rotation_euler = (math.radians(60), 0, math.radians(-140))


def make_cams(scene):
    out = {}
    for name, (loc, target, lens) in CAM_PRESETS.items():
        cd = bpy.data.cameras.new(name); cd.lens = lens; cd.sensor_width = 36
        co = bpy.data.objects.new(name, cd); scene.collection.objects.link(co)
        co.location = loc
        d = Vector(target) - Vector(loc)
        co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        out[name] = co
    return out


def main():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "work", "rigged.blend"))
    scene = bpy.context.scene
    arm = bpy.data.objects["OperatorRig"]
    P = Poser(arm)
    setup_render(scene)
    cams = make_cams(scene)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    for f in os.listdir(FRAMES_DIR):
        os.remove(os.path.join(FRAMES_DIR, f))

    clips = {}
    clips.update(CL.LOOP_CLIPS)
    clips.update(CL.ONESHOT_CLIPS)

    # remove the head's hide_render for third-person shots
    for o in bpy.data.objects:
        if o.name.startswith("Operator_Head"):
            o.hide_render = False

    idx = 0
    t_all = time.time()
    for name, t0, t1, campreset in SEQUENCE:
        fn = clips[name]
        scene.camera = cams[campreset]
        n = max(1, int(round((t1 - t0) * FPS)))
        for i in range(n):
            t = t0 + (i + 0.5) * (t1 - t0) / n
            P.rig.reset()
            fn(P, t)
            P.apply()
            bpy.context.view_layer.update()
            scene.render.filepath = os.path.join(FRAMES_DIR, f"f_{idx:05d}.png")
            bpy.ops.render.render(write_still=True)
            idx += 1
        print(f"[demo] {name} {t1-t0:.2f}s  ({idx} frames so far, {time.time()-t_all:.0f}s)")
    print("[demo] frames:", idx, "total", round(time.time() - t_all, 1), "s")

    # encode
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ff = "ffmpeg"
    os.makedirs(os.path.dirname(OUT_MP4), exist_ok=True)
    cmd = [ff, "-y", "-framerate", str(FPS), "-i", os.path.join(FRAMES_DIR, "f_%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", OUT_MP4]
    print("[demo] encode:", " ".join(cmd))
    subprocess.run(cmd, check=False)
    print("[demo] wrote", OUT_MP4, os.path.getsize(OUT_MP4) if os.path.exists(OUT_MP4) else "MISSING")


if __name__ == "__main__":
    main()
