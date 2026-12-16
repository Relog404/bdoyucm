"""Regression checks against the evaluated meshes and procedural ADS poses.

Run with Blender's Python after building work/rigged.blend:
    python tests/test_animation_regressions.py
"""
import json
import os
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import bpy  # noqa: F401  # Initializes Blender's mathutils module.
import poses
from anim_core import bake_action
from qa_check import QA, movement_too_small, rotation_range
from mathutils import Quaternion


class AnimationRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = QA()

    def test_exported_animations_match_manifest_and_events(self):
        path = os.path.join(ROOT, "release", "swat_ak74m_animation_pack.glb")
        with open(path, "rb") as glb:
            magic, version, length = struct.unpack("<4sII", glb.read(12))
            json_len, chunk_type = struct.unpack("<I4s", glb.read(8))
            scene = json.loads(glb.read(json_len))
        self.assertEqual((magic, version, chunk_type), (b"glTF", 2, b"JSON"))
        self.assertEqual(length, os.path.getsize(path))
        with open(os.path.join(ROOT, "release", "clips.json"), encoding="utf8") as manifest:
            clips = json.load(manifest)["clips"]
        animations = {item["name"]: item for item in scene["animations"]}
        self.assertEqual(len(animations), 29)
        self.assertEqual(set(animations), {clip["name"] for clip in clips})
        for clip in clips:
            with self.subTest(clip=clip["name"]):
                anim = animations[clip["name"]]
                duration = max(scene["accessors"][s["input"]]["max"][0] for s in anim["samplers"])
                self.assertAlmostEqual(clip["duration"], duration, delta=0.001)
                for time, _event in clip["events"]:
                    self.assertGreaterEqual(time, 0)
                    self.assertLessEqual(time, duration + 1e-5)

    def test_movement_heuristic_distinguishes_idle_and_rotation(self):
        self.assertFalse(movement_too_small("idle_lowready", 0.0, 0.0))
        self.assertTrue(movement_too_small("fire_ads_single", 0.0, 0.0))
        self.assertFalse(movement_too_small("fire_ads_single", 0.0, 2.1))
        self.assertFalse(movement_too_small("fire_ads_single", 0.016, 0.0))
        q = Quaternion((1, 0, 0, 0))
        self.assertAlmostEqual(rotation_range([{"gun_rotation": q}, {"gun_rotation": -q}]), 0.0)

    def test_ads_walk_sway_is_relative_to_aimed_hold(self):
        # ads_weapon accepts absolute angles; walking sway must be applied to the
        # calibrated hold, not to zero, so the walk and idle aim agree.
        for clip in ("walk_ads", "walk_ads_crouch"):
            duration = self.qa.clips[clip].clip_duration
            for i in range(8):
                with self.subTest(clip=clip, sample=i):
                    with patch.object(poses, "ads_weapon", wraps=poses.ads_weapon) as aim:
                        self.qa.set_pose(clip, duration * i / 8)
                    self.assertEqual(aim.call_count, 1)
                    kwargs = aim.call_args.kwargs
                    crouch = clip.endswith("_crouch")
                    base_yaw = poses.ADS_CROUCH_YAW if crouch else poses.ADS_YAW
                    base_pitch = poses.ADS_CROUCH_PITCH if crouch else poses.ADS_PITCH
                    self.assertLessEqual(abs(kwargs["yaw"] - base_yaw), 0.250001)
                    self.assertLessEqual(abs(kwargs["pitch"] - base_pitch), 0.200001)

    def test_bake_samples_true_endpoint_and_includes_last_frame(self):
        for duration, step in ((0.68, 1), (0.58, 3), (0.55, 1)):
            with self.subTest(duration=duration, step=step):
                times = []
                def pose(t):
                    times.append(t)
                    self.qa.clips["idle_lowready"](self.qa.P, t)
                    return self.qa.P.channels(), self.qa.P.scale_dict()
                action = bake_action(self.qa.arm, "test_endpoint", pose, duration, step=step)
                try:
                    self.assertEqual(times[0], 0.0)
                    self.assertAlmostEqual(times[-1], duration)
                    self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
                    self.assertAlmostEqual(action.frame_range[1], 1 + round(duration * 30))
                finally:
                    bpy.data.actions.remove(action)

    def test_baked_nonintegral_gait_loops_close(self):
        for name in ("run_lowready", "sprint"):
            with self.subTest(clip=name):
                fn = self.qa.clips[name]
                def pose(t):
                    fn(self.qa.P, t)
                    return self.qa.P.channels(), self.qa.P.scale_dict()
                action = bake_action(self.qa.arm, "test_loop", pose, fn.clip_duration)
                try:
                    bag = action.layers[0].strips[0].channelbag(action.slots[0])
                    start, end = action.frame_range
                    for curve in bag.fcurves:
                        self.assertAlmostEqual(curve.evaluate(start), curve.evaluate(end), places=5,
                                               msg=f"{name}: {curve.data_path}[{curve.array_index}]")
                finally:
                    bpy.data.actions.remove(action)

    def test_ads_holds_and_recoil_clear_body(self):
        clips = ("idle_ads", "idle_ads_crouch", "walk_ads", "walk_ads_crouch",
                 "fire_ads_single", "fire_ads_burst", "fire_ads_auto",
                 "fire_crouch_ads_single", "fire_crouch_ads_burst")
        for name in clips:
            with self.subTest(clip=name):
                rows, _ = self.qa.scan(name, fracs=[i / 32 for i in range(33)], verbose=False)
                self.assertGreaterEqual(min(row["body"] for row in rows), 0.01)
                self.assertEqual(max(row["ovl"] for row in rows), 0)
                self.assertEqual(max(row["fov"] for row in rows), 0)

    def test_baked_ads_holds_clear_body_and_fingers(self):
        clips = ("idle_ads", "idle_ads_crouch", "walk_ads", "walk_ads_crouch",
                 "fire_ads_single", "fire_ads_burst", "fire_ads_auto",
                 "fire_crouch_ads_single", "fire_crouch_ads_burst")
        for name in clips:
            with self.subTest(clip=name):
                fn = self.qa.clips[name]
                def pose(t):
                    fn(self.qa.P, t)
                    return self.qa.P.channels(), self.qa.P.scale_dict()
                action = bake_action(self.qa.arm, "test_ads", pose, fn.clip_duration, loop=fn.clip_loop)
                try:
                    self.qa.arm.animation_data.action = action
                    self.qa.arm.animation_data.action_slot = action.slots[0]
                    start, end = action.frame_range
                    for i in range(33):
                        frame = start + (end - start) * i / 32
                        bpy.context.scene.frame_set(int(frame), subframe=frame - int(frame))
                        bpy.context.view_layer.update()
                        state = self.qa.geo.snapshot()
                        body, _ = state.gun_vs_body(samples=None)
                        self.assertGreaterEqual(body, 0.01, f"{name}: frame {frame}")
                        self.assertEqual(len(state.gun_overlap_body()), 0, f"{name}: frame {frame}")
                        self.assertEqual(state.fingers_overlap_gun(), 0, f"{name}: frame {frame}")
                finally:
                    self.qa.arm.animation_data.action = None
                    bpy.data.actions.remove(action)

    def test_baked_ads_transitions_clear_body_and_fingers(self):
        # Check interpolation of the actual 30 fps baked channels, not just poses
        # sampled by the procedural QA. Head intersections are reported separately.
        for name in ("ads_in", "ads_out"):
            with self.subTest(clip=name):
                fn = self.qa.clips[name]
                def pose(t):
                    fn(self.qa.P, t)
                    return self.qa.P.channels(), self.qa.P.scale_dict()
                action = bake_action(self.qa.arm, "test_transition", pose, fn.clip_duration, loop=False)
                try:
                    self.qa.arm.animation_data.action = action
                    self.qa.arm.animation_data.action_slot = action.slots[0]
                    start, end = action.frame_range
                    for i in range(65):
                        frame = start + (end - start) * i / 64
                        bpy.context.scene.frame_set(int(frame), subframe=frame - int(frame))
                        bpy.context.view_layer.update()
                        state = self.qa.geo.snapshot()
                        body, _ = state.gun_vs_body(samples=None)
                        self.assertGreaterEqual(body, 0.01, f"{name}: frame {frame}")
                        self.assertEqual(len(state.gun_overlap_body()), 0, f"{name}: frame {frame}")
                        self.assertEqual(state.fingers_overlap_gun(), 0, f"{name}: frame {frame}")
                finally:
                    self.qa.arm.animation_data.action = None
                    bpy.data.actions.remove(action)

    def test_lowready_walk_clearance_across_cycle(self):
        # Denser than the default eight-point report, including the loop boundary.
        rows, _ = self.qa.scan("walk_lowready", fracs=[i / 32 for i in range(33)], verbose=False)
        self.assertGreaterEqual(min(row["body"] for row in rows), 0.01)
        self.assertEqual(max(row["ovl"] for row in rows), 0)
        self.assertEqual(max(row["fov"] for row in rows), 0)


if __name__ == "__main__":
    unittest.main()
