"""Regression checks against the evaluated meshes and procedural ADS poses.

Run with Blender's Python after building work/rigged.blend:
    python tests/test_animation_regressions.py
"""
import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import bpy  # noqa: F401  # Initializes Blender's mathutils module.
import poses
from qa_check import QA


class AnimationRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = QA()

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
                    self.assertLessEqual(abs(kwargs["yaw"] - poses.ADS_YAW), 0.250001)
                    self.assertLessEqual(abs(kwargs["pitch"] - poses.ADS_PITCH), 0.200001)

    def test_lowready_walk_clearance_across_cycle(self):
        # Denser than the default eight-point report, including the loop boundary.
        rows, _ = self.qa.scan("walk_lowready", fracs=[i / 32 for i in range(33)], verbose=False)
        self.assertGreaterEqual(min(row["body"] for row in rows), 0.01)
        self.assertEqual(max(row["ovl"] for row in rows), 0)
        self.assertEqual(max(row["fov"] for row in rows), 0)


if __name__ == "__main__":
    unittest.main()
