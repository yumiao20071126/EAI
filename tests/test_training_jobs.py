"""Small regression checks for the new jobs. No real GPU, device or weights needed."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cluster.dynamics import make_env
from cluster.prepare_real import SIZE, to_sim
from cluster.train_suite import parameters
from learn.train import train
from sim2real.calibration import load_profile


class TrainingJobTests(unittest.TestCase):
    def test_macos_mesh_metadata_is_ignored(self):
        from so101sim.scene import build_mjcf
        with patch("so101sim.scene.os.listdir", return_value=["link.stl", "._link.stl"]):
            xml = build_mjcf()
        self.assertIn('file="link.stl"', xml)
        self.assertNotIn("._link.stl", xml)

    def test_camera_and_label_config(self):
        for task in ("lift", "stack", "sort"):
            cfg = parameters(task, ["inputs"], "output")
            self.assertTrue(cfg.require_cuda)
            self.assertEqual(cfg.device, "cuda:0")
            self.assertEqual(cfg.right_only, task != "sort")
            self.assertEqual(cfg.model.image_size, SIZE)
            self.assertEqual(cfg.aux_weight, 0)
            self.assertEqual(cfg.data.aux_keys, ())

    def test_measured_follower_units_and_arm_order(self):
        profile = load_profile()
        raw = np.array([[10, 0, 0, 0, 0, 27.8, -10, 0, 0, 0, 0, 31.]])
        both = to_sim(raw, profile)
        one = to_sim(raw[:, 6:], profile)
        np.testing.assert_allclose(both[:, 6:], one[:, 6:])
        self.assertAlmostEqual(np.rad2deg(both[0, 6]) - profile.arms["right"].offset[0],
                               -10 * 2588 * 1.8 / 4095, places=4)
        self.assertAlmostEqual(np.rad2deg(both[0, 0]) - profile.arms["left"].offset[0],
                               10 * 2573 * 1.8 / 4095, places=4)
        np.testing.assert_allclose(both[0, [5, 11]], [.19, .19])
        with self.assertRaises(ValueError):
            to_sim(np.full((3, 12), np.nan), profile)

    def test_dynamics_repeatable_and_independent(self):
        env = make_env(task="lift", render=False)
        try:
            def conditions(i):
                env.reset(seed=i)
                return env.perturb.servo_deadband_deg, env.perturb.obs_latency_steps
            cases = [conditions(i) for i in range(32000, 32016)]
            self.assertEqual(cases, [conditions(i) for i in range(32000, 32016)])
            self.assertEqual({(d > 0, lag) for d, lag in cases}, {(False, 0), (False, 1), (True, 0), (True, 1)})
        finally:
            env.close()

    def test_requires_cuda_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            cams = ["front", "right_wrist"]
            x = np.zeros((3, 12), np.float32)
            image = np.zeros((3, 24, 32, 3), np.uint8)
            np.savez(folder / "ep_000001.npz", success=True, steps=3, actor="real", task="lift",
                     cameras=cams, img_front=image, img_right_wrist=image, state=x, expert_action=x, seed=1)
            cfg = replace(parameters("lift", [folder], folder / "model"), num_threads=1)
            with patch("learn.train.pick_device", return_value=torch.device("cpu")):
                with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                    train(cfg)


if __name__ == "__main__":
    unittest.main()
