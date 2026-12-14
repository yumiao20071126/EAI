"""CPU-only tests, without contacting a robot, importing MuJoCo or training a policy."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from numpy.testing import assert_allclose

from dummy_eval import DummyPolicy, DummyPolicyConfig
from sim2real.adapter import infer_task, MAX_STEP
from sim2real.board import register_board
from sim2real.calibration import load_profile, LOW, HIGH
from sim2real.controller import ConsoleIK

ROOT = Path(__file__).resolve().parents[1]
FRAME = cv2.imread(str(ROOT / "so101sim/media/sample_front_full.png"))[:, :, ::-1].copy()
RIGHT = np.array([8.16, -89.46, 88.48, 71.62, 7.98, 22.41], np.float32)
LEFT = np.array([-4.34, -93.55, 91.68, 70.69, -2.18, 14.37], np.float32)


def observation(task):
    images = {"front": FRAME, "wrist": FRAME}
    state = {"right_arm": RIGHT.copy()}
    if task == "sort":
        state["left_arm"] = LEFT.copy()
        images = {"front": FRAME, "left_wrist": FRAME, "right_wrist": FRAME}
    return {"images": images, "state": state,
            "prompt": {"lift": "lift the cube", "stack": "stack the red cube on the green cube",
                       "sort": "sort the cubes by color"}[task]}


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = DummyPolicy(DummyPolicyConfig())

    def test_no_training_dependencies(self):
        import subprocess
        subprocess.run([sys.executable, "-c", "import dummy_eval, sys; "
                        "assert not {'mujoco','torch','lerobot','scipy','gymnasium'} & set(sys.modules)"],
                       cwd=ROOT, check=True)

    def test_round_trip(self):
        for arm in load_profile().arms.values():
            for pct in np.linspace(arm.gripper[0], arm.gripper[-1], 20):
                q = np.array([25., -85., 61., 80., 12., pct])
                assert_allclose(arm.to_console(arm.to_ik(q)), q, atol=1e-6)
            self.assertLess(arm.to_ik(np.r_[RIGHT[:5], arm.gripper[0]])[5], 0.08)
            self.assertGreater(arm.to_ik(np.r_[RIGHT[:5], arm.gripper[1]])[5], 0.08)

    def test_official_order_shape_dtype_and_holds(self):
        for task in ("lift", "stack", "sort"):
            mode = "dual_arm" if task == "sort" else "single_arm"
            pol = DummyPolicy(DummyPolicyConfig(mode))
            obs = observation(task)
            ref = np.r_[LEFT, RIGHT] if task == "sort" else RIGHT
            out = pol.get_action(obs)
            self.assertEqual(out.shape, (1, ref.size))
            self.assertEqual(out.dtype, np.float32)
            assert_allclose(out[0], ref)
            self.assertEqual(pol.controller.task, task)
            assert_allclose(pol.controller.obs["images"]["right_wrist"], FRAME[::-1, ::-1])
            self.assertNotIn("priv", pol.controller.obs)
            out[:] = 999
            assert_allclose(pol.last.ravel(), ref)

    def test_reset_and_alias(self):
        obs = observation("lift")
        obs["state"] = {"arm": RIGHT}
        self.policy.get_actions(obs)
        with self.assertRaises(ValueError):
            self.policy.get_action(observation("stack"))
        with self.assertRaises(RuntimeError):
            self.policy.get_action(obs)
        self.policy.reset()
        assert_allclose(self.policy.get_actions(observation("stack"))[0], RIGHT)
        self.assertEqual(self.policy.controller.task, "stack")

    def test_v2_normalized_keeps_physical_units_and_jaw(self):
        for task in ("lift", "stack", "sort"):
            mode = "dual_arm" if task == "sort" else "single_arm"
            deg, native = (DummyPolicy(DummyPolicyConfig(mode)) for _ in range(2))
            left = np.array([2559, 2369, 2214, 2273, 4095])
            right = np.array([2558, 2318, 2227, 2380, 4095])
            scales = {s + "_arm": np.r_[span * 360 / 4095 / 200, 1.]
                      for s, span in (("left", left), ("right", right))}
            native.enable_normalized()
            native.set_normalized_scales(scales)
            obs = observation(task)
            # Use a consistent RGB scene for startup and check a moving trajectory.
            for _ in range(15):
                inputs = {**obs, "state": {s: q / scales[s] for s, q in obs["state"].items()}}
                a = deg.get_action(obs).reshape(-1, 6)
                b = native.get_action(inputs).reshape(-1, 6)
                for i, side in enumerate(native.sides):
                    assert_allclose(a[i], b[i] * scales[side + "_arm"], atol=1e-4)
                    obs["state"][side + "_arm"] = a[i].copy()

    def test_v2_missing_lift_scale_fails_closed(self):
        self.policy.enable_normalized()
        with patch.object(sys, "argv", ["robot_console.py"]), patch.dict(os.environ, TRACK1_LIFT_CALIBRATION=""):
            with self.assertRaisesRegex(ValueError, "TRACK1_LIFT_CALIBRATION"):
                self.policy.get_actions(observation("lift"))

    def test_v2_lift_calibration_and_bad_scales(self):
        self.policy.enable_normalized()
        filename = ROOT / "track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_right.json"
        with patch.object(sys, "argv", ["robot_console.py"]), patch.dict(os.environ, TRACK1_LIFT_CALIBRATION=str(filename)):
            self.policy.get_actions(observation("lift"))
        self.assertAlmostEqual(self.policy.scales[0, 0], 2588 * 360 / 4095 / 200)
        self.policy.reset()
        self.assertFalse(self.policy.normalized)
        self.policy.enable_normalized()
        with self.assertRaises(ValueError):
            self.policy.set_normalized_scales({"right_arm": np.zeros(6)})

    def test_invalid_inputs(self):
        for change in ({"prompt": "do something"}, {"prompt": "lift and stack"},
                       {"state": {"right_arm": np.full(6, np.nan)}},
                       {"state": {"arm": [1, 2]}}, {"prompt": "sort the cubes by color"},
                       {"images": {"front": FRAME[:12], "wrist": FRAME}},
                       {"images": {"front": FRAME, "wrist": FRAME.astype(float)}}):
            self.policy.reset()
            with self.assertRaises(ValueError):
                self.policy.get_action({**observation("lift"), **change})
        self.assertEqual(infer_task("Lift up the red cube"), "lift")
        self.assertEqual(infer_task("Put the red cube into the right box and the green cube into the left box."), "sort")

    def test_board_and_missing_camera(self):
        ik = ConsoleIK("sort", load_profile())
        registered = register_board(FRAME, ik.front)
        self.assertLess(registered.rms_mm, 2)
        assert_allclose(registered.camera.C, ik.front.C, atol=0.003)
        blank = np.zeros_like(FRAME)
        with self.assertRaises(ValueError):
            register_board(blank, ik.front)
        obs = observation("lift")
        obs["images"]["front"] = blank
        for _ in range(50):
            assert_allclose(self.policy.get_actions(obs)[0], RIGHT, atol=1e-5)
        self.assertIn("board_error", self.policy.controller.diag)

    def test_no_jaw_movement_outside_interpolation_anchors(self):
        obs = observation("sort")
        obs["images"]["front"] = np.zeros_like(FRAME)
        obs["state"]["left_arm"][5] = 0
        obs["state"]["right_arm"][5] = 85
        ref = np.r_[obs["state"]["left_arm"], obs["state"]["right_arm"]]
        pol = DummyPolicy(DummyPolicyConfig("dual_arm"))
        for _ in range(12):
            np.testing.assert_array_equal(pol.get_action(obs)[0], ref)

    def test_rate_and_bound(self):
        obs = observation("lift")
        last = RIGHT.copy()
        for i in range(30):
            cmd = self.policy.get_actions(obs)[0]
            self.assertTrue(np.all((cmd >= LOW) & (cmd <= HIGH)))
            self.assertTrue(np.all(np.abs(cmd - last) <= MAX_STEP + 1e-4))
            last = obs["state"]["right_arm"] = cmd
        self.assertEqual(self.policy.controller.t, 20)
        self.assertGreater(np.max(abs(last - RIGHT)), 5)

    def test_stalled_arm_latches(self):
        obs = observation("lift")
        with self.assertRaisesRegex(RuntimeError, "tracking stalled"):
            for _ in range(80):
                self.policy.get_action(obs)
        with self.assertRaisesRegex(RuntimeError, "reset required"):
            self.policy.get_action(obs)

    def test_separation_guard(self):
        profile = load_profile()
        profile.scene.base_T["left"] = profile.scene.base_T["right"].copy()
        ik = ConsoleIK("sort", profile)
        with self.assertRaisesRegex(RuntimeError, "too close"):
            ik.check_separation({"left": np.zeros(6), "right": np.zeros(6)})

    def test_preview_does_not_advance(self):
        with patch.dict(os.environ, TRACK1_IK_PREVIEW="1"):
            self.policy.reset()
            for _ in range(5):
                assert_allclose(self.policy.get_actions(observation("lift"))[0], RIGHT)
            self.assertEqual(self.policy.controller.t, 0)


if __name__ == "__main__":
    unittest.main()
