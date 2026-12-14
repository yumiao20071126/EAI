# Rule-based visual-IK baselines — notes (baseline agent)

Files: `baseline_rule_based_<task>_<condition>.json`, `baseline_rule_based_front_<task>_<condition>.json`
(SPEC schema + `failure_breakdown`, `avg_steps_all`, front/wrist perception errors and `episodes_detail` per
episode), compact list `baseline_summary.json`. Code + details: `proj/baseline/README.md`.

* Test seeds 100000-100099 (100 episodes) per task x condition; same seeds/perturbations as every other method.
* Images 480x640 (front distorted + wrist), reported joint state only. No privileged state at run time
  (`info["priv"]` is read by the evaluator only to classify failures and measure perception errors afterwards).
* Parameters tuned only on seeds < 50100 (nominal + real_perturb), frozen (`proj/baseline/FROZEN_PARAMS.txt`, source
  hashes) BEFORE the first `hard_perturb` run; `hard_perturb` was never used for tuning.
* `rule_based` = front-camera localisation (nominal extrinsics) + wrist-camera (eye-in-hand) re-localisation before
  each grasp and of the stack support cube + IK + staged grasp/place + proprioceptive grasp check + front-camera
  verification + retries (max 3, retry uses the jaw axis rotated by 90 deg).
* `rule_based_front` = previous-team design: identical but `use_wrist=False, wrist_place_refine=False` (grasp/place
  targets from the front camera only, open loop); proprioceptive grasp check, front-camera re-detection, stack
  verification and retries are still ON.
* Failure categories: `missed_grasp` (cube never between both jaw pads), `dropped` (grasped, not lifted / fell),
  `misplaced_on_table` / `misplaced_on_green` (stack: released off target), `misplaced_<c>` / `missed_grasp_<c>`
  (sort, per cube), `*_timeout` (still working when max_steps hit), `perception_miss` (cube not detected).

Caveats: the simulated cubes are plain-coloured on a white table with no distractors, so colour segmentation is
near-perfect and the controller is close to its ceiling in sim; the previous team's numbers (Lift 84 / Stack 68 /
Sort 58 %) are real-robot numbers and not directly comparable. The dominant error source under `real_perturb` is the
front-camera extrinsic error (median 1.4 cm, max 4.6 cm cube-localisation error); `rule_based_front` success drops
from ~96-100 % for episodes with < 1 cm front error to 31-73 % at 2-3 cm, while `rule_based` is insensitive to it.
Remaining `rule_based` failures under `real_perturb`: far reaches of the right arm into the middle box (sort), where
the +-2 deg joint-calibration offsets leave a 1-2 cm residual after eye-in-hand correction.

RESULTS_PLACEHOLDER
