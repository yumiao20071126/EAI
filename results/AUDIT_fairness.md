# AUDIT: leakage and fairness (SO-101 Track 1)

**Auditor:** independent fairness auditor (skeptic). **Date:** 2026-12-01, audit run 19:40–20:35 UTC.

**Read:** SPEC.md (incl. the coordinator updates), the three component READMEs (so101sim, learn, baseline), all five `exp/*/NOTES.md` plus exp_push `FINDINGS.md`, every record in `results/`, and `report/content.json` together with its builder.

**Edits:** none. No code or result file of another agent was changed.

**My files:**
- this report;
- scripts and raw outputs in `exp/audit_fairness/`. The raw outputs are deliberately kept outside `results/`, because the report builder silently keeps the *newest* duplicate record, so an audit re-run must never be written there.

**Baseline completeness:** `baseline/READY` already existed when the audit started (touched by the coordinator at 16:56). All 18 baseline test cells are present, so nothing was missing and no polling was needed.

中文摘要：
- **泄漏：** 未发现。学生在测试时只用图像、测量关节角和 prompt；基线只用 obs 加名义标定；所有方法的种子、扰动、步数上限和成功判定完全一致。我用独立实现的回合循环复现了 1080/1080 个测试回合，成功与否和步数都与官方记录一致。
- **核心结论站不住：** "学生胜过规则视觉 IK"在现有数据下不成立。学生在任何任务和条件下都没有胜过强规则基线 `rule_based`。它只在扰动条件下胜过仅前置相机的 `rule_based_front`，而这一优势来自腕部相机：同样只用前置相机的学生输给 `rule_based_front`。
- **物理合理性：** 双臂碰撞被关闭后，作弊的是规则基线和 teacher（Sort 中 5/100 的成功回合两臂互相穿透），学生没有这样做。
- **速度优势：** 主要继承自 teacher 的运动速度，并非学习本身的功劳。

---

## 1. Verdict list

Severity scale:
- **BLOCKING:** the headline claim is invalid as stated.
- **DISCLOSE:** must be stated in the report.
- **MINOR:** should be fixed or noted, but does not change conclusions.

### B1 — BLOCKING: "a trained RGB student beats rule-based visual-IK control" is refuted as stated

**Evidence.** All comparisons below use paired, per-seed outcomes on test seeds 100000–100099 with an exact McNemar test (`exp/audit_fairness/paired_stats.py`, output in `out/paired_stats.json`).

**Against the well-implemented controller (`rule_based`):**
- Four independent final student models per task were compared (`bc_dagger`, `bc_dagger_explore`, `bc_dagger_seed1`, `bc_dagger_seed2`) over 3 conditions, 36 cells in total.
- No student has more successes than `rule_based` in any cell.
- The student ties in Lift nominal, Lift Real and Stack nominal (both 100/100, or within 1–3 episodes with p ≥ 0.25).
- The student is significantly worse (p < 0.05) in 20 of the 36 cells.
  - Stack Real: `bc_dagger` 90 vs 100 (p = 0.002).
  - Sort nominal: 86 vs 100 (p = 0.0001).
  - Sort Real: 77 vs 98 (p < 1e-4).
  - Every Hard cell (Lift 75 vs 99, Stack 74 vs 90, Sort 25 vs 75; replicates and exp_push are also all below).

**Against the front-only controller (`rule_based_front`):**
- The student is significantly better on Lift and Stack Real/Hard (e.g. Stack Real 90 vs 73, p = 0.003; Stack Hard 74 vs 19).
- It is significantly worse on Sort nominal (86 vs 100, p = 0.0001; all four sort students p ≤ 0.008).
- It is not significantly different on Sort Real (77 vs 79, p = 0.87) or Sort Hard (25 vs 27, p = 0.87) for the report's `bc_dagger`.

**The front-only advantage is a sensor confound, not learning:**
- `rule_based_front` has no wrist camera; the student does.
- The sensor-matched student `abl_no_wrist` (front camera only, README recipe) loses to `rule_based_front`:

| task | condition | `abl_no_wrist` | `abl_no_wrist_rep2` | `rule_based_front` | p (main / rep2) |
|---|---|---|---|---|---|
| Lift | nominal | 93 | 98 | 100 | 0.016 / 0.5 |
| Lift | Real | 56 | 57 | 90 | <1e-4 / <1e-4 |
| Lift | Hard | 25 | 31 | 46 | 0.0015 / 0.028 |
| Stack | nominal | 81 | – | 100 | <1e-4 |
| Stack | Real | 33 | – | 73 | <1e-4 |
| Stack | Hard | 13 | – | 19 | 0.36 |

- With matched sensors, the rule-based controller wins every sensor-matched comparison, significantly in 7 of 9 (all but the rep2 Lift-nominal and Stack-Hard rows).
- With wrist cameras on both sides (`rule_based` vs the student), the rule-based controller also wins or ties everywhere.

**The comparator was chosen post hoc:**
- `report/content.json:216` declares "The main comparison is the student versus the front-only controller".
- That file was last written at 17:15, after all baseline test records existed (16:15–16:55) and after the baseline's near-ceiling results were known.

**Fix / wording.** Make `rule_based` the primary comparator, or always mention both in one sentence. Suggested text:

> "On identical test seeds the RGB student does not beat the well-implemented rule-based visual-IK controller in any task or condition. It ties on Lift nominal/Real and Stack nominal and is lower elsewhere: significantly on Stack Real (90 vs 100), Sort (86 vs 100, 77 vs 98) and all Hard cells. It outperforms the front-camera-only controller under Real/Hard perturbations on Lift and Stack. That advantage comes from the wrist camera: a front-camera-only student loses to the front-camera-only controller (Lift Real 56 vs 90, Stack Real 33 vs 73). The student's real advantage is speed (§D3)."

Delete or reword "main comparison … front-only".

### D1 — DISCLOSE: disabled arm-arm collisions favour the rule-based controllers and the teacher, not the student

**Method.** I ran my own rollouts with the same episode semantics. Per step I computed the clearance between the two arms in three ways:
- the convex hulls of all link meshes (`mj_geomDistance`; a lower bound on the true distance);
- the primitive pad, palm and housing boxes;
- dense samples on the actual (non-convex) link-mesh surfaces (`refine_clearance.py`, about 1 sample per 2 mm², KD-tree). "Interpenetration" means the surfaces cross (sample distance < 3 mm for ≥ 5 steps; the observed minima are 0.01–0.4 mm). "Closer than 1 cm" uses the same surface distance.

**Sort, test seeds 100000–100029 (30 episodes per cell):**

| method | Nominal: interpen. / <1 cm | Real: interpen. / <1 cm | Hard: interpen. / <1 cm |
|---|---|---|---|
| `bc_dagger` (exp_sort; the report's sort row) | 0 / 0 | 0 / 0 | 0 / 0 |
| `bc_dagger_explore` (exp_push) | 0 / 0 | 0 / 0 | 1 / 1 (seed 100025, failed) |
| `rule_based` | 1 / 2 | 1 / 1 | 1 / 2 |
| `rule_based_front` | 1 / 2 | 1 / 2 | 1 / 3 |
| teacher | 1 / 1 | 1 / 1 | 1 / 1 |

- In the exp_push case (Hard, seed 100025), the arms were entangled for 161 steps and the primitive boxes overlapped by 4.4 cm, which is a certain collision.
- The rule-based interpenetration is seed 100012 in every condition, always a success. Their other entries are near misses of 3.8–9 mm (seeds 100008, 100010, 100024, 100025).

**All 7 "concurrent" layouts among the 100 test seeds** (green ≥ 8 cm left of red, where both arms move at once: 100012, 100053, 100070, 100083, 100096, 100078, 100082):
- The arm surfaces cross in 5 of the 7 (100012, 100053, 100070, 100083, 100096).
- These are counted as **successes** for:
  - `rule_based`: 5 / 5 / 5 (nominal / Real / Hard);
  - `rule_based_front`: 5 / 4 / 2;
  - teacher: 5 / 5 / 5.
- Both students keep at least 5 cm clearance in every such episode; they sequence the arms.
- Visual check: `exp/audit_fairness/out/sheets/collision_rule_based_sort_nominal_100012.jpg`. One arm's wrist-camera mount passes through the other gripper and wrist for about 80 steps (4 s).

**Collision-adjusted Sort test successes** (interpenetrating episodes counted as failures):

| method | Nominal | Real | Hard |
|---|---|---|---|
| `rule_based` | 100 → 95 | 98 → 93 | 75 → 70 |
| `rule_based_front` | 100 → 95 | 79 → 75 | 27 → 25 |
| teacher | 100 → 95 | 100 → 95 | 100 → 95 |
| students | unchanged | unchanged | unchanged |

- After adjustment, Sort nominal is no longer significant: `bc_dagger` 86 vs 95 (p = 0.064), exp_push 91 vs 95 (p = 0.39).
- Sort Real for exp_push becomes 88 vs 93 (p = 0.36).
- The Sort Hard gaps remain significant.
- Limitation: interpenetration outside the concurrent layouts was not seen in the 30-seed sample, but the other 70 non-concurrent seeds were not scanned individually.

**Fix.** Enable robot–robot contacts, or add a collision check that fails the episode, and re-evaluate Sort. At minimum, state in the report: "arm–arm contacts are not simulated; in 5/100 Sort test layouts the rule-based controllers and the teacher pass their grippers through each other and are still counted as successes (collision-adjusted Sort: rule-based 95/93/70); the student never does." Lift and Stack are unaffected: 0 near-collisions in 30 seeds × 3 conditions for every method.

### D2 — DISCLOSE: Real is the student's training distribution; Hard is the only out-of-distribution test, and there the rule-based controller is more robust

**Evidence.**
- Every training and DAgger run used `--perturb mix`. `learn/common.py:83-87` maps odd seeds to `PerturbConfig.real()`, i.e. the exact ranges of the `real_perturb` test condition.
- No training or validation config uses `hard` (verified by scanning all `exp/*` configs).
- Domain randomization is what produces the Real performance. Without it (`abl_no_dr`), Lift Real is 93 and 91 (vs 100/100) and Stack Real is 74 (vs 91).
- On the held-out Hard condition, `rule_based` (99 / 90 / 75) beats every student: Lift 75–91, Stack 58–81, Sort 25–49.
- The baseline was also tuned on Real, but only by hand on 60 validation seeds.

**Fix.** Do not call Real results "sim-to-real robustness" of the student without adding: "Real perturbations were part of the student's training distribution (domain randomization over the same ranges); on the held-out Hard stress test the rule-based controller degrades less."

### D3 — DISCLOSE: the speed advantage is inherited from the teacher's motion limits and must be measured on paired successes

**Paired step ratios, `rule_based` / `bc_dagger`**, on seeds where both succeed:

| condition | Lift | Stack | Sort |
|---|---|---|---|
| Nominal | 2.6 | 2.9 | 1.8 |
| Real | 2.5 | 2.7 | 1.8 |
| Hard | 1.4 | 1.7 | 1.07 |

Against `rule_based_front` the ratios are 2.4 / 2.2 / 1.8 (nominal).

**The speed comes from the demonstrator:**
- The privileged teacher is already 2.55× / 3.15× / 2.34× faster than `rule_based` (43 / 74 / 150 vs 110 / 233 / 352 steps, nominal). The student reproduces the teacher's speed (42 / 80 / 195 steps).
- The baseline's speed constants are conservative by design and were never tuned (`baseline/policy.py:49-74`: peak joint speed 1.5 rad/s, descent 0.10 m/s, lift 0.18 m/s, two wrist-camera look stops plus settle waits per grasp).
- So speed reflects the demonstrator's speed limits, not evidence that learning beats rules.

**Fix.**
- Report paired step ratios and show the teacher row next to them.
- Write "the student inherits the scripted teacher's faster motions; the rule-based controller's speed limits were not tuned".
- The report's `{{ratio:…}}` templates use unpaired means over successes. They happen to be close here, but state the conditioning.

### D4 — DISCLOSE: the fixed step limit binds the slow baseline, not the student

**Evidence.** I re-ran every officially failed test episode with 2× `max_steps` (`exp/audit_fairness/run_t2x.sh`, `t2x_summary.py`). Every re-run replays the official trajectory exactly up to the original limit: 0 early successes.

| method | cell | official | recovered with 2× steps | at 2× |
|---|---|---|---|---|
| `rule_based` | Sort Hard | 75 | +10 | 85 |
| `rule_based` | Stack Hard | 90 | +3 | 93 |
| `rule_based` | Sort Real | 98 | +1 | 99 |
| `rule_based` | Lift Hard | 99 | 0 | 99 |
| `rule_based_front` | Lift Real | 90 | +3 | 93 |
| `rule_based_front` | Stack Real | 73 | +6 | 79 |
| `rule_based_front` | Sort Real | 79 | +6 | 85 |
| `rule_based_front` | Sort Hard | 27 | +6 | 33 |
| `rule_based_front` | Lift Hard | 46 | +1 | 47 |
| `rule_based_front` | Stack Hard | 19 | 0 | 19 |
| `bc_dagger` | Lift Hard | 75 | 0 | 75 |
| `bc_dagger` | Stack Real | 90 | +1 | 91 |
| `bc_dagger` | Stack Hard | 74 | +1 | 75 |
| `bc_dagger` | Sort nominal | 86 | 0 | 86 |
| `bc_dagger` | Sort Real | 77 | +1 | 78 |
| `bc_dagger` | Sort Hard | 25 | +5 | 30 |

- Student failures are deadlocks (hovering), which more time does not fix. Baseline failures are often still mid-retry when time runs out.
- The rule-based controller also finishes many of its *successes* late: in the last 25% of the budget for Stack nominal 12/100 and Sort Hard 13/75. The students rarely do (at most 5 episodes in any cell).

**Implication.**
- The protocol is identical for all methods, so this is fair as defined.
- But the conclusions are sensitive to the SPEC's step budget. At 2× budget:
  - Sort Real flips to front-only 85 vs student 78;
  - the Stack Real advantage over front-only shrinks from 17 to 12 points;
  - `rule_based`'s lead on Sort Hard grows to 85 vs 30.

**Fix.** Add one sentence: "Rule-based failures are partly time-outs during retries (e.g. 10/25 Sort-Hard failures succeed with 2× time); student failures are not."

### D5 — DISCLOSE: image resolution favours the baseline

**Evidence.**
- Students observe 96×128 images rendered natively (`learn/evaluate.py:108-113`: size and cameras are taken from the checkpoint).
- The baselines observe 480×640 (`baseline/eval_baseline.py:185`).
- The camera sets per task are identical: front plus right wrist for Lift/Stack; front plus both wrists for Sort.
- Full resolution gives the baseline 25× more pixels. Its nominal front-camera localisation error is 0.8 mm (median).

**Fix.** State the resolutions. This difference favours the baseline, so it does not inflate the student.

### D6 — DISCLOSE: single-run student numbers vs training-seed spread; no post-hoc per-task source

**Evidence.**
- Test results of the independent final models per task (`bc_dagger` / `bc_dagger_seed1` / `bc_dagger_seed2` / `bc_dagger_explore`):
  - Lift Hard: 75 / 75 / 89 / 91
  - Stack Real: 90 / 97 / 93 / 95
  - Stack Hard: 74 / 67 / 58 / 81
  - Sort Real: 77 / 91 / 81 / 88
  - Sort Hard: 25 / 40 / 31 / 49
- The report shows one run per task. exp_sort's run is the weakest of its three.
- `content.json:74-90` already has `source_labels` and "DAgger schedule chosen per task on validation seeds" for `bc_dagger_explore`, but no `source` is set.
- Switching the per-task source now, after the test results are visible, would be selection on test.
- For reference, validation on the same 400 episodes prefers:
  - Lift: exp_lift (399–400 vs 394);
  - Sort: exp_push (364 vs 355);
  - Stack: a tie (388 vs 388).
- exp_lift's n_exec = 1 was chosen on a one-episode validation margin and is worse under Hard (36/50 vs 44/50 on validation seeds, `exp/exp_lift/NOTES.md:115-117`); it was correctly not re-tested.

**Fix.** Report mean (min–max) over the independent final models, or all rows, and keep `bc_dagger` fixed as pre-designated. Never re-pick per task by test.

### D7 — DISCLOSE: the ablation table uses a mismatched reference row; the DAgger attribution is unsupported

**Evidence.**
- `content.json:96-100` uses `bc_dagger` as "Full model". For Lift that is exp_lift's model: iteration 6, 2500-step cap, two extra β = 0 iterations, selected on validation, n_exec 1. Its results are 100 / 100 / 75.
- The ablations instead use the README budget, the last iteration and n_exec 2.
- The matched reference `abl_full_ref` scores 99 / 100 / 91 (replicate 100 / 100 / 98) and is not in `content.json`.
- Against `bc_dagger`, "w/o DART" (Hard 82) and "w/o DR" (Hard 85) look *better* than the full model on Hard.
- Equal-data BC (`abl_bc_equal_data`, 900 DART demos, no DAgger) scores 100 / 99 / 95 (replicate 100 / 99 / 98) on Lift. On Stack it scores 92 / 89 / 59 and 97 / 95 / 84, vs full recipe 97 / 91 / 62 and 99 / 90 / 56.

**Fix.**
- Add `abl_full_ref` to `content.json` and use it as the ablation reference row.
- State that equal-data BC matches the DAgger recipe on Lift and is inconsistent on Stack, so "BC+DAgger (ours)" should not credit DAgger itself.

### D8 — DISCLOSE: development effort is asymmetric in the student's favour

**Evidence.**
- **Baseline:** one agent, about 1 h of visible development (first baseline file 15:18). It was frozen at 16:13:47 after 60 validation seeds per condition (`baseline/FROZEN_PARAMS.txt`; sha256 of `policy.py`, `perception.py`, `kinematics.py`, `calib.py` and `eval_baseline.py` re-verified and matching). The agent was stopped at 16:40.
- **Students:** five experiment agents, about 2.2–3.7 h each (15:59 until 18:13–19:40), plus the `learn/` library agent. They had GPU access, up to 200 validation seeds per condition, 6–8 checkpoints per pipeline, and multiple recipe variants.
- The baseline's speed and arm scheduling were never optimised.

**Fix.** Disclose this. It does not invalidate the results, but it means "well-implemented" carries far less tuning than the student.

### M1 — MINOR: agents saw test results before freezing their own models

- exp_stack read the rule-based **test** numbers at about 17:10 (`exp/exp_stack/NOTES.md:108-110`) and froze at 18:07.
- exp_lift and exp_sort ran their `bc` test runs (16:50 and 17:18) before choosing `bc_dagger`.
- Selection still followed validation rules that were written in advance, and no decision used a test number.
- Note it in a protocol footnote.

### M2 — MINOR: test seeds were used to check the stress-test design

`so101sim/README.md:162-163` checked the `hard()` magnitudes against the expert on the **test** seeds ("so no magnitude needed adjusting"). Nothing was changed, so the impact is nil. Validation seeds should be used for such checks.

### M3 — MINOR: the report builder silently keeps the newest duplicate

`report/make_figures.py:228` keeps the newest of duplicate (method, task, condition) records without warning. Any later re-run on test seeds written to `results/` under a canonical method name would silently replace the canonical number. Make duplicates an error.

Today there are no duplicates, and `results/audit_repro.json` uses non-canonical `*_repro` names, so the builder ignores it. Keep audit outputs that way.

### M4 — MINOR: "clearly better" claims need paired tests

exp_push's report says its student is clearly better than `rule_based_front` on Real. Sort Real is 88 vs 79 (p = 0.16) and Lift Real is 97 vs 90 (p = 0.065); neither is significant. With n = 100, gaps below about 8–10 points are usually noise. Use paired tests for "better" claims.

### M5 — MINOR: student physical plausibility

No physics exploits were found in successful student episodes:
- robot–cube contact penetration ≤ 2.1 mm (all methods ≤ 2.5 mm);
- no cube "teleports" (max displacement 3.5 cm per control step);
- no thrown cubes (free-flight horizontal speed ≤ 0.29 m/s);
- no cube below the table.

Sloppier than the rule-based controllers and the teacher:
- Sort: cubes released from up to 6 cm (one exp_push nominal success). Under Hard, 4–5 released cubes left the gripper more than 2 cm above the table (max 3.2–3.4 cm).
- Stack: red released more than 1 cm above green in 0 nominal, 1–2 Real and 2–7 Hard successful episodes per 30 seeds (max 2.6 cm). Rule-based releases never exceed 0.7 cm.
- Sort cube speeds up to 0.9 m/s, vs ≤ 0.4 m/s for the rule-based controllers and ≤ 0.3 m/s for the teacher.
- The left arm drifts up to 0.11 rad in single-arm tasks.

These are plausible on hardware but untested there.

### M6 — MINOR: baseline README is stale

`baseline/README.md` still contains `RESULTS_TABLE_PLACEHOLDER` and predates the Hard runs. Documentation only.

---

## 2. Checks that PASSED (no leakage, same protocol)

### 1. Student test-time inputs — PASS

- `learn/policy.py:62-65,88-96`: actions are computed from `obs["images"]` (resized), `obs_state(obs)` and `obs["prompt"]`. `obs_state` reads only `obs["state"]` (`learn/common.py:108-117`, the measured joints including calibration bias).
- `learn/evaluate.py:177-197`: the policy only receives `obs`. `info` is used only for the success flag (line 192). `bind_env` is called only if the policy defines it (line 179), and `LearnedPolicy` does not.
- All 96 student test records in `results/` have `eval_config.policy == "learned"`. This excludes `results/audit_repro.json`, another auditor's reproduction file whose `*_repro` method names the report builder ignores. Every test script in `exp/*` calls `learn.evaluate --policy learned`.
- The checkpoints' model configs take only images, state and an unused task id. The auxiliary privileged head (`aux_dim` 16) is used only in training; at inference `predict_chunk` reads `o["action"]` alone.
- No access to `info["priv"]`, `env.unwrapped`, `priv_state`, true joints, offsets or the expert at test time.

### 2. Baseline inputs — PASS

- `baseline/policy.py` reads only `obs["state"]` (lines 133-134), `obs["images"]` (lines 283-288 and 310-316) and nominal calibration (`calib.py:320-328`, from the `so101sim/layout.py` constants).
- The wrist-camera pose comes from forward kinematics of the *reported* joints plus the URDF mount (lines 274-277), not from the privileged `camera_params`.
- `eval_baseline.py:38-69` reads `priv` only after each step, for logging.
- The wrist intrinsics fy = 514.7 match the sim's 50° camera. Max steps, success check and perturbations are the env defaults.
- No bugs found. I scanned the event logs of all 38 `rule_based` test failures (category, attempts, timing), read 15 in full and viewed 5 failure videos (item 5 below).

### 3. Same protocol — PASS

- Same env defaults: distortion on, `MAX_STEPS` 300 / 400 / 600 (`so101sim/env.py:25,97`), success computed inside the env (`env.py:564`).
- Per-seed RNG streams are independent of image size and camera set (`env.py:456-462`).
- Empirically, perturbation draws, initial states, `q_true` and 40 random steps are bit-identical between 480×640 and 96×128 for all 9 task × condition pairs.
- My independent episode loop reproduces the official records exactly: **1080/1080** episodes (36 cells × test seeds 100000–100029, covering the students and both baselines), with identical outcome *and* step count. The 3 teacher cells have no per-episode official record to compare against.

### 4. Test-set hygiene — PASS

- Wherever logs exist, they show exactly one test run per (checkpoint, condition), and every results file holds one record per (method, task, condition).
- No training seed is ≥ 50000.
- No `ep_*.npz` file with a validation or test seed exists in any training directory. The only ones are two 100-episode validation trace folders in `exp/exp_sort/analysis`.
- Validation rollouts are never written as training data (`learn/dagger.py:133-140`).
- `hard` appears in no training or validation config.
- All students were frozen before their Hard tests (NOTES timestamps).
- The baseline was frozen before its first test run, and its code hashes are unchanged.

### 5. Baseline failures are genuine, not quick-fix bugs

**`rule_based`:**
- There are no perception misses or crashes in all 900 baseline test episodes.
- Its failures come from eye-in-hand localisation error caused by the unknown joint offsets. The error has median 0.7–0.85 cm under Real and 1.4–1.8 cm under Hard (p90 about 3 cm, max 5.5 cm). The bias is systematic, so retries repeat the miss.
- On top of that, slow retries and sequential arm scheduling exhaust the step budget.
- Inspected cases:
  - Lift Hard 100092: two grasps beside the cube, 2.5–4.8 cm estimation error.
  - Stack Hard 100018, 100020, 100021, 100032: green misestimated by 2.4–2.9 cm, so red was placed beside it. The verify-and-retry step caught this but ran out of time. Three look moves hit the 80-step cap.
  - Sort Hard 100001, 100011, 100017, 100020, 100025, 100030; Sort Real 100064 and 100094: three misses with a consistent 1.4–4.6 cm error, the left arm waiting, and time-outs.
- Only the speed and scheduling constants could be changed "in minutes", and they would need re-validation (and could add arm collisions, §D1).

**`rule_based_front`:** its failures (videos of Lift Real 100001 and Stack Real 100001) are the expected result of an open-loop design with a biased front camera. Retries re-measure with the same bias.

---

## 3. Reproduction

All commands run from `/home/qhhu/yushi/proj` with `MUJOCO_GL=egl` and at most 6 workers. Everything is analysis only; outputs go to `exp/audit_fairness/out/`.

- `bash exp/audit_fairness/run_matrix.sh`: 39 cells (Sort × 5 policies × 3 conditions; Lift/Stack × 4 policies × 3 conditions) on test seeds 100000–100029, computing arm clearance and exploit signals.
- `bash exp/audit_fairness/run_refine.sh` and `run_concurrent.sh`: mesh-surface clearance on every flagged episode and on all 7 concurrent Sort layouts.
- `bash exp/audit_fairness/run_t2x.sh`: every officially failed episode re-run with 2× steps.
- `python exp/audit_fairness/paired_stats.py`, `collision_summary.py`, `exploit_summary.py`, `t2x_summary.py` and `repro_check.py`: the tables above.
- Contact sheets: `exp/audit_fairness/out/sheets/`, including the collision render. Baseline video sheets were viewed from `baseline/media/*.mp4` via `video_sheet.py`.
