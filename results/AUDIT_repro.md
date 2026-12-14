# AUDIT_repro: independent reproduction of the Track-1 test results

Written by the auditor with the reproduction focus, 2026-12-01, 19:40–20:05 UTC. I did not edit any code or result file of
another agent. My own files are this note, `results/audit_repro.json` (54 records, every method name ends in `_repro`, so
none of them can enter the main table) and `exp/audit_repro/` (scripts, raw per-cell outputs and logs).

## Bottom line

* **The recorded numbers are genuine and reproduce bit-for-bit.** I re-ran all 18 requested cells with my own episode loop:
  {bc_dagger, rule_based, rule_based_front} × {lift, stack, sort} × {nominal, real_perturb}, test seeds 100000–100029,
  30 episodes per cell. All **540/540 episodes match the recorded per-episode outcomes, both success and step count**, and no
  cell differs from the record. For the main CPU run, the ">2 of 30" threshold is never reached.
* **Extended checks.**
  * The three bc_dagger students on all 100 test seeds: 600/600 episodes identical to the record.
  * exp_push's `bc_dagger_explore` on seeds 100000–100029: 180/180 identical.
  * An independent success check, computed from the privileged end state on the evaluator side, agreed with the env's
    success flag in all 2880 episodes I ran.
* **The checkpoints are the ones that were tested.**
  * The files exist, and their modification times are earlier than their test evaluations.
  * Their training lineage (config.json and train_result.json) matches the recipes described in the NOTES.
  * The baseline source hashes equal those in `baseline/FROZEN_PARAMS.txt`.
* **The student's outcomes are not robust to inference numerics.** With GPU inference or 4 CPU threads instead of 1, the
  network outputs move by at most 2.6e-4 rad, yet borderline episodes flip:
  * Stack real_perturb on seeds 100000–100029: **27/30 against 24/30 recorded (+3 > 2/30)**.
  * On all 100 seeds the student's counts span stack real 90–93, sort nominal 85–87, sort real 77–79 and stack nominal
    99–100; lift does not change.
* **The verified numbers do not support the headline claim "a trained RGB student beats rule-based visual-IK control".**
  * Against the strong `rule_based` controller, none of the four student models (bc_dagger, its two training-seed
    replicates, bc_dagger_explore) wins a single task×condition cell. That is 0 significant wins and 20 significant losses
    out of 36 paired comparisons.
  * Against `rule_based_front`, bc_dagger wins on lift and stack under real and hard perturbations, loses on sort nominal
    and ties on sort real and hard.

## What I ran

* `exp/audit_repro/repro_eval.py` is my own runner. It does not call `learn.evaluate` or `baseline/eval_baseline.py`, and it
  never reads any result file.
  * For each episode it builds `so101sim.make_env` with the checkpoint's image size and cameras (student), or at 480×640
    with the task's cameras (baseline), as the recorded runs did.
  * It calls `env.reset(seed)`, then passes **only `obs`** to `LearnedPolicy` or `VisualIKPolicy`, executes every returned
    action, and stops on terminated or truncated.
  * It records success, steps, a SHA-1 of the executed action sequence, a SHA-1 of the first observation, and an
    evaluator-side success re-check from `info["priv"]`.
* **Settings.** I used the recorded execution settings:
  * lift: n_exec 1.
  * stack and sort: checkpoint default n_exec 2.
  * Inference on CPU with 1 torch thread per worker, as in every recorded test eval.
  * 6 env workers, `MUJOCO_GL=egl`, EGL on GPU 0, one cell at a time. The machine was idle (load < 11).
* **Comparison.** The runner never reads a result file. I compared episode by episode only after the fresh runs were
  written: against `per_episode` in `results/exp_{lift,stack,sort}_test.json` and `exp_push_test.json`, and against
  `episodes_detail` in `results/baseline_<method>_<task>_<cond>.json`. The scripts are `exp/audit_repro/compare.py` and
  `supp_compare.py`. Before running I had looked at the record schema, at a few recorded values and at the baselines'
  success counts on the first 30 seeds. None of that can influence a deterministic re-run.
* **Driver.** `exp/audit_repro/run_all.sh {main|gpu|threads|explore|full100|gpu100|cpu4t100}`; logs are in
  `exp/audit_repro/logs/`.
* **Baseline status.** `baseline/READY` already existed (the coordinator touched it at 16:56), so no polling was needed.
  All 18 baseline test files were present.

## 1. Integrity checks

| item | finding |
|---|---|
| lift bc_dagger ckpt `exp/exp_lift/main/ckpt/iter6/ckpt_last.pt` | Exists, sha256 58b21869…, written 17:28:44, before its test at 17:31.<br>Chain: iter0 BC from scratch, 6000 steps (20 epochs) on 287 episodes; iter1–6 each warm-started from the previous iteration, 2500 steps.<br>Final aggregate: 7 data dirs, 1487 episodes, 73,499 frames. Iters 0–4 trained on CPU, 5–6 on cuda:0.<br>Matches NOTES and the record notes. |
| stack bc_dagger ckpt `exp/exp_stack/main/ckpt/iter6/ckpt_last.pt` | Exists, sha256 39066218…, written 17:50:59, before its tests at 18:07–18:15.<br>Steps per iteration: iter0 8700 (20 epochs, 265 episodes, CPU), iter1 4864 (GPU), iter2 6448 (CPU fallback), iter3–6 8000 each (cap).<br>Final aggregate: 1265 episodes, 125,648 frames. Matches NOTES and device_log. |
| sort bc_dagger ckpt `exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt` | Exists, sha256 07e7618e…, written 17:54:19, before its tests at 18:06–18:12.<br>Steps: main iter0 7392 (12 epochs, 183 episodes), iter1–3 4000 each, cont iter4–7 4000 each.<br>9 data dirs including the 200 extra demos (`extra/demo2`); 1264 episodes, 268,843 frames. Matches NOTES. |
| exp_push checkpoints (lift_b iter2, stack_a iter6, sort_b iter5) | Exist (sha256 ea8ef473…, f66507b7…, 50b8fd2e…) and were written before their tests. |
| training and selection seeds | lift: 0–299, 2000–2149, 3000–3149, 4000–4149, 5000–5149, 6000–6299 and 7000–7299, checked against the episode files still on disk.<br>stack: subsets of 10000–16199, from collect_summary.json.<br>sort: subsets of 20000–27149, from the dagger configs; its data was deleted.<br>None overlaps validation (50000–50199) or test (100000–100099). The val files support the stated selection totals (lift 399/400 for iters 4–6 and 400/400 with n_exec 1; stack iter6 388; sort cont7 355). |
| baseline code | sha256 of policy, perception, kinematics, calib and eval_baseline equals the post-16:15 hashes in FROZEN_PARAMS.txt. Files last modified ≤ 16:14:51; test runs 16:15–16:55. |
| sim and learn code | Last modified ≤ 16:06:26, before every test evaluation. |
| leakage through images or the policy interface | Debug sites are transparent (rgba alpha 0). My loop gives the policies nothing but `obs` and still reproduces every outcome, so no recorded result depended on `info` or `priv`. |
| repeated test evals | Every test-seed `[eval]` line in the logs appears once per checkpoint×condition, and no result file has duplicate test records. The only duplicates are in `baseline_summary.json`, which the report excludes. |

## 2. Reproduction (main task): fresh run vs recorded, seeds 100000–100029

| method | task | condition | fresh k/30 | recorded k/30 | diff | identical episodes (success and steps) | flips | independent-check mismatches |
|---|---|---|---|---|---|---|---|---|
| bc_dagger | lift | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| bc_dagger | lift | real_perturb | 30 | 30 | 0 | 30/30 | 0 | 0 |
| bc_dagger | stack | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| bc_dagger | stack | real_perturb | 24 | 24 | 0 | 30/30 | 0 | 0 |
| bc_dagger | sort | nominal | 26 | 26 | 0 | 30/30 | 0 | 0 |
| bc_dagger | sort | real_perturb | 22 | 22 | 0 | 30/30 | 0 | 0 |
| rule_based | lift | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based | lift | real_perturb | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based | stack | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based | stack | real_perturb | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based | sort | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based | sort | real_perturb | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based_front | lift | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based_front | lift | real_perturb | 25 | 25 | 0 | 30/30 | 0 | 0 |
| rule_based_front | stack | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based_front | stack | real_perturb | 21 | 21 | 0 | 30/30 | 0 | 0 |
| rule_based_front | sort | nominal | 30 | 30 | 0 | 30/30 | 0 | 0 |
| rule_based_front | sort | real_perturb | 21 | 21 | 0 | 30/30 | 0 | 0 |

The recorded runs used 2 (stack) or 6 workers and an unknown EGL GPU. Mine used 6 workers on GPU 0. Neither the worker count
nor the rendering GPU changed any outcome.

## 3. Sensitivity to inference numerics (CPU vs GPU, thread count)

The env is deterministic for a given seed. The student, however, is reproducible only when the inference numerics are
identical: CPU with 1 torch thread, which is what every recorded test used.

**GPU vs CPU network output.** I ran GPU inference with the CPU network evaluated in shadow at every query (not executed).
The largest |Δaction| per query was 0.8–2.4e-5 rad at the first query (median per cell) and at most 2.6e-4 rad over any
episode. Small as that is, contact-rich closed loops amplify it.

| student cell | recorded (CPU, 1 thread) | rerun CPU, 1 thread | GPU | CPU, 4 threads | seeds whose outcome differs across the 3 configs |
|---|---|---|---|---|---|
| seeds 100000–100029, stack real_perturb | 24/30 | 24/30 | **27/30** (seeds 100001, 100018, 100028 fail→succeed) | **27/30** (same 3 seeds) | 3 |
| seeds 100000–100029, sort nominal | 26/30 | 26/30 | 25/30 | 26/30 | 1 |
| seeds 100000–100029, sort real_perturb | 22/30 | 22/30 | 22/30 (1 flip each way) | 23/30 | 2 |
| 100 seeds, lift nominal / real | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 0 / 0 |
| 100 seeds, stack nominal | 100 | 100 | 99 | 100 | 1 |
| 100 seeds, stack real_perturb | 90 | 90 | 91 | 93 | 5 |
| 100 seeds, sort nominal | 86 | 86 | 85 | 87 | 3 |
| 100 seeds, sort real_perturb | 77 | 77 | 78 | 79 | 11 |

Under GPU inference, step counts differ in most stack and sort episodes. Some differences are tens of steps, and a few exceed
100 (+141, −125), which is the signature of stuck phases whose exit time is chaotic. Lift moves by at most a few steps.

## 4. Supplementary reproductions

* **bc_dagger on all 100 seeds, CPU, 1 thread.** 600/600 episodes identical. Counts: lift 100/100 and 100/100; stack 100 and
  90; sort 86 and 77, exactly as recorded.
* **bc_dagger_explore (exp_push), seeds 100000–100029, CPU, 1 thread.** 180/180 episodes identical to
  `exp_push_test.json`. Counts: lift 30 and 30, stack 30 and 29, sort 27 and 26.
* I did not re-run hard_perturb, which was outside the requested scope.

## 5. What the verified numbers support

These are paired tests on the recorded 100-episode test cells, all of which come from the deterministic pipeline verified
above (`exp/audit_repro/paired_stats.py`, `exp/audit_repro/all_students_vs_baselines.md`). Each cell is k/100; the p-value
is an exact McNemar test on the 100 shared seeds.

| task | condition | bc_dagger | rule_based (p) | rule_based_front (p) | paired median step ratio, rule_based/student (both solved) |
|---|---|---|---|---|---|
| lift | nominal | 100 | 100 (tie) | 100 (tie) | 2.59 |
| lift | real | 100 | 100 (tie) | 90 (student better, p=0.002) | 2.52 |
| lift | hard | 75 | 99 (student worse, p=8e-7) | 46 (student better, p=8e-5) | 1.36 |
| stack | nominal | 100 | 100 (tie) | 100 (tie) | 2.85 |
| stack | real | 90 | 100 (student worse, p=0.002) | 73 (student better, p=0.003) | 2.81 |
| stack | hard | 74 | 90 (student worse, p=0.0025) | 19 (student better, p=3e-14) | 1.80 |
| sort | nominal | 86 | 100 (student worse, p=1e-4) | 100 (student worse, p=1e-4) | 1.94 |
| sort | real | 77 | 98 (student worse, p=2e-5) | 79 (n.s., p=0.87) | 1.84 |
| sort | hard | 25 | 75 (student worse, p=1e-11) | 27 (n.s., p=0.87) | 1.09 |

**Every student model** (bc_dagger, bc_dagger_seed1, bc_dagger_seed2, bc_dagger_explore), counting cells with p < 0.05:
* Against rule_based: 0 wins, 20 losses, 16 non-significant.
* Against rule_based_front: 17 wins, 4 losses (sort nominal for every model), 15 non-significant.

The p-values are not corrected for multiple comparisons, and the direction of every conclusion is unchanged under the
numeric variation in section 3.

## 6. Verdicts

| # | severity | issue | evidence | suggested fix or wording |
|---|---|---|---|---|
| 1 | **BLOCKING** | "Trained RGB student beats rule-based visual-IK control" is false as stated. Against the strong `rule_based` it ties or loses in all 9 cells. Against the front-only controller it loses on sort nominal and ties on sort real and hard. The report's protocol makes the weaker front-only controller "the main comparison" (`report/content.json`, "Protocol" paragraph). | Section 5; all four student models give 0 significant wins against rule_based out of 36. Reproduced exactly (sections 2 and 4). | Narrow the claim: "In simulation the RGB student matches the wrist-relocalising rule-based controller on Lift (nominal, Real) and Stack (nominal) using 2.5–2.9× fewer control steps. It beats our previous front-camera-only design under Real/Hard perturbations on Lift and Stack. It is less reliable than the wrist controller on Stack-Real, on all Sort conditions, and on every held-out Hard condition." Do not present the front-only controller as "rule-based visual IK" in general. |
| 2 | DISCLOSE | The speed advantage (2.6× on lift, 2.8–2.9× on stack, 1.8–1.9× on sort) is mainly a design artifact. The student clones a fast privileged teacher (43/74/150 steps); the rule-based controllers use deliberately conservative limits: joint 1.5 rad/s, descent 0.1 m/s, settle waits, wrist look poses. `avg_steps_success` is also conditional on success and is computed over different episode subsets. | `baseline/FROZEN_PARAMS.txt`; teacher steps in `results/expert_privileged.json`; paired ratios in section 5. | Report paired ratios over episodes both methods solved. Say the speed is inherited from the teacher and that the baselines were tuned for reliability, not speed. Do not claim learning makes control faster. |
| 3 | DISCLOSE | Student test numbers are one draw from numerically chaotic rollouts. They reproduce only with CPU, 1-thread inference; GPU or multi-thread inference changes the outcome of up to 11 of 100 episodes per cell (0 on lift). Stack real on seeds 100000–29 exceeds the 2/30 threshold (+3). Several selection margins sit inside this noise: lift n_exec 1 won by 1 episode of 400, stack iter6 388 vs 383, sort cont7 355 vs 351. | Section 3; `exp/audit_repro/numeric_variants_100.md`. | State the inference configuration with the table (CPU, 1 thread, n_exec). Give ± ranges (e.g., stack Real 90–93, sort Real 77–79). Call 1–5-episode val margins ties, not wins. None of the conclusions in #1 change. |
| 4 | DISCLOSE (becomes BLOCKING if done after the fact) | The report's "ours" row is set up to pick its source per task, `bc_dagger` or `bc_dagger_explore` ("DAgger schedule chosen per task on validation seeds"), but all test numbers are already known. On val, stack is a tie (388 vs 388/400); exp_push leads on sort (364 vs 355) and exp_lift on lift (400 vs 394). The explore student scores higher on test (sort 91/88/49 vs 86/77/25). | `report/content.json` source_labels; val files; section 4 (explore numbers reproduced). | Fix the source rule in writing as val-only, including the stack tie-break, and apply it mechanically. Better: show both students, or the 3-seed means already measured (sort 89.3/83.0/32.0; stack 99.7/93.3/66.3; lift 100/99.3/79.7). |
| 5 | DISCLOSE | The Real condition is in-distribution for the student: DR uses exactly `PerturbConfig.real()` on odd training seeds. Only Hard is held out, and on Hard the student loses to rule_based on every task (75/74/25 vs 99/90/75) and does not beat front-only on sort (25 vs 27). The lift student's n_exec 1 (val margin of 1 episode) deadlocks under the servo deadband (36/50 vs 44/50 with n_exec 2 on val, exp_lift diagnostics). | `learn/README.md` section 1 (`--perturb mix`); exp_lift NOTES 17:33 entry; section 5. | Say that "robustness to Real" is robustness to the training perturbation family, and give the Hard results the same weight. |
| 6 | DISCLOSE | Calling the method "BC+DAgger" attributes the gain to DAgger, which the measurements do not support. BC with the same number of DART episodes (900) equals the full recipe on lift and is not consistently worse on stack. Lift test, two training seeds each: bc900 nominal 100 and 100, real 99 and 99, hard 95 and 98; full recipe 99 and 100, 100 and 100, 91 and 98. The bc vs bc_dagger rows confound DAgger with 5–7× more training episodes. | `results/exp_ablation_test.json`, `exp_ablation_rep2_test.json` (abl_bc_equal_data vs abl_full_ref). | Present DAgger as one way to collect more on-policy data. Show the equal-data BC row next to the main row. |
| 7 | DISCLOSE | Training-run variance is large compared with several of the differences discussed. Sort is 86–92, 77–91 and 25–40 across 3 training seeds; stack Hard 58–74; lift Hard 75–89. The submitted sort model is the weakest of its three. | `results/exp_{lift,stack,sort}_seeds.json`. | Report the main model plus the seed range, or the 3-seed means. |
| 8 | MINOR | The "ours" recipe is not one recipe; each task used a different modified version of the README recipe. Lift: 2500-step cap, 287 demos, 2 extra β=0 iterations, n_exec 1. Stack: per-device step caps, 2 extra β=0 iterations. Sort: 200 extra demos and 4 extra iterations through a wrapper. All of this is documented, and the checkpoints match it. | Section 1; NOTES. | Add one sentence per task in the method section or table caption. |
| 9 | MINOR | The student is evaluated on natively rendered 96×128 images, never on the 480×640→96×128 INTER_AREA path a real camera would go through; the baselines get 480×640. This is not unfair in simulation, but it is untested for sim-to-real. | `learn/README.md` §4 note; `eval_config.env_image_size = null`. | Run one `learn.evaluate --full-res` cell before any sim-to-real statement. |
| 10 | MINOR | The baseline documentation is unfinished: `baseline/README.md` still contains `RESULTS_TABLE_PLACEHOLDER` and `results/baseline_rule_based.md` contains `RESULTS_PLACEHOLDER`. `baseline_summary.json` has no hard_perturb records; the report excludes it. | The files themselves. | Take the baseline numbers only from `results/baseline_<method>_<task>_<cond>.json`, which I verified. |
| 11 | MINOR | `results/audit_repro.json` sits in `results/`. The report builder will list its `*_repro` methods as UNMATCHED; it never uses them. | `report/make_figures.py` `aggregate()`. | Leave it as is, or add the file to `results_exclude` to silence the warning. |

No issue found with: test seeds leaking into training or selection, checkpoint swapping, harness success counting, the
baseline's frozen state, or privileged information reaching either policy at test time.

## Files

* `results/audit_repro.json`: 54 records.
  * 18 primary 30-seed cells (`bc_dagger_repro`, `rule_based_repro`, `rule_based_front_repro`; `primary_audit_cell: true`).
  * Supplementary records: `bc_dagger_gpu_repro` and `bc_dagger_cpu4threads_repro` (30 and 100 seeds),
    `bc_dagger_explore_repro` (30 seeds), and `bc_dagger_repro` on 100 seeds.
  * Each record has per-episode outcomes and its comparison with the recorded file.
* `exp/audit_repro/`:
  * Scripts: `repro_eval.py`, `run_all.sh`, `compare.py`, `supp_compare.py`, `build_json.py`, `paired_stats.py`.
  * Outputs and tables: `cells/*.json` (raw runs), `compare_main.md`, `numeric_variants_100.md` and `.json`,
    `all_students_vs_baselines.md`, `supp_summary.json`, `logs/`.
