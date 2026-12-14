# confirm_eval — round-2 confirmatory evaluation of every frozen round-1 method (seeds 100100-100199)

Agent: confirm_eval. Launched 2026-12-01 20:50 UTC (started reading 20:38). Running log of exactly what was run and measured.
All commands from `/home/qhhu/yushi/proj` (or the code snapshot below), `export MUJOCO_GL=egl`, PY=/home/qhhu/yushi/proj/.venv/bin/python.
Limits: <= 6 env worker processes and <= 8 torch threads in total; <= 3 GB under exp/confirm_eval; GPU only for EGL (students on CPU, 1 thread/worker as in round 1).
Seeds: ONLY confirmatory test seeds 100100-100199 for the final evals (each model x condition exactly once);
instrumentation smoke tests on dev seeds < 50000 only. Round-1 test seeds 100000-100099 are never used.

## Log

### 20:38-20:45 UTC — read SPEC.md (incl. Round 2 pre-registration), READMEs, AUDIT_{stats,fairness,repro}.md, exp NOTES
Round-1 test settings looked up from the round-1 records (`eval_config`, NOTES):
| method | task | checkpoint | n_exec | evaluator |
|---|---|---|---|---|
| rule_based / rule_based_front | all | (no ckpt; Params() / Params(use_wrist=False, wrist_place_refine=False)) | 1 action/query | baseline/eval_baseline.py, 480x640, 6 workers |
| privileged_expert (teacher v1) | all | – | – | `python -m so101sim.tools.eval_expert` (render=False) |
| bc | lift | exp/exp_lift/main/ckpt/iter0 | 2 (ckpt default) | learn.evaluate, CPU, 1 thread/worker, 96x128 native |
| bc_dagger | lift | exp/exp_lift/main/ckpt/iter6 | **1** (`--n-exec 1`) | " |
| bc_dagger_seed1 / _seed2 | lift | exp/exp_lift/rep1, rep2 /ckpt/iter6 | **1** | " |
| bc_dagger_explore | lift | exp/exp_push/lift_b/ckpt/iter2 (BEST_lift.json) | 2 | " |
| bc / bc_dagger | stack | exp/exp_stack/main/ckpt/iter0 / iter6 | 2 | " |
| bc_dagger_seed1 / _seed2 | stack | exp/exp_stack/seed1, seed2 /ckpt/iter6 | 2 | " |
| bc_dagger_explore | stack | exp/exp_push/stack_a/ckpt/iter6 (BEST_stack.json) | 2 | " |
| bc / bc_dagger | sort | exp/exp_sort/main/ckpt/iter0 / exp/exp_sort/cont/ckpt/iter7 | 2 | " |
| bc_dagger_seed1 / _seed2 | sort | exp/exp_sort/rep1/cont, rep2/cont /ckpt/iter7 | 2 | " |
| bc_dagger_explore | sort | exp/exp_push/sort_b/ckpt/iter5 (BEST_sort.json) | 2 | " |
| abl_full_ref / abl_no_wrist / abl_bc_equal_data (optional) | lift | exp/exp_ablation/{full_ref/iter4, no_wrist/iter4, bc900/iter0} | 2 | " |
| same (optional) | stack | exp/exp_ablation/{stack_full_ref/iter4, stack_no_wrist/iter4, stack_bc900/iter0} | 2 | " |
All checkpoints: `ckpt_last.pt` (EMA weights), policy_defaults n_exec 2, temporal_ensemble False, 96x128;
cameras front+right_wrist (lift/stack), front+left_wrist+right_wrist (sort), front only for abl_no_wrist.

### 20:43 UTC — frozen code snapshot `exp/confirm_eval/code_r1/` (so101sim, learn, baseline; no media/runs/caches)
Reason: round-2 agents will edit shared code (teacher v2 in so101sim/expert.py, maybe learn/) while these evals run;
every confirmatory cell must use the round-1 code. All `.py` sha256 identical to the shared tree at 20:43
(`code_hashes_shared_2050.txt` == `code_hashes_snapshot.txt`); so101sim/assets identical (aggregate sha256 4c6bfcfe...);
baseline hashes equal `baseline/FROZEN_PARAMS.txt` (policy 0da26f55, perception 0d82489a, kinematics b819fcce,
calib 52060d99, eval_baseline 4532223f = post-16:15 version). Shared code mtimes all <= 16:14:51 (before round-1 tests).
Checkpoint sha256 prefixes in `ckpt_hashes.txt` (match AUDIT_repro: 58b21869, 39066218, 07e7618e, ea8ef473, f66507b7, 50b8fd2e).

### 20:44-20:48 UTC — instrumentation for sort arm-arm proximity (evaluator-side, no evaluator/controller code changed)
- `tools/armprox.py`: ArmClearance (convex hulls of all arm geoms, mj_geomDistance, cap 15 cm; primitive collision boxes
  separately) + SurfaceClearance (dense samples ~1/2 mm^2 + vertices of the real non-convex link meshes, KD-tree),
  both copied from exp/audit_fairness (audit_rollout.py / refine_clearance.py). Per step (after reset and after every
  env.step, TRUE sim state, separate MjData): hull, box, and mesh-surface distance whenever hull < 2 cm.
  Per episode: min_dist_m (exact below 2 cm, otherwise a lower bound), steps < 1 cm, < 3 mm, < 1.5 mm (= interpenetration:
  surfaces cross/touch at the sampling resolution), steps with primitive-box overlap (would be a sim contact).
- `tools/prox_hooks.py` + drivers `tools/run_{learned,baseline,teacher}.py`: run learn.evaluate / baseline eval_baseline.py /
  so101sim.tools.eval_expert FROM THE SNAPSHOT with their own CLI; only if $PROX_DIR is set, the worker-side episode
  function is wrapped: ProxTracker wraps env.reset/env.step on the env instance the evaluator created, the ORIGINAL episode
  function runs unchanged, one side file per episode -> $PROX_DIR/<seed>.json (baseline: also `arm_proximity` in
  episodes_detail).
- Smoke tests (dev seeds 10-17 only, outputs in the session scratchpad, not results/): teacher sort nominal+hard 8+8 eps,
  rule_based sort nominal seeds 10-11, bc_dagger sort hard seeds 10-13: per-episode success AND step counts identical
  with and without the hooks (e.g. student 600/600/358/600 both; baseline 390/401 both; teacher avg 129.25/133.25 both).
- Driver `run_cells.sh <group>`: one cell at a time, 6 env workers, MUJOCO_EGL_DEVICE_ID = GPU with most free memory,
  exactly-once markers `markers/<method>_<task>_<cond>.{started,done}` (a started-not-done cell is never re-run automatically).
  Outputs: results/confirm_teacher.json (method privileged_expert), results/confirm_baseline_<method>_<task>_<cond>.json
  (eval_baseline writes one dict per file), results/confirm_{lift,stack,sort}.json (students, appended list),
  results/confirm_ablation.json (optional), side files exp/confirm_eval/prox/<method>_sort_<cond>/<seed>.json.

### 20:48 UTC — launched `run_cells.sh teacher baselines` (log logs/driver_A.log); machine idle (load ~5), GPU0 32 GB free

### 20:48-20:49 UTC — TEACHER (privileged_expert = teacher v1, so101sim.tools.eval_expert from the snapshot, render=False, 6 procs)
`PROX_DIR=.../prox/privileged_expert_sort python exp/confirm_eval/tools/run_teacher.py --seeds 100100 100200 --tasks lift stack sort
 --conds nominal real_perturb hard_perturb --procs 6 --out results/confirm_teacher.json` (once; 47.5 s)
| task | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| lift | 100/100 (43.34 steps) | 100/100 (43.66) | 100/100 (44.66) |
| stack | 100/100 (74.12) | 100/100 (74.77) | 100/100 (75.97) |
| sort | 100/100 (148.80) | 100/100 (149.60) | 100/100 (153.66) |
Sort proximity (teacher): nominal 5 episodes with interpenetration (100106, 100124, 100150, 100167, 100199; 7-23 steps
each, all short "concurrent" episodes ~81-87 steps) + 6 near misses < 1 cm -> collision-adjusted 89/100 (nominal).
Sort layouts of the confirmatory seeds (initial state only, render=False, no policy): 7 "concurrent" layouts
(green >= 8 cm left of red, where the teacher/baselines move both arms at once): 100106, 100111, 100124, 100131,
100150, 100167, 100199 (`sort_concurrent_layouts.json`; round-1 test seeds also had 7).

### 20:49 UTC — BASELINES started (rule_based / rule_based_front x sort, stack, lift x 3 conditions, 480x640, 6 workers)
`PROX_DIR=<sort only> python exp/confirm_eval/tools/run_baseline.py --method M --task T --condition C --seeds 100100:100200
 --workers 6 --out results/confirm_baseline_M_T_C.json` (Params() / {"use_wrist": false, "wrist_place_refine": false}
 via eval_baseline's METHODS table, exactly as round 1).
- 20:49-20:50 rule_based sort nominal: 100/100 (70 s). 20:50-20:53 real_perturb: 96/100 (187 s; 2 misplaced_green,
  2 not_settled_or_timeout). 20:53-20:57 hard_perturb: 77/100 (223 s; 13 misplaced_green, 3 missed both, 3 missed green,
  3 timeout, 1 misplaced red). Proximity side files cross-checked against episodes_detail (success + steps per seed).
- 20:57-20:58 rule_based_front sort nominal: 100/100 (50 s). 20:58-21:01 real_perturb: 80/100 (210 s).
  21:01-21:06 hard_perturb: 21/100 (267 s; mostly missed grasps).
- 21:06 note: the SHARED tree changed after my snapshot (20:43): learn/{collect,dagger,evaluate}.py at 20:47:33,
  so101sim/expert.py at 20:53:11, so101sim/tools/eval_expert.py (teacher v2, additive: new `variant`/`expert_variant`
  options, default v1 unchanged per diff). None of my confirmatory runs use the shared tree (all run from code_r1).
- 21:06-21:13 stack: rule_based nominal 100/100 (19 s), real 99/100 (76 s), hard 91/100 (85 s);
  rule_based_front nominal 100/100 (14 s), real 66/100 (86 s), hard 17/100 (114 s). (Machine much less loaded than in
  round 1, hence shorter wall times; outcomes do not depend on speed: deterministic per seed.)
- 21:13-21:16 lift: rule_based nominal 100/100 (8 s), real 100/100 (35 s), hard 99/100 (38 s);
  rule_based_front nominal 100/100 (7 s), real 87/100 (45 s), hard 41/100 (72 s).
- 21:16 ALL 18 baseline cells + teacher done, no failed/errored cell (driver_A.log). Each cell run exactly once.

### 21:16 UTC — STUDENTS started (chain_B.sh -> run_cells.sh students_sort students_stack students_lift abl_lift abl_stack)
`[PROX_DIR=<sort only>] python exp/confirm_eval/tools/run_learned.py --policy learned --ckpt <abs ckpt> --task T --condition C
 --seed-start 100100 --num-episodes 100 --num-workers 6 --out-json results/confirm_<task|ablation>.json --method M --notes ...
 [--n-exec 1 for lift bc_dagger/_seed1/_seed2]` (CPU inference, 1 torch thread per worker = learn.evaluate default).
- 21:16-21:26 SORT students (each cell once, 22-61 s wall, proximity side files cross-checked: all ok):
  bc_dagger 87 / 86 / 48 (nominal / real / hard); bc_dagger_seed1 95 / 95 / 50; bc_dagger_seed2 89 / 83 / 38;
  bc_dagger_explore 94 / 90 / 46; bc 83 / 65 / 37.  (round-1 test: 86/77/25, 92/91/40, 90/81/31, 91/88/49, 82/65/31)
  Note bc_dagger hard +23 points vs round 1 (25 -> 48) on a different seed set; the other students moved -3..+10.
- 21:26-21:30 STACK students: bc_dagger 97 / 92 / 69; bc_dagger_seed1 98 / 94 / 67; bc_dagger_seed2 98 / 92 / 69;
  bc_dagger_explore 99 / 96 / 77; bc 66 / 43 / 18.  (round-1: 100/90/74, 99/97/67, 100/93/58, 98/95/81, 53/44/21)
- 21:30-21:33 LIFT students: bc_dagger (n_exec 1) 100 / 100 / 79; bc_dagger_seed1 (n_exec 1) 100 / 98 / 76;
  bc_dagger_seed2 (n_exec 1) 100 / 100 / 83; bc_dagger_explore (n_exec 2) 100 / 98 / 89; bc (n_exec 2) 94 / 89 / 74.
  (round-1: 100/100/75, 100/99/75, 100/99/89, 100/97/91, 95/89/64)
- 21:33 all 45 primary student cells done, none failed/errored; optional ablations (abl_lift, abl_stack) started.
- 21:33-21:38 OPTIONAL ablations (lift, stack; n_exec 2, once each): abl_full_ref lift 100/99/93, stack 99/95/60;
  abl_no_wrist lift 93/69/29, stack 79/41/15; abl_bc_equal_data lift 100/100/92, stack 94/93/60.
- 21:38 chain B ALL_DONE: 45 student + 18 ablation cells, none failed/errored.

### 21:39-21:42 UTC — checks
- Hook equivalence re-checked on dev seeds (not confirmatory): bc_dagger sort hard_perturb seeds 40100-40129 (30 eps,
  6 workers) and rule_based sort hard_perturb 40100-40111 (12 eps): per-episode (seed, success, steps) identical with
  and without PROX_DIR (30/30 and 12/12; chaotic step counts such as 278/283/349/384 reproduced exactly).
- Integrity of all 90 confirmatory records (results/confirm_*.json): seeds [100100,100199], per-episode seeds exactly
  100100-100199, successes/rates/avg steps recompute, 0 errored episodes, no duplicate (method,task,condition);
  students: policy learned, device cpu, 96x128, n_exec 1 exactly for lift bc_dagger/_seed1/_seed2, else ckpt default 2;
  baselines: params == FROZEN_PARAMS.txt (+ front-only overrides).
- report/make_figures.py aggregate() (read-only call): with test_seeds 100000-100099 nothing changes (confirm records are
  "non_test"; confirm_sort_collisions.json skipped: no seeds field); with test_seeds [100100,100199]: 90 cells, 0
  duplicates, 0 unmatched methods (privileged_expert -> teacher row).

### RESULTS — confirmatory seeds 100100-100199 (k/100, avg steps of successes; [round-1 test k/100 on 100000-100099])
**lift** — confirmatory k/100 (avg steps of successes) [round-1 test k/100]

| method | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| privileged_expert | 100/100 (43.3) [100] | 100/100 (43.7) [100] | 100/100 (44.7) [100] |
| rule_based | 100/100 (112.0) [100] | 100/100 (114.3) [100] | 99/100 (118.6) [99] |
| rule_based_front | 100/100 (103.3) [100] | 87/100 (124.6) [90] | 41/100 (131.5) [46] |
| bc | 94/100 (47.2) [95] | 89/100 (50.0) [89] | 74/100 (87.2) [64] |
| bc_dagger | 100/100 (42.8) [100] | 100/100 (44.0) [100] | 79/100 (84.3) [75] |
| bc_dagger_seed1 | 100/100 (43.5) [100] | 98/100 (44.6) [99] | 76/100 (88.4) [75] |
| bc_dagger_seed2 | 100/100 (43.4) [100] | 100/100 (47.0) [99] | 83/100 (83.1) [89] |
| bc_dagger_explore | 100/100 (43.9) [100] | 98/100 (45.5) [97] | 89/100 (82.0) [91] |
| abl_full_ref | 100/100 (43.1) [99] | 99/100 (46.2) [100] | 93/100 (78.9) [91] |
| abl_no_wrist | 93/100 (52.2) [93] | 69/100 (75.6) [56] | 29/100 (114.9) [25] |
| abl_bc_equal_data | 100/100 (43.3) [100] | 100/100 (44.5) [99] | 92/100 (74.1) [95] |
| *mean of bc_dagger + seed1 + seed2* | 100.0 [100.0] | 99.3 [99.3] | 79.3 [79.7] |

**stack** — confirmatory k/100 (avg steps of successes) [round-1 test k/100]

| method | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| privileged_expert | 100/100 (74.1) [100] | 100/100 (74.8) [100] | 100/100 (76.0) [100] |
| rule_based | 100/100 (226.0) [100] | 99/100 (233.9) [100] | 91/100 (249.5) [90] |
| rule_based_front | 100/100 (176.6) [100] | 66/100 (207.1) [73] | 17/100 (223.5) [19] |
| bc | 66/100 (96.8) [53] | 43/100 (109.4) [44] | 18/100 (150.8) [21] |
| bc_dagger | 97/100 (76.9) [100] | 92/100 (84.3) [90] | 69/100 (138.8) [74] |
| bc_dagger_seed1 | 98/100 (78.7) [99] | 94/100 (82.1) [97] | 67/100 (134.6) [67] |
| bc_dagger_seed2 | 98/100 (80.0) [100] | 92/100 (81.3) [93] | 69/100 (145.1) [58] |
| bc_dagger_explore | 99/100 (78.0) [98] | 96/100 (80.9) [95] | 77/100 (140.2) [81] |
| abl_full_ref | 99/100 (81.9) [97] | 95/100 (86.4) [91] | 60/100 (143.6) [62] |
| abl_no_wrist | 79/100 (90.4) [81] | 41/100 (121.7) [33] | 15/100 (231.2) [13] |
| abl_bc_equal_data | 94/100 (81.9) [92] | 93/100 (80.1) [89] | 60/100 (132.2) [59] |
| *mean of bc_dagger + seed1 + seed2* | 97.7 [99.7] | 92.7 [93.3] | 68.3 [66.3] |

**sort** — confirmatory k/100 (avg steps of successes) [round-1 test k/100]

| method | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| privileged_expert | 100/100 (148.8) [100] | 100/100 (149.6) [100] | 100/100 (153.7) [100] |
| rule_based | 100/100 (352.1) [100] | 96/100 (360.7) [98] | 77/100 (394.4) [75] |
| rule_based_front | 100/100 (349.2) [100] | 80/100 (385.6) [79] | 21/100 (418.0) [27] |
| bc | 83/100 (182.0) [82] | 65/100 (178.3) [65] | 37/100 (299.6) [31] |
| bc_dagger | 87/100 (184.1) [86] | 86/100 (197.3) [77] | 48/100 (337.4) [25] |
| bc_dagger_seed1 | 95/100 (187.3) [92] | 95/100 (189.6) [91] | 50/100 (367.2) [40] |
| bc_dagger_seed2 | 89/100 (192.2) [90] | 83/100 (190.5) [81] | 38/100 (348.1) [31] |
| bc_dagger_explore | 94/100 (186.4) [91] | 90/100 (189.4) [88] | 46/100 (356.1) [49] |
| *mean of bc_dagger + seed1 + seed2* | 90.3 [89.3] | 88.0 [83.0] | 45.3 [32.0] |

**Paired exact McNemar tests on the confirmatory seeds (student vs baseline; A-only/B-only, p)**

| task | condition | student | k | vs rule_based | vs rule_based_front |
|---|---|---|---|---|---|
| lift | nominal | bc | 94 | 94 vs 100 (0/6, p=0.031) | 94 vs 100 (0/6, p=0.031) |
| lift | nominal | bc_dagger | 100 | 100 vs 100 (0/0, p=1) | 100 vs 100 (0/0, p=1) |
| lift | nominal | bc_dagger_seed1 | 100 | 100 vs 100 (0/0, p=1) | 100 vs 100 (0/0, p=1) |
| lift | nominal | bc_dagger_seed2 | 100 | 100 vs 100 (0/0, p=1) | 100 vs 100 (0/0, p=1) |
| lift | nominal | bc_dagger_explore | 100 | 100 vs 100 (0/0, p=1) | 100 vs 100 (0/0, p=1) |
| lift | real_perturb | bc | 89 | 89 vs 100 (0/11, p=0.00098) | 89 vs 87 (12/10, p=0.83) |
| lift | real_perturb | bc_dagger | 100 | 100 vs 100 (0/0, p=1) | 100 vs 87 (13/0, p=0.00024) |
| lift | real_perturb | bc_dagger_seed1 | 98 | 98 vs 100 (0/2, p=0.5) | 98 vs 87 (13/2, p=0.0074) |
| lift | real_perturb | bc_dagger_seed2 | 100 | 100 vs 100 (0/0, p=1) | 100 vs 87 (13/0, p=0.00024) |
| lift | real_perturb | bc_dagger_explore | 98 | 98 vs 100 (0/2, p=0.5) | 98 vs 87 (13/2, p=0.0074) |
| lift | hard_perturb | bc | 74 | 74 vs 99 (1/26, p=4.2e-07) | 74 vs 41 (43/10, p=5.6e-06) |
| lift | hard_perturb | bc_dagger | 79 | 79 vs 99 (1/21, p=1.1e-05) | 79 vs 41 (45/7, p=7e-08) |
| lift | hard_perturb | bc_dagger_seed1 | 76 | 76 vs 99 (1/24, p=1.5e-06) | 76 vs 41 (43/8, p=6.9e-07) |
| lift | hard_perturb | bc_dagger_seed2 | 83 | 83 vs 99 (1/17, p=0.00014) | 83 vs 41 (45/3, p=1.3e-10) |
| lift | hard_perturb | bc_dagger_explore | 89 | 89 vs 99 (1/11, p=0.0063) | 89 vs 41 (52/4, p=1.1e-11) |
| stack | nominal | bc | 66 | 66 vs 100 (0/34, p=1.2e-10) | 66 vs 100 (0/34, p=1.2e-10) |
| stack | nominal | bc_dagger | 97 | 97 vs 100 (0/3, p=0.25) | 97 vs 100 (0/3, p=0.25) |
| stack | nominal | bc_dagger_seed1 | 98 | 98 vs 100 (0/2, p=0.5) | 98 vs 100 (0/2, p=0.5) |
| stack | nominal | bc_dagger_seed2 | 98 | 98 vs 100 (0/2, p=0.5) | 98 vs 100 (0/2, p=0.5) |
| stack | nominal | bc_dagger_explore | 99 | 99 vs 100 (0/1, p=1) | 99 vs 100 (0/1, p=1) |
| stack | real_perturb | bc | 43 | 43 vs 99 (0/56, p=2.8e-17) | 43 vs 66 (17/40, p=0.0032) |
| stack | real_perturb | bc_dagger | 92 | 92 vs 99 (1/8, p=0.039) | 92 vs 66 (30/4, p=6.2e-06) |
| stack | real_perturb | bc_dagger_seed1 | 94 | 94 vs 99 (1/6, p=0.12) | 94 vs 66 (31/3, p=7.7e-07) |
| stack | real_perturb | bc_dagger_seed2 | 92 | 92 vs 99 (1/8, p=0.039) | 92 vs 66 (29/3, p=2.6e-06) |
| stack | real_perturb | bc_dagger_explore | 96 | 96 vs 99 (1/4, p=0.38) | 96 vs 66 (32/2, p=6.9e-08) |
| stack | hard_perturb | bc | 18 | 18 vs 91 (1/74, p=4e-21) | 18 vs 17 (16/15, p=1) |
| stack | hard_perturb | bc_dagger | 69 | 69 vs 91 (7/29, p=0.00031) | 69 vs 17 (57/5, p=3.1e-12) |
| stack | hard_perturb | bc_dagger_seed1 | 67 | 67 vs 91 (5/29, p=3.9e-05) | 67 vs 17 (55/5, p=1e-11) |
| stack | hard_perturb | bc_dagger_seed2 | 69 | 69 vs 91 (7/29, p=0.00031) | 69 vs 17 (59/7, p=2.4e-11) |
| stack | hard_perturb | bc_dagger_explore | 77 | 77 vs 91 (6/20, p=0.0094) | 77 vs 17 (65/5, p=2.2e-14) |
| sort | nominal | bc | 83 | 83 vs 100 (0/17, p=1.5e-05) | 83 vs 100 (0/17, p=1.5e-05) |
| sort | nominal | bc_dagger | 87 | 87 vs 100 (0/13, p=0.00024) | 87 vs 100 (0/13, p=0.00024) |
| sort | nominal | bc_dagger_seed1 | 95 | 95 vs 100 (0/5, p=0.062) | 95 vs 100 (0/5, p=0.062) |
| sort | nominal | bc_dagger_seed2 | 89 | 89 vs 100 (0/11, p=0.00098) | 89 vs 100 (0/11, p=0.00098) |
| sort | nominal | bc_dagger_explore | 94 | 94 vs 100 (0/6, p=0.031) | 94 vs 100 (0/6, p=0.031) |
| sort | real_perturb | bc | 65 | 65 vs 96 (0/31, p=9.3e-10) | 65 vs 80 (13/28, p=0.028) |
| sort | real_perturb | bc_dagger | 86 | 86 vs 96 (2/12, p=0.013) | 86 vs 80 (18/12, p=0.36) |
| sort | real_perturb | bc_dagger_seed1 | 95 | 95 vs 96 (4/5, p=1) | 95 vs 80 (20/5, p=0.0041) |
| sort | real_perturb | bc_dagger_seed2 | 83 | 83 vs 96 (3/16, p=0.0044) | 83 vs 80 (17/14, p=0.72) |
| sort | real_perturb | bc_dagger_explore | 90 | 90 vs 96 (3/9, p=0.15) | 90 vs 80 (18/8, p=0.076) |
| sort | hard_perturb | bc | 37 | 37 vs 77 (8/48, p=4.7e-08) | 37 vs 21 (28/12, p=0.017) |
| sort | hard_perturb | bc_dagger | 48 | 48 vs 77 (9/38, p=2.5e-05) | 48 vs 21 (39/12, p=0.0002) |
| sort | hard_perturb | bc_dagger_seed1 | 50 | 50 vs 77 (11/38, p=0.00014) | 50 vs 21 (37/8, p=1.5e-05) |
| sort | hard_perturb | bc_dagger_seed2 | 38 | 38 vs 77 (6/45, p=1.8e-08) | 38 vs 21 (31/14, p=0.016) |
| sort | hard_perturb | bc_dagger_explore | 46 | 46 vs 77 (9/40, p=9.3e-06) | 46 vs 21 (37/12, p=0.00047) |

### SORT arm-arm proximity and collision-adjusted success (results/confirm_sort_collisions.json; tools/collisions.py)
Adjusted = raw success AND the two arms never closer than 1 cm (mesh surfaces; includes every interpenetration step).
"interpen." = episodes with >= 1 step of mesh-surface distance < 1.5 mm; "box overlap" = primitive collision boxes overlap.
All 24 cells: 100 side files each, success and step count identical to the official record for every seed.
| method | condition | raw k/100 | collision-adjusted k/100 | eps interpen. | eps < 1 cm | eps box overlap | min dist (cm) | removed seeds | crosscheck |
|---|---|---|---|---|---|---|---|---|---|
| privileged_expert | nominal | 100 | 89 | 5 | 11 | 0 | 0.00 | [100106, 100107, 100111, 100112, 100124, 100131, 100147, 100150, 100155, 100167, 100199] | ok |
| privileged_expert | real_perturb | 100 | 90 | 5 | 10 | 0 | 0.00 | [100106, 100107, 100112, 100124, 100131, 100147, 100150, 100155, 100167, 100199] | ok |
| privileged_expert | hard_perturb | 100 | 89 | 7 | 11 | 0 | 0.00 | [100106, 100107, 100111, 100112, 100124, 100131, 100147, 100150, 100155, 100167, 100199] | ok |
| rule_based | nominal | 100 | 91 | 7 | 9 | 2 | 0.00 | [100105, 100106, 100111, 100124, 100131, 100147, 100150, 100167, 100199] | ok |
| rule_based | real_perturb | 96 | 88 | 6 | 8 | 0 | 0.00 | [100106, 100111, 100124, 100131, 100150, 100167, 100173, 100199] | ok |
| rule_based | hard_perturb | 77 | 70 | 10 | 13 | 4 | 0.00 | [100111, 100115, 100124, 100131, 100162, 100167, 100199] | ok |
| rule_based_front | nominal | 100 | 89 | 7 | 11 | 0 | 0.00 | [100105, 100106, 100111, 100112, 100124, 100131, 100147, 100150, 100155, 100167, 100199] | ok |
| rule_based_front | real_perturb | 80 | 73 | 6 | 9 | 0 | 0.00 | [100106, 100111, 100112, 100124, 100150, 100155, 100173] | ok |
| rule_based_front | hard_perturb | 21 | 20 | 8 | 8 | 2 | 0.00 | [100155] | ok |
| bc | nominal | 83 | 80 | 1 | 5 | 0 | 0.00 | [100112, 100126, 100147] | ok |
| bc | real_perturb | 65 | 63 | 1 | 4 | 0 | 0.02 | [100152, 100161] | ok |
| bc | hard_perturb | 37 | 31 | 4 | 8 | 1 | 0.00 | [100112, 100126, 100145, 100155, 100161, 100173] | ok |
| bc_dagger | nominal | 87 | 86 | 0 | 1 | 0 | 0.82 | [100112] | ok |
| bc_dagger | real_perturb | 86 | 84 | 1 | 3 | 0 | 0.13 | [100155, 100173] | ok |
| bc_dagger | hard_perturb | 48 | 44 | 3 | 4 | 1 | 0.00 | [100106, 100144, 100145, 100147] | ok |
| bc_dagger_seed1 | nominal | 95 | 93 | 0 | 2 | 0 | 0.84 | [100155, 100173] | ok |
| bc_dagger_seed1 | real_perturb | 95 | 93 | 1 | 3 | 0 | 0.00 | [100147, 100155] | ok |
| bc_dagger_seed1 | hard_perturb | 50 | 49 | 0 | 1 | 0 | 0.29 | [100130] | ok |
| bc_dagger_seed2 | nominal | 89 | 87 | 0 | 2 | 0 | 0.45 | [100112, 100147] | ok |
| bc_dagger_seed2 | real_perturb | 83 | 80 | 0 | 3 | 0 | 0.26 | [100112, 100147, 100155] | ok |
| bc_dagger_seed2 | hard_perturb | 38 | 35 | 5 | 6 | 0 | 0.00 | [100142, 100144, 100147] | ok |
| bc_dagger_explore | nominal | 94 | 91 | 0 | 3 | 0 | 0.68 | [100112, 100147, 100173] | ok |
| bc_dagger_explore | real_perturb | 90 | 87 | 1 | 3 | 0 | 0.01 | [100112, 100147, 100173] | ok |
| bc_dagger_explore | hard_perturb | 46 | 46 | 1 | 2 | 0 | 0.00 | [] | ok |
Collision-adjusted paired tests (exact McNemar, adjusted outcomes): sort nominal bc_dagger 86 vs rule_based 91 (p=0.38),
seed1 93 vs 91 (0.8), seed2 87 vs 91 (0.48), explore 91 vs 91 (1.0), bc 80 vs 91 (0.035); real: bc_dagger 84 vs 88 (0.5),
seed1 93 vs 88 (0.3), seed2 80 vs 88 (0.15), explore 87 vs 88 (1.0); hard: bc_dagger 44 vs 70 (2e-4), seed1 49 vs 70
(0.005), seed2 35 vs 70 (4e-7), explore 46 vs 70 (9e-4). vs rule_based_front adjusted: nominal all n.s.; real seed1
93 vs 73 (3e-4), explore 87 vs 73 (0.02), bc_dagger 84 vs 73 (0.07); hard all DAgger students better (p <= 0.032),
bc 31 vs 20 (0.10).
Where the close calls happen: teacher/baselines interpenetrate in the concurrent layouts (100106, 100124, 100150,
100167, 100199, ...); the students sequence the arms there in most cases, but every method (students included) has
near misses (0.3-0.99 cm, gripper vs gripper/wrist) in a few non-concurrent layouts (100112, 100147, 100155, 100173),
and under hard_perturb several student successes pass through the other arm (e.g. bc_dagger 100106/100144/100145,
32-53 steps; seed2 100142/100144).
Interpenetration-only adjustment (the round-1 fairness audit's weaker definition, added as field
`interpenetration_only_adjusted_successes`): teacher 95/95/93, rule_based 93/90/72, rule_based_front 93/76/20,
bc 83/65/34, bc_dagger 87/86/45, bc_dagger_seed1 95/95/50, bc_dagger_seed2 89/83/36, bc_dagger_explore 94/89/46
(nominal/real/hard). The coordinator's definition (< 1 cm also = failure) is the `collision_adjusted_successes` column above.

### Deviations from the round-1 test settings (all outcome-neutral by construction or by check)
1. Code: byte-identical snapshot of the round-1 code (exp/confirm_eval/code_r1) instead of the shared tree, because
   round-2 agents changed learn/{collect,dagger,evaluate}.py, so101sim/expert.py, so101sim/tools/eval_expert.py at
   20:47-20:53 (additive teacher-v2 options) while these evals ran.
2. Students: `--out-json results/confirm_<task|ablation>.json` instead of `--name` (same writer; `--name` would write into
   the snapshot); absolute ckpt paths (train_info.ckpt absolute); 6 env workers in every cell (round 1: 2-6);
   MUJOCO_EGL_DEVICE_ID = GPU with most free memory at launch (always GPU 0). AUDIT_repro showed neither worker count
   nor rendering GPU changes any outcome; inference stayed CPU with 1 torch thread per worker (the setting that matters).
3. Baselines: `--out results/confirm_baseline_<method>_<task>_<cond>.json` (the default name would overwrite round-1
   files); sort cells carry an extra `arm_proximity` dict per episode in episodes_detail; eval_baseline's fixed notes text
   is unchanged (the seeds field [100100,100199] and the file name identify the confirmatory run).
4. Teacher: eval_expert `--procs 6` (round-1 default 8); output results/confirm_teacher.json (method privileged_expert).
5. Sort: evaluator-side proximity hooks in every sort cell (outcome-neutral: identical outcomes on 30+12+16+4+2 dev
   episodes with/without hooks; read-only on a separate MjData).
6. Much lower machine load than in round 1 -> shorter wall times (episodes are deterministic per seed; no effect).

### Files
- results/confirm_teacher.json (9 records), results/confirm_baseline_{rule_based,rule_based_front}_{lift,stack,sort}_{nominal,
  real_perturb,hard_perturb}.json (18 files, one record each), results/confirm_{lift,stack,sort}.json (15 records each:
  bc, bc_dagger, bc_dagger_seed1, bc_dagger_seed2, bc_dagger_explore x 3 conditions), results/confirm_ablation.json
  (18 records: abl_full_ref, abl_no_wrist, abl_bc_equal_data x lift/stack x 3), results/confirm_sort_collisions.json.
- exp/confirm_eval/: run_cells.sh, chain_B.sh, tools/{armprox,prox_hooks,run_learned,run_baseline,run_teacher,collisions,
  summary}.py, code_r1/ (snapshot), code_hashes_*.txt, ckpt_hashes.txt, markers/ (exactly-once), logs/ (one log per cell +
  driver_A/B.log), prox/ (per-episode proximity side files, 2400 small json), sort_concurrent_layouts.json.
- Regenerate tables: `.venv/bin/python exp/confirm_eval/tools/summary.py` and `.venv/bin/python exp/confirm_eval/tools/collisions.py`.

### Caveats
- One evaluation per cell (100 episodes): binomial SE ~4-5 points near 0.8; student rollouts are numerically chaotic
  (AUDIT_repro: CPU/1-thread inference reproduces exactly, other numerics flip up to ~11/100 sort episodes).
  Round-1 vs confirmatory differences of the same frozen model (e.g. bc_dagger sort hard 25 -> 48, seed2 stack hard
  58 -> 69, bc stack nominal 53 -> 66) are seed-set + chaos variance; the 3-seed student means moved by <= 2 points
  except sort real (+5.0) and sort hard (+13.3).
- Proximity uses the decimated visual link meshes; surface sampling resolution ~1 mm; "interpenetration" (< 1.5 mm)
  includes touching at that resolution; distances above 2 cm are convex-hull lower bounds.
- Unlike the round-1 audit's 30-seed sample, the students DO come within 1 cm of the other arm on these seeds (1-8
  episodes per cell) and interpenetrate in up to 5 episodes per cell (mostly under hard_perturb).
