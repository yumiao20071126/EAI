# teacher_v2 — round 2 (agent teacher_v2), running log

All times UTC, 2026-12-01. Python `/home/qhhu/yushi/proj/.venv/bin/python`, run from `/home/qhhu/yushi/proj`,
`MUJOCO_GL=egl`. Budget: <= 6 env worker processes + <= 8 torch threads in total. Training seeds 45000–49999 only;
validation 50000–50199 only for information/design; no test seeds; hard_perturb never used for design.

## 20:39 setup
* Read SPEC (incl. Round 2 pre-registration), so101sim/learn/baseline READMEs, audits, exp_sort NOTES §10 (deadlock
  diagnosis: jaws rest on the cube top with misaligned closing axis; expert label = `backoff` + max-rate wrist roll; the
  student predicts the right roll sign only ~65 %).
* Backup of the UNMODIFIED expert: `exp/teacher_v2/expert_v1_orig.py`; md5 of the original files in `orig_md5.txt`
  (expert.py dc44577e…, collect.py cd108dd6…, dagger.py a1e96e6c…, evaluate.py d4299ed6…, eval_expert.py 13db843b…).

## 20:43–20:45 recorded round-1 student rollouts on VAL seeds (executed actions only, for offline replay)
`scripts/record_student.py` (same semantics as learn.evaluate, CPU 1 thread, n_exec = ckpt default 2):
| student ckpt | task / condition | seeds | success | failed seeds |
|---|---|---|---|---|
| exp/exp_stack/main/ckpt/iter6/ckpt_last.pt | stack / real_perturb | 50000–50079 | 75/80 | 50017, 50021, 50024, 50051, 50058 |
| same | stack / nominal | 50000–50059 | 60/60 | – |
| exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt | sort / real_perturb | 50000–50059 | 50/60 | 50001, 50010, 50013, 50015, 50016, 50017, 50022, 50029, 50041, 50055 |
Stored in `rollouts/<name>/ep_<seed>.npz` (actions, success).

## 20:45 teacher v2 implemented (so101sim/expert.py, additive)
* `ExpertV2(Expert)` overrides only `_choose_yaw` (+ a memoized pure option table `_yaw_options_v2`);
  `make_expert(task, variant="v1"|"v2")`, default "v1" returns the untouched `Expert`.
* Design: each directed face-aligned option k (closing yaw = cube_yaw + k·π/2) is mapped to the wrist roll that realizes
  it at the grasp pose (closing yaw at neutral roll 0 from the roll-0 IK grasp pose, sign of d yaw/d roll by FK);
  rank = (infeasible [grasp+pre-grasp IK error ≥ 3 mm or target roll outside limits−0.05], other-cube clearance < 3.8 cm,
  −clearance, |target roll| + 3·tilt·|sin(yaw − radial)|). Table computed at the centre of the cube-pose bin
  (3 mm / 0.02 rad) → pure function of the quantized cube pose. Only robot-state dependence: hysteresis when the cube
  is between the jaws and the gripper is already aligned (< 0.15 rad) with a feasible, fully clear option whose cost is
  within 0.10 rad of the best → keep it.

## 20:46–20:47 verification
* `scripts/verify_v1_identical.py --seeds 0 4` (lift/stack/sort × nominal/real/hard × seeds 0–3, render=False):
  default `make_expert(task)` and `make_expert(task, variant="v1")` vs the unmodified expert: every action, q_true and
  cube pose identical along the whole episode: **36/36 identical** (logs/verify_v1_identical.log).
* Teacher v2 on dev seeds 0–199 (`python -m so101sim.tools.eval_expert --seeds 0 200 --variant v2 --procs 4
  --out results/teacher_v2_dev.json`, render=False), 66.9 s:
  lift nominal 200/200 (43.5 steps), lift real 200/200 (43.8), stack nominal 200/200 (74.3), stack real 200/200 (74.5),
  sort nominal 200/200 (150.2), sort real 200/200 (150.7).
* Plumbing (additive, default v1): `--expert-variant v2` in learn.collect / learn.dagger (demos AND relabeling) /
  learn.evaluate (`--policy expert`); `--variant v2` in so101sim.tools.eval_expert. Smoke test: 2 DART stack demos
  with v2 (2/2) and `learn.evaluate --policy expert --expert-variant v2` 3/3.

## 20:48 learnability A/B launched (stack)
`scripts/run_ab_stack.sh v1|v2` (two runs in parallel, 2 env workers + 4 torch threads each):
```
python -m learn.dagger --task stack --out-dir exp/teacher_v2/ab_stack_$V --expert-variant $V \
  --n-demos 150 --demo-seed-start 45000 --iterations 2 --rollouts-per-iter 150 --beta0 0 \
  --dagger-seed-base 45000 --num-workers 2 --train.num-threads 4 --train.device auto \
  --train.epochs 20 --train.max-steps 4000 --epochs-per-iter 6 --iter-max-steps 2000 \
  --val-episodes 100 --results-name teacher_v2_ab_stack_$V
```
(demo seeds 45000–45149, DAgger seeds 46000–46149 / 47000–47149, identical for v1 and v2; val 50000–50099.)

## 20:50–20:52 deadlock inspection + flip metric (stack students, v1 vs v2)
`scripts/flip_metric.py --rollouts rollouts/stack_iter6_real rollouts/stack_iter6_nom --stride 2 --procs 2
 --out flip_v2a_stack.json` (140 episodes replayed with render=False, 0 replay mismatches; perturbations of the robot's
own joints only: wrist roll ±1°, ±2°, plus 2 random U(±2°) draws on pan/lift/elbow/wrist_flex; counted over states in
the grasp-seeking branch):
| states | n | v1 yaw flip | v2 yaw flip | v1 roll-sign flip | v2 roll-sign flip | v1 dz flip | v2 dz flip |
|---|---|---|---|---|---|---|---|
| all visited | 3941 | 0.107 | 0.002 | 0.105 | 0.009 | 0.101 | 0.077 |
| deadlock (failed eps, last 200 steps) | 400 | 0.152 | 0.000 | 0.152 | 0.000 | 0.000 | 0.000 |
| successful eps | 3112 | 0.077 | 0.002 | 0.074 | 0.012 | 0.128 | 0.098 |
Deadlock phases (v1 = v2): approach 297, backoff 103 — the student alternates between "jaws on the cube" (backoff) and
"just above, misaligned" (approach). Trace of seed 50024 (real): label = backoff with |d roll| = 0.1 rad (max rate) but
only dz = +0.5 mm/step: the uniform joint-step scaling (<= 0.1 rad) lets the big roll correction swallow the back-off
translation, so the corrective label is "roll while pressing on the cube"; v1 and v2 there pick OPPOSITE directed yaws
(v1 −2.06 rad = nearest to the current gripper yaw, v2 +1.08 rad = nearest to neutral roll).
→ added variant **v2r** = v2 + rotation-free recovery (backoff / reopen translate only, roll held; re-orientation only
in `approach`). The running A/B arm "v2" is the yaw-only version (ExpertV2 class unchanged since 20:45).

## 20:55 A/B iteration 0 (BC on 150 DART demos, 4000 steps, GPU) — val 50000–50099
| arm | DART demo success | nominal | real_perturb |
|---|---|---|---|
| v1 | 0.91 | 33/100 | 20/100 |
| v2 (yaw only) | 0.90 | 35/100 | 16/100 |

## 20:56 v2r teacher success, dev seeds 0–199 (`eval_expert --variant v2r --procs 2`, exp/teacher_v2/teacher_v2r_dev.json)
lift nominal 200/200 (45.7 steps), lift real 200/200 (46.0), stack nominal 200/200 (76.6), stack real 200/200 (77.0),
sort nominal 200/200 (153.2), sort real 200/200 (153.8). (≈ 2–3 steps slower than v2: rotation deferred to approach.)
20:56 pre-collected the v2r arm's iteration-0 demos with the identical CollectConfig that learn.dagger uses
(`learn.collect --task stack --out-dir exp/teacher_v2/ab_stack_v2r/data/iter0 --seed-start 45000 --num-episodes 150
 --actor dart --perturb mix --expert-variant v2r --num-workers 2`); the v2r dagger run (same script, V=v2r) is started
once the v1/v2 arms have finished training (thread budget), it skips the existing episodes.

**Decision rule, written before any iteration-2 result:** primary metric = last-iteration (iter 2) val success summed
over nominal + real_perturb (200 episodes, seeds 50000–50099). A variant "helps" only if it beats v1 by more than ~10
(≈ 1.4 binomial s.e. of a 200-episode sum); the variant with the highest sum is carried into a second replicate
(fresh training seeds, same budget) against v1, and the recommendation uses both replicates.

## 21:03 A/B stack, replicate 1 — complete for v1 and v2 (val 50000–50099, 100 episodes per condition)
(`python exp/teacher_v2/scripts/ab_table.py`; records in results/teacher_v2_ab_stack_{v1,v2}.json, method
"dagger_iter<i>:ab_stack_<V>"; all trainings on cuda:0, 4000 / 2000 / 2000 optimizer steps)
| arm | iter | collected (teacher/student success) | train frames | val nominal | val real_perturb | sum /200 |
|---|---|---|---|---|---|---|
| v1 | 0 | 150 DART demos (0.91) | 15781 | 33 | 20 | 53 |
| v1 | 1 | 150 student rollouts (0.32) | 62783 | 56 | 36 | 92 |
| v1 | 2 | 150 student rollouts (0.45) | 103154 | **65** | **52** | **117** |
| v2 | 0 | 150 DART demos (0.90) | 14961 | 35 | 16 | 51 |
| v2 | 1 | 150 student rollouts (0.31) | 62690 | 73 | 30 | 103 |
| v2 | 2 | 150 student rollouts (0.52) | 99462 | **76** | **43** | **119** |
→ replicate 1: v2 − v1 = +2/200 at iteration 2 (nominal +11, real −9): within noise, NOT a win by the rule above.

Offline roll-direction learnability (`scripts/roll_learnability.py`: student ckpt of iteration i on the frames its own
rollouts visited in iteration i+1 = held out, labelled by its teacher; frames with |label wrist-roll step| ≥ 0.05 rad,
3000 frames each):
| arm | ckpt → data | sign agreement | near-zero preds (|pred| < 0.01) | median |pred| | label + fraction |
|---|---|---|---|---|---|
| v1 | iter0 → iter1 | 0.633 | 0.928 | 0.0025 | 0.424 |
| v2 | iter0 → iter1 | 0.529 | 0.900 | 0.0018 | 0.442 |
| v1 | iter1 → iter2 | 0.562 | 0.290 | 0.0186 | 0.576 |
| v2 | iter1 → iter2 | 0.491 | 0.556 | 0.0079 | 0.462 |
→ at this budget neither student predicts the roll direction (agreement ≈ the majority-class rate); v2 labels did NOT
make the roll direction easier to learn here. (Raw data of ab_stack_v1/v2 deleted at 21:05 after this analysis;
checkpoints, logs, collect_summary.json kept.)

## 21:03 v2r arm iteration 0: nominal 31/100, real 25/100 (sum 56; v1 53, v2 51). 21:03 started replicate 2 for v1
(`scripts/run_ab_stack_rep2.sh v1 4`: demos 45500–45649, DAgger 46500–46649 / 47500–47649, --train.seed 1).

## 21:05–21:12 extra teacher checks; a v2 defect found and fixed (21:12)
* Hard (INFORMATION ONLY, frozen design, dev seeds 0–199, render=False): v2 lift/stack/sort 200/200, 200/200, 200/200
  (45.0 / 76.5 / 154.6 steps); v2r 200/200 ×3 (47.2 / 78.4 / 157.7). (exp/teacher_v2/teacher_v2{,r}_dev_hard.json)
* v1 identity re-checked after adding v2r (expert.py md5 1ba88014…): 36/36 identical (seeds 4–7, all tasks × 3 conds).
* Reactive recovery check (so101sim/tests/test_reactive.py procedure, `scripts/reactive_variant.py`): v2 120/120;
  **v2r 118/120 (sort nominal 19/20, sort real 19/20)**. `scripts/reactive_debug.py v2r sort nominal` → seed 10: after
  the noisy prefix the wrist roll was −0.58 rad; the chosen option needs target roll +1.59 at the grasp pose, but
  `_arm_step` (inherited from v1) seeds the IK with the CURRENT roll and follows the shortest closing-yaw rotation; while
  the pan swung from +0.5 to −0.74 rad the roll ran into its lower limit (−2.74) and the arm stalled in `approach` for
  550 steps (v1 never meets this: it only picks options reachable by the shortest rotation from the current roll).
  This is a latent defect of v2 as well (same motion code; seed-dependent), and would give "no motion" labels on
  DAgger states with a wrist roll far from neutral.
* **Fix (21:12, in ExpertV2, hence also v2r):** when steering to the chosen yaw, the IK is seeded with the chosen
  option's TARGET roll (from the option table) instead of the current roll, so the wrist always turns toward the
  scene-determined roll (the joint step is still capped at 0.1 rad). Seed 10 now succeeds for v2 and v2r.
  Copy of expert.py before the fix: exp/teacher_v2/expert_v2_pre_rollseed.py. New expert.py md5 d0b6e383….
  **The replicate-1 A/B arms "v2" and "v2r" used the PRE-fix code** (v2 arm completed 21:03; v2r arm finished its
  last collection before 21:12). Replicate-2 arms use the fixed code.

## 21:14 replicate 1 complete for v2r (pre-fix code)
| arm | iter | collected (success) | train frames | val nominal | val real_perturb | sum /200 |
|---|---|---|---|---|---|---|
| v2r | 0 | 150 DART demos (0.91; 136 kept) | 14875 | 31 | 25 | 56 |
| v2r | 1 | 150 student rollouts (0.31) | – | 71 | 34 | 105 |
| v2r | 2 | 150 student rollouts (0.61) | – | **58** | **31** | **89** |
Replicate 1 at iteration 2: v1 117, v2 119, v2r 89 /200. By the pre-written rule v2 (highest) goes into replicate 2;
v2r is dropped (no gain, and it had the 2/120 recovery failures before the fix). Raw data of ab_stack_v2r deleted.
21:14 started replicate 2 for v2 with the FIXED code: `scripts/run_ab_stack_rep2.sh v2 4` (same seeds as v1-rep2).

## 21:18–21:20 checks of the FINAL code (expert.py md5 d0b6e383…)
* Teacher success, dev seeds 0–199 (`eval_expert --seeds 0 200 --variant v2|v2r --procs 2`):
  v2: lift 200/200 / 200/200 (43.5 / 43.8 steps), stack 200/200 / 200/200 (74.3 / 74.7), sort 200/200 / 200/200
  (150.2 / 150.8) → exp/teacher_v2/teacher_v2_dev_final.json, copied to results/teacher_v2_dev.json (replaces the 20:46
  pre-fix records, which were also 200/200 ×6). v2r: 200/200 ×6 (45.7/46.1, 76.8/77.3, 153.2/153.8).
* Recovery check (test_reactive procedure): **v2 final 120/120** (20/20 in every task × condition).
* v1 identity with the final file: 36/36 identical (seeds 8–11 × 3 tasks × 3 conds; logs/verify_v1_identical_final2.log).
* Flip metric, stack students, v1 vs FINAL v2 (`flip_stack_final.json`): all 3941 states: yaw flip 0.107 vs 0.002,
  roll-sign flip 0.105 vs **0.000**, dz flip 0.101 vs 0.077; deadlock states (400): 0.152 / 0.152 vs 0 / 0.
* Replicate 2, v1 (`ab_stack_rep2_v1`): iter0 40 / 14 (54), iter1 65 / 21 (86), **iter2 69 / 30 (99/200)**.
  Roll learnability rep2 v1 iter1 → iter2: sign agreement 0.569, near-zero 0.393, label + fraction 0.445.

## 21:22 flip metric on SORT student states (exp_sort cont iter7, val 50000–50059 real_perturb, stride 3, final v2)
`flip_sort_final.json`: all 4961 states (both arms): v1 yaw flip 0.016, roll-sign flip 0.015 → v2 0.000 / 0.000;
dz flip 0.097 vs 0.076. Deadlock states (660, 10 failed episodes): v1 0 / 0, v2 0 / 0.
**Important negative finding (stack + sort):** inside EVERY grasp deadlock (stack 4 episodes, sort 10) the teacher label
over the last 200 steps is a CONSTANT max-rate wrist roll (|d roll| = 0.1 rad/step, the same sign in ~100 % of the
states of an episode) for v1 AND v2 (direction differs between v1 and v2 in 2/4 stack and 2/10 sort deadlocks). So the
deadlocks are not held in place by a flipping label at those states: the student simply does not execute a consistent
roll label. v1's flips are real (10.5 % of stack-student states, 1.5 % of sort) but they are not the mechanism that
keeps the student stuck; v2 removes the flips, not the perception problem (which face orientation the cube has relative
to the jaws, a few pixels at 96x128) — consistent with the chance-level roll-sign agreement measured above.

## 21:27 replicate 2 complete for v2 (FINAL code) — A/B result
| arm | iter | collected (success) | train frames | val nominal | val real_perturb | sum /200 |
|---|---|---|---|---|---|---|
| rep2 v1 | 0 / 1 / 2 | 150 DART (0.90) / 150 (0.36) / 150 (0.50) | 15156 / 59366 / 99982 | 40 / 65 / **69** | 14 / 21 / **30** | 54 / 86 / **99** |
| rep2 v2 | 0 / 1 / 2 | 150 DART (0.86) / 150 (0.38) / 150 (0.62) | 13584 / 56457 / 91153 | 33 / 65 / **53** | 24 / 38 / **36** | 57 / 103 / **89** |
`scripts/pooled_stats.py` (iteration 2, both replicates): v1 nominal 134/200, real 82/200 (216/400 = 54.0 %);
v2 nominal 129/200, real 79/200 (208/400 = 52.0 %); **v2 − v1 = −2.0 points, Fisher p = 0.62** (nominal −2.5, p 0.67;
real −1.5, p 0.84). Paired discordant val seeds (v2-only / v1-only successes): rep1 nominal 20/9, real 17/26; rep2
nominal 11/27, real 20/14. → by the pre-written rule: **v2 does not help.**
Exploratory (not the primary metric): iteration-1 val pooled v2 206/400 vs v1 178/400 (p = 0.056); iteration-1
students' own training-seed rollouts (DAgger iter-2 collection, β = 0): v1 67/150 + 75/150 = 142/300, v2 78/150 +
93/150 = 171/300 (v2r 92/150). The advantage did not persist at iteration 2.
Roll learnability rep2 iter0→1: v1 0.426 (near-zero 0.915, label+ 0.757), v2 0.363 (0.923, 0.605); iter1→2: v1 0.569
(0.393, 0.445), v2 0.421 (0.431, 0.479). Raw data of both rep2 arms deleted 21:28 (ckpts/logs/summaries kept);
exp/teacher_v2 = 232 MB.

## 21:29 documentation + flag
* so101sim/README.md: new section "Teacher v2" (design, measured teacher success, recovery, flip table, caveat).
* learn/README.md §8: flags, A/B table, roll-learnability check, recommendation.
* CLI checks: `--expert-variant` shows in learn.dagger / learn.collect / learn.evaluate --help; eval_expert `--variant
  {v1,v2,v2r}`; `python -m learn.tests.test_mock` → ALL OK.
* touched so101sim/EXPERT_V2_READY.

## Resource use
≤ 6 env worker processes and ≤ 8 trainer/analysis torch threads at any time (one accidental pkill pattern match killed
only my own shell at 21:00; no other processes touched). GPU: cuda:0 only for training (≤ 1.1 GB cap per process),
EGL workers. Disk peak ≈ 2.2 GB under exp/teacher_v2, now 232 MB.
* 21:30 comment-only edit of the v2 block comment in expert.py (final md5 f3b7a406…); re-checked: v1 identity 18/18
  (seeds 12–13 × 3 tasks × 3 conds), v2 dev seeds 0–19 20/20 in all six cells.
