# exp_push — measured comparisons (val seeds only; never test seeds)

## Summary / recommendations (as of 18:01 UTC; details and every number below)
1. **More DAgger iterations with (near-)zero beta are the main lever for stack; switching to beta = 0 at iteration 3 only
   makes the rise one iteration faster.** Run A (betas 0.5, 0.25, then 0): iter2 90/77 -> iter3 95/92 -> iter4 97/90 ->
   iter6 99/93 + 100/96 on the two val halves (nominal 199/200, real_perturb 189/200). exp_stack's README schedule
   (betas .5/.25/.125/.0625, other seeds) got iter3 95/82, iter4 97/90 (= run A iter4), and after continuing with beta 0
   the same plateau (its iter6: 199/200, 189/200). Mixture rollouts at beta 0.25 succeeded 200/200 (they contain almost
   none of the student's own failure states); beta 0 rollouts did contain them (80–96 % success).
   learn.dagger: `--stop-iter 2`, then `--start-iter 3 --beta0 0` (beta 0 -> actor=student) for more iterations.
2. **n_exec=2 (default) > n_exec=1** on both checkpoints tested (iter 0 and iter 2 of run A).
3. **Aux-loss weight 1.0 vs 0.1: no established effect.** A +40/200 BC gain with training seed 0 did not replicate with
   seed 1 (133 vs 133); DAgger runs with aux 1.0 (run B) and 0.1 (run A) are equal from iteration 3 on, run B slower.
4. **Re-training from scratch on the final aggregate (aux 1.0, 24k steps) was worse** than the last DAgger checkpoint
   (381/400 vs 388/400 val successes, ~11 more steps per success).
5. Grasp/release-phase oversampling (x3) at BC: 72/57 vs 58/45 single seed — within the training-seed noise seen in (3).
6. Remaining stack failures (val): the arm hovers at the pre-grasp pose while the expert keeps commanding wrist roll
   (student wrist-roll output ~0) -> 400-step timeout; ~5 % under real_perturb.
7. Engineering: CPU bf16 autocast was ~1.7x faster than fp32 on this AMD CPU (benchmark); waiting/racing for a free GPU
   (push_dagger.py, train_race.py) cut DAgger-iteration training from ~30 min (CPU) to 3–5 min.

Final models + single test runs (results/exp_push_test.json, method bc_dagger_explore):
stack = run A iter 6 (test 98/100, 95/100, hard 81/100); lift = lift_b iter 2 (test 100/100, 97/100, hard 91/100);
sort = sort_b iter 5 (test 91/100, 88/100, hard 49/100).

Every row is a measured closed-loop evaluation on validation seeds (50000+). k/n = successes/episodes.
"avg steps" = mean episode length over successful episodes. Same seeds across compared rows unless noted.

## Stack

| # | model / variant | val seeds | nominal k/n (avg steps) | real_perturb k/n (avg steps) | file |
|---|---|---|---|---|---|
| S0 | run A iter 0 (BC on 300 DART demos, default recipe), n_exec=2 (default) | 50000–50099 | 58/100 (124.8) | 45/100 (107.9) | results/exp_push_stack_val.json |
| S0b | same checkpoint, n_exec=1 (re-plan every step) | 50000–50099 | 39/100 (105.0) | 44/100 (108.9) | results/exp_push_stack_val.json (`ab_nexec1:stack_a_iter0`) |
| S1 | BC on the SAME 300 demos, same 9040 steps, aux-loss weight 1.0 (default 0.1); only change — gap vs S0 did NOT replicate with training seed 1 (S1r/S1s) | 50000–50099 | 75/100 (89.9) | 68/100 (93.7) | `bcab_aux1:stack_a_data_iter0` |
| S1r | replicate: aux 0.1, training seed 1 (same data/steps) | 50000–50099 | 72/100 (97.9) | 61/100 (92.7) | `bcab_aux01_seed1:stack_a_data_iter0` |
| S1s | replicate: aux 1.0, training seed 1 | 50000–50099 | 71/100 (109.8) | 62/100 (99.4) | `bcab_aux1_seed1:stack_a_data_iter0` |
| S2 | BC, same data/steps, aux 0.1, **grasp/release-phase oversampling** (frames in [switch-10, switch+3] around each gripper-label switch x3) | 50000–50099 | 72/100 (93.1) | 57/100 (106.7) | `bcab_os10x3:stack_a_data_iter0` (single seed; given S1r, its +26/200 over S0 is within training-seed noise) |

Failure modes of S0 (diag.py, real_perturb, 50000–50049, 25/50 success): never_grasped 12, red_on_table 7,
still_holding_red 4, on_green_offset 2 (offsets 1.52/1.53 cm).
| S3 | run A iter 2 (DAgger, betas 0.5, 0.25; 200 rollouts/iter; aux 0.1), n_exec=2 | 50000–50099 | 90/100 (106.1) | 77/100 (100.7) | `dagger_iter2:stack_a` |
| S3b | same checkpoint, n_exec=1 | 50000–50099 | 87/100 (100.9) | 67/100 (110.6) | `ab_nexec1:stack_a_iter2` |
| S4 | run A iter 3 = iter 2 + one DAgger iteration with **beta = 0** (200 pure-student rollouts, 160/200 succeeded) | 50000–50099 | **95/100 (76.9)** | **92/100 (81.9)** | `dagger_iter3:stack_a` |
| S5 | run A iter 4 (second beta=0 iteration, 192/200 rollouts succeeded) | 50000–50099 | 97/100 (77.1) | 90/100 (79.7) | `dagger_iter4:stack_a` |
| S6 | run A iter 5 (beta 0, **400** rollouts: 386/400 succeeded) | 50000–50099 | 100/100 (77.8) | 93/100 (80.7) | `dagger_iter5:stack_a` |
| S7 | run A iter 6 (beta 0, 400 rollouts: 379/400) | 50000–50099 | 99/100 (76.4) | 93/100 (79.5) | `dagger_iter6:stack_a` |
| S8 | run B iter 1 (= run A recipe, **aux 1.0**; iter 0 = S1) | 50000–50099 | 82/100 (93.1) | 72/100 (92.3) | `dagger_iter1:stack_b` |
| S10 | run B iter 2 (aux 1.0, beta 0.25) | 50000–50099 | 93/100 (94.5) | 84/100 (86.9) | `dagger_iter2:stack_b` |
| S11 | run B iter 3 (aux 1.0, beta 0) | 50000–50099 | 97/100 (90.4) | 90/100 (90.5) | `dagger_iter3:stack_b` |
| S12 | run B iter 4 (aux 1.0, beta 0) | 50000–50099 | 95/100 (79.1) | 92/100 (82.2) | `dagger_iter4:stack_b` |
| S13 | run B iter 5 (aux 1.0, beta 0, 400 rollouts) | 50000–50099 | 95/100 (80.8) | 91/100 (83.1) | `dagger_iter5:stack_b` |
| S14 | run B iter 6 (aux 1.0, beta 0, 400 rollouts) | 50000–50099 | 97/100 (79.5) | 92/100 (83.5) | `dagger_iter6:stack_b` |
| S14b | run B iter 6 retrained with training seed 1 (same data, same warm start from iter 5) | 50000–50099 | 96/100 (78.5) | 93/100 (87.0) | `b6_seed1:stack_b` |
| S14' | run B iter 6, second val half | 50100–50199 | 100/100 (78.0) | 97/100 (82.1) | `dagger_iter6:stack_b` |
| S14b' | run B iter 6 seed 1, second val half | 50100–50199 | 100/100 (77.6) | 97/100 (82.5) | `b6_seed1:stack_b` |
| S9 | P2: from scratch on run A's full aggregate (iter0–6, 179k train frames), aux 1.0, 24000 steps (no DAgger chain) | **50000–50199** | 195/200 (87.4) | 186/200 (90.5) | `p2_aux1_retrain_A_aggregate` |
| S7' | run A iter 6 (for comparison, both val halves) | **50000–50199** | 199/200 (76.4 / 75.7) | 189/200 (79.5 / 79.1) | `dagger_iter6:stack_a` |

DAgger curve of run A (aux 0.1): iter0 58/45 -> iter1 (beta 0.5) 69/58 -> iter2 (beta 0.25) 90/77 -> iter3 (beta 0) 95/92
-> iter4 (beta 0) 97/90 -> iter5 (beta 0, 400 rollouts) 100/93 -> iter6 99/93.
Same-iteration comparison aux 1.0 vs 0.1: iter 0 75/68 vs 58/45; iter 1 82/72 vs 69/58; iter 2 93/84 vs 90/77 (run B vs
run A, different rollout seeds) -> the aux advantage shrinks as DAgger data accumulates (and the iteration-0 gap
itself did not replicate with training seed 1, see below).
P2 vs run A iter 6: re-training from scratch on the final aggregate with aux 1.0 did NOT beat the last DAgger
checkpoint (381/400 vs 388/400, and ~11 more steps per success).
Observation behind the beta=0 switch: mixture rollouts at beta 0.25 succeeded 200/200 (the expert's interventions unstick the
student), so they contain almost none of the student's own failure states; pure-student rollouts (80 % success) do.
n_exec: re-planning every step (n_exec=1) was worse than the default n_exec=2 on both checkpoints tested (S0b, S3b).

### S1 vs S0 (aux weight 1.0 vs 0.1, BC stage) — CORRECTED after a training-seed replicate (17:49)
Seed 0 (S0/S1): aux 0.1 = 58/100 + 45/100 (103/200), aux 1.0 = 75/100 + 68/100 (143/200).
Seed 1 (same 300 demos, `--train.seed 1`, 9000 steps, GPU): aux 0.1 = 72/100 (97.9) + 61/100 (92.7) = 133/200;
aux 1.0 = 71/100 (109.8) + 62/100 (99.4) = 133/200 (`bcab_aux01_seed1`, `bcab_aux1_seed1`).
Pooled over the two seeds: aux 0.1 236/400 (59 %), aux 1.0 276/400 (69 %); the seed-0 gap (+40/200) did not replicate
(seed 1: 0/200). BC-stage training-seed variance (103 vs 133 successes for the identical aux-0.1 recipe) is as large as
the claimed effect, so **the aux-weight effect is NOT established**; my earlier "S1 >> S0" statement was a
single-seed artifact. At the DAgger stage, run B (aux 1.0) and run A (aux 0.1) are equal from iteration 3 on
(iter3 187 vs 187, iter4 187 vs 187, iter5 186 vs 193 successes /200), and run B's successes take more steps.

### Run-to-run / seed variance at the end of the stack DAgger chain (val 50000–50199, 400 episodes per model)
run A iter 6 (aux 0.1): 388/400 (199 + 189); run B iter 6 (aux 1.0, other rollout seeds): 386/400 (197 + 189);
run B iter 6 retrained with training seed 1: 386/400 (196 + 190); exp_stack main iter 6 (README schedule then beta 0,
other seeds): 388/400 (199 + 189). Four end-of-chain models agree within 2/400 -> the final stack plateau (~99.5 %
nominal, ~94.5 % real_perturb on val) is reproducible; differences between them are noise.

### Remaining stack failure mode after DAgger (run A iter 3, diag on 100 real_perturb val episodes: 92/100)
never_grasped 6, still_holding_red 2; all are 400-step timeouts. Inspecting two stuck episodes (seeds 50091, 50066):
the arm hovers at the pre-grasp pose while the expert (phase "approach") keeps commanding the maximum wrist-roll
step (-0.07..-0.1 rad/step) and the student outputs ~0 for wrist roll (|delta| < 0.01). The expert picks one of four
face-aligned grasp yaws by smallest wrist rotation from the CURRENT wrist roll, so its wrist-roll label flips sign
across a boundary in state space; the student's regression (L1) settles near zero motion there -> fixed point.

## Lift (run lift_b: default lift recipe + aux 1.0 + betas 0.5, 0, 0; val 50000–50099)

| # | model | nominal k/n (avg steps) | real_perturb k/n (avg steps) | file |
|---|---|---|---|---|
| L0 | iter 0 BC (300 DART demos, aux 1.0) | 97/100 (46.9) | 88/100 (55.4) | results/exp_push_lift_val.json `dagger_iter0:lift_b` |
| L1 | iter 1 (beta 0.5, 150 rollouts) | 99/100 (44.8) | 97/100 (46.0) | `dagger_iter1:lift_b` |
| L2 | iter 2 (beta 0, 150 rollouts) | 100/100 (43.8) | 96/100 (46.3) | `dagger_iter2:lift_b` |

Second val half (50100–50199): iter 1 100/100 (46.0), 94/100 (46.3); iter 2 100/100 (43.0), 98/100 (44.4).
200 eps/cond: iter 2 = 200/200 + 194/200 (best lift_b model); iter 1 = 199/200 + 191/200.
For reference (same val seeds, other agent): exp_lift main iter 0 (aux 0.1 BC) 96/100, 90/100 -> no visible aux effect at
the lift BC stage (lift BC is already near ceiling); exp_lift main iter 2 on 200 eps/cond: 200/200 + 192/200 (tie within noise).

### Lift FINAL TEST (lift_b iter 2, frozen 17:13; run once): results/exp_push_test.json, method bc_dagger_explore
| condition | k/n | avg steps (success) |
|---|---|---|
| nominal | 100/100 | 43.3 |
| real_perturb | 97/100 | 45.2 |
| hard_perturb (held out, eval only) | 91/100 | 80.1 |
(rule_based on the same test seeds: 100/100 (109.9), 100/100 (112.7), 99/100 (119.4); rule_based_front: 100, 90, 46.)

## Sort (run sort_b: README lighter sort recipe + aux 1.0 + betas 0.5, 0, 0; val 50000–50099)

| # | model | nominal k/n (avg steps) | real_perturb k/n (avg steps) | file |
|---|---|---|---|---|
| T0 | iter 0 BC (200 DART demos seeds 49000–49199, 178 kept; aux 1.0; 12 epochs) | 77/100 (187.5) | 54/100 (219.9) | results/exp_push_sort_val.json `dagger_iter0:sort_b` |

| T1 | iter 1 (beta 0.5, 100 rollouts) | 83/100 (178.2) | 75/100 (193.5) | `dagger_iter1:sort_b` |
| T2 | iter 2 (beta 0, 100 pure-student rollouts, 74 % succeeded) | 92/100 (181.7) | 76/100 (189.8) | `dagger_iter2:sort_b` |
| T3 | iter 3 (beta 0, 90 % succeeded) | 96/100 (192.3) | 87/100 (202.6) | `dagger_iter3:sort_b` |
| T4 | iter 4 (beta 0, 80 % succeeded) | 92/100 (187.7) | 89/100 (206.9) | `dagger_iter4:sort_b` |
| T5 | iter 5 (beta 0, 87 % succeeded) | 92/100 (188.8) | 90/100 (192.9) | `dagger_iter5:sort_b` |

Second val half (50100–50199): iter3 91/100 (184.5), 82/100 (208.0); iter4 88/100 (194.9), 79/100 (203.3);
iter5 90/100 (186.0), 92/100 (191.6). 400-episode totals: **iter5 364/400 (nominal 182/200, real 182/200)**, iter3 356,
iter4 348 -> sort final model = iter 5.

Reference (other agent, same val seeds): exp_sort main iter 0 (aux 0.1, demos 20000–20199): 76/100, 69/100;
iter 1 88/100, 85/100; iter 2 (beta 0.25) 91/100, 86/100; its best at 18:23 (dagger_iter7:cont) 355/400 on 50000–50199.
-> no aux benefit visible for sort BC (real_perturb even lower; different demo seeds, single run each).

### Stack FINAL TEST (run A iter 6, frozen 17:54; run once): results/exp_push_test.json, method bc_dagger_explore
| condition | k/n | avg steps (success) |
|---|---|---|
| nominal | 98/100 | 80.5 |
| real_perturb | 95/100 | 81.9 |
| hard_perturb (held out, eval only) | 81/100 | 142.4 |
(rule_based on the same test seeds: 100/100 (233.4), 100/100 (237.8), 90/100 (255.1); rule_based_front: 100/100 (177.9),
73/100 (206.3), 19/100 (215.9).)

### Sort FINAL TEST (sort_b iter 5, frozen 18:23; run once): results/exp_push_test.json, method bc_dagger_explore
| condition | k/n | avg steps (success) |
|---|---|---|
| nominal | 91/100 | 188.5 |
| real_perturb | 88/100 | 186.9 |
| hard_perturb (held out, eval only) | 49/100 | 361.1 |
(rule_based on the same test seeds: 100/100 (352.1), 98/100 (361.2), 75/100 (384.6); rule_based_front: 100/100 (353.3),
79/100 (378.2), 27/100 (409.9).)

Sort failure modes (diag.py on sort_b iter 5, real_perturb, val 50000–50099: 90/100): 8 x the right arm never grasps red
(hovers in expert phase "approach", like the stack failures; the left arm then waits because green may only be moved
after red left the middle box), 1 x red placed but green never grasped, 1 x red grasped but not placed; all 600-step
timeouts.
