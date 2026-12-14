# exp_lift — running log (task: lift, training seeds 0-9999)

Agent: exp_lift. Launched 2026-12-01 15:59 UTC. All commands run from /home/qhhu/yushi/proj with
`export MUJOCO_GL=egl`, PY=.venv/bin/python. Limits: <= 6 env workers, <= 8 torch threads, <= 4 GB under exp/exp_lift.

## Seed plan (all training data from 0-9999)
- main run: demos seeds 0-299 (`--demo-seed-start 0`), DAgger iteration i uses `1000 + 1000*i + [0, n)`
  (`--dagger-seed-base 1000`; iter1 = 2000.., iter4 = 5000..). (The learn/ default base 10000 is outside my range.)
- validation: 50000-50099 inside the DAgger loop (100 eps/condition), 50000-50199 for final selection.
- test: 100000-100099, once per final model.

## Pre-registered selection rule (written before any val result of mine was seen)
bc_dagger = DAgger checkpoint with the most val successes summed over nominal + real_perturb on the SAME val seeds
(>= 100 eps per condition; 50000-50199 = 200 eps per condition for the final decision). Ties -> fewer avg steps on
success (mean over both conditions); still tied -> the later iteration. bc = iteration-0 checkpoint of the same run.

## Log
Tue Dec  1 04:01:39 PM UTC 2026

### 16:03 UTC — step 1: recommended recipe (main)
```
$PY -m learn.dagger --task lift --out-dir exp/exp_lift/main --num-workers 6 --n-demos 300 --iterations 4 \
  --rollouts-per-iter 150 --train.epochs 20 --epochs-per-iter 8 --val-episodes 100 --results-name exp_lift_val \
  --dagger-seed-base 1000 --train.device auto        # log: exp/exp_lift/main.log
```
(beta0 0.5, beta_decay 0.5 -> betas 0.5/0.25/0.125/0.0625; DART sigma 0.02 x U(0.5,1.5); perturb mix; n_exec 2.)
- iter 0 collection (16:02-16:07): 300 DART jobs, but 2 of the 6 workers could not create an EGL context
  ("Offscreen framebuffer is not complete, error 0x8cdd": they picked GPU 1, which had < 100 MB free; MUJOCO_EGL_DEVICE_ID
  is fixed per process) -> 10 seeds errored and were skipped (infrastructure, not policy). Result: 290 episodes,
  expert(DART) success 0.990, 20988 frames, 153 MB; training uses 287 successful episodes (3 failed demos dropped).
- iter 0 training on CPU (GPU free {0: 1156, 1: 160} MB < 1.7 GB): 0.21-0.22 s/it (machine load avg ~43 on 48 cores),
  6000 steps -> ~22 min.
- 16:20-16:45: machine load average rose to ~87-90 (48 cores; several agents training on CPU), my CPU training slowed to
  ~0.45-0.5 s/step (70 s -> 125-150 s per 300-step epoch). GPU 0/1 free memory mostly 0.7-1.7 GB (< 1.7 GB auto threshold;
  two other agents' 1.1 GB trainings + other users), so all my trainings so far ran on CPU.
- Plan given the slowdown: keep the recommended recipe running; run the bc test evals (iteration-0 checkpoint is final
  by definition) and extra val evals while later iterations TRAIN (no overlap with the loop's own collection/val phases,
  so never > 6 env workers); if iteration 4 cannot finish in time, select bc_dagger among the completed iterations (val).

### 16:43 UTC — decision: cap DAgger-iteration training at 2500 optimizer steps (iterations 1-4)
Load average reached 170 (many CPU trainings + headless browsers); measured 0.38-0.59 s/step on CPU. The full recipe
(8 epochs over the aggregate: ~3375/4250/5125/6000 steps for iterations 1-4) would end around 19:40-20:10 UTC, too close
to the 20:30 test deadline. `scripts/restart_capped.sh` stops the dagger process at the iteration-0/1 boundary (after the
iteration-0 val eval) and continues with the same command plus `--iter-max-steps 2500 --start-iter 1`
(log: `main_it1.log`). Iteration 0 (= bc) is unaffected (full 20 epochs). Everything else identical
(150 rollouts/iter, betas 0.5/0.25/0.125/0.0625, warm start, 100 val eps/condition).
- iteration 0 (16:07-16:50): training 42.6 min on CPU (6000 steps). **Val (50000-50099): nominal 96/100 (avg steps 47.0),
  real_perturb 90/100 (avg 53.5)** (results/exp_lift_val.json, method dagger_iter0:main). Restart done 16:50:06.
- 16:50-16:51 **TEST bc** (iteration-0 ckpt, run once, `scripts/bc_test_when_training.sh` -> `run_test.sh`, 6 workers,
  results/exp_lift_test.json): nominal **95/100** (avg steps on success 46.1), real_perturb **89/100** (avg 51.7).
- bc failure analysis (val seeds only; `failure_videos.py`, videos/contact sheets/traces in `fail_iter0/`): of the 14 failed
  val episodes (4 nominal, 10 real_perturb) 11 end with the open gripper resting ON the cube (grasp site ~3 cm above the
  cube centre, xy within ~3 mm; the privileged expert's phase label for these states is `backoff` for ~275 steps):
  the student descends with a jaw on the cube top (wrist roll not aligned with the cube faces, see wrist view in
  `seed50024_nominal_fail.png`) and never backs off/retries - recovery states never appear in DART demos. 2 episodes hover
  in `approach` for the whole episode (50051, 50081 real), 1 descends very late (50074 real). Cube yaw near the 45 deg
  face ambiguity is only mildly enriched among failures (31% within 10 deg of 45 deg vs 17% of all val seeds).
- Pre-registered (16:53, before any iteration>=1 result): the extra val seeds 50100-50199 are evaluated for every DAgger
  checkpoint (iterations 1-4) while the next iteration trains, so the selection uses all 200 val seeds per condition.
  After picking the checkpoint (default n_exec 2), n_exec 1 is evaluated on the same 200x2 val episodes; it replaces
  n_exec 2 only if it has strictly more total val successes.
- Load dropped to ~60 at 16:52: iteration-1 training runs at 0.17-0.19 s/step (cap kept for all iterations 1-4 so the
  recipe stays uniform).
- iteration 1 (16:50-16:59, beta 0.5, 150 rollouts 150/150 success, 2500 steps CPU 8.6 min): val 50000-50099 nominal 100/100
  (46.0 steps), real_perturb 95/100 (51.1); extra 50100-50199: nominal 99/100, real_perturb 94/100 ->
  **200 val: nominal 199/200, real_perturb 189/200**.
- iteration-1 failure videos (`fail_iter1/`): 6 of 8 re-rendered real_perturb failures + the nominal one are again
  "jaw resting on the cube, no back-off" (expert label `backoff` for ~275 steps); 1 hovers in `approach` (50116);
  1 (50095) grasps the cube diagonally (gripper blocked at 0.42 rad) and holds it at 4.5 cm centre height without
  lifting further. 50026 succeeded when re-rendered single-process (57 steps) -> outcomes of borderline seeds are not
  bit-reproducible across thread counts (float differences in the conv net amplify in contact-rich rollouts).
- Plan for step 2 (decided 17:02, before iterations 2-4 finished): after iteration 4, continue the same run with 2
  pure-student DAgger iterations (beta 0) x 300 rollouts (seeds 6000-6299, 7000-7299), same 2500-step cap, to put more
  of the student's own failure states (jaw-on-cube) into the aggregate. Selection over iterations 1-6 with the
  pre-registered rule on 200 val seeds per condition.
- iteration 2 (beta 0.25, 150/150 rollouts, 2500 steps CPU 7.9 min): 200 val nominal 200/200 (44.2), real_perturb 192/200 (46.3).
- iteration 3 (beta 0.125, 150/150 rollouts, 2500 steps CPU 8.3 min): val 50000-50099 nominal 100/100 (43.9),
  real_perturb 98/100 (45.9); extra seeds pending.
- Persistent real_perturb failure seeds (iter1 and iter2): 50063, 50067, 50068, 50104, 50134 - no obvious pattern in
  their joint offsets; their cubes are slightly larger on average (3.10 vs 3.01 cm).
- iteration 3 on 200 val: nominal 199/200 (43.4), real_perturb 198/200 (45.3).
- iteration 4 (beta 0.0625, 150/150 rollouts, 2500 steps CPU 5.6 min): **200 val: nominal 200/200 (43.3), real_perturb
  199/200 (45.3)** (only failure: 50067 real).
- 17:24 iterations 5-6 (beta 0, 300 rollouts each) launched by `scripts/extend_5_6.sh` (log `main_it5.log`).
- iterations 5-6 (beta 0, 300 pure-student rollouts each, 300/300 success both; GPU became free (GPU 0 ~25 GB free after
  another user's job ended) -> trained on cuda:0, 1.7 min each): 200 val iteration 5 nominal 200/200 (43.05), real 199/200
  (44.60); iteration 6 nominal 200/200 (43.00), real 199/200 (44.38).
- **Selection (pre-registered rule, 200 val seeds/condition)**: totals iter1 388, iter2 392, iter3 397, iter4 399,
  iter5 399, iter6 399 (/400); tie 4/5/6 -> mean avg steps 44.27 / 43.83 / 43.69 -> **bc_dagger = iteration 6**
  (`exp/exp_lift/main/ckpt/iter6/ckpt_last.pt`). Only val failure of iters 4-6: seed 50067 (real_perturb).
- n_exec check (pre-registered): iteration 6 with n_exec 1 on the same 200 val seeds: nominal 200/200 (42.3),
  real_perturb 200/200 (44.7) = 400/400 > 399/400 with n_exec 2 -> **bc_dagger uses n_exec 1** (margin = one episode,
  seed 50067; not statistically meaningful, but the rule was fixed in advance).
- **17:31 FROZEN** (before any hard_perturb result of my models was seen): bc = `main/ckpt/iter0/ckpt_last.pt` (n_exec 2,
  checkpoint default; its nominal/real test evals ran at 16:50), bc_dagger = `main/ckpt/iter6/ckpt_last.pt` with n_exec 1.
- 17:31 **TEST bc_dagger** (iter 6, n_exec 1, once): nominal **100/100** (avg steps 42.4), real_perturb **100/100** (44.6).
- 17:32 **TEST hard_perturb** (held out, once, after freezing): bc_dagger **75/100** (avg steps 84.3); bc **64/100** (80.4).
- Baseline/teacher lift test numbers for context (results/baseline_rule_based*_lift_*.json, expert_privileged.json):
  rule_based 100/100 (109.9 steps), 100/100 (112.7), hard 99/100 (119.4); rule_based_front 100/100 (101.8), 90/100 (113.8),
  hard 46/100 (147.9); privileged teacher 100/100 (43.1), 100/100 (43.4), hard 100/100 (44.3).

### 17:33 UTC — step 4: seed replicates of the final recipe (`scripts/run_rep.sh REP 6`, logs rep1.log / rep2.log)
rep1: demos 300-599, DAgger seed base 1300 (iters 1-4: 2300.., 3300.., 4300.., 5300.. x150; iters 5-6: 6300-6599,
7300-7599), --train.seed 1; rep2: demos 600-899, base 1600, --train.seed 2. Same recipe as main (20 epochs BC, 4 x 150
rollouts beta 0.5..0.0625, 2 x 300 pure-student rollouts, 2500 steps/iteration, perturb mix, 100 val eps/condition
in-loop -> results/exp_lift_rep<r>_val.json); 2 env workers + 4 torch threads each; --train.device auto (GPU 0 had
~21 GB free at launch). Final model per replicate = its iteration 6 with n_exec 1 (no re-selection).
- **hard_perturb diagnosis (after freezing; val seeds 50000-50049 only; outputs in diag/, NOT in results/, not used for
  any selection)**: frozen bc_dagger (iter 6, n_exec 1) 36/50 (avg 92 steps on success; successes take 68-104 steps vs
  ~44 nominal). Failure videos (`diag/hard_iter6/`): 3/6 rendered failures "freeze" 2-4 cm above/next to the cube with the
  gripper open (expert label approach/descend for ~250 steps), 3/6 are jaw-on-cube (`backoff`). Probe of the frozen
  states (seeds 50015, 50014 at t=100/200): the student's one-step deltas are all <= 0.42 deg per joint, i.e. below the
  0.5 deg servo deadband of hard() -> the servo holds, the observation does not change, the same tiny command repeats
  (deadlock). The cumulative chunk deltas at k=1/3 (0.5-3.6 deg) would exceed the deadband.
  Post-hoc check, same 50 val seeds: the same checkpoint with n_exec 2 gets 44/50 (failed 50018, 50021, 50035, 50042,
  50043, 50048) vs 36/50 with n_exec 1. So the val-selected n_exec 1 (one-episode margin under nominal/real) is worse
  under the held-out stress test. Reported test numbers are NOT changed (no re-evaluation on test with n_exec 2).
- Explorer's BEST_lift.json (17:12; exp_push lift_b iter 2, aux 1.0, betas 0.5/0): 200 val nominal 200/200, real 194/200
  = 394/400 < my iteration 6 (399/400 with n_exec 2, 400/400 with n_exec 1) -> not adopted.
- 18:06 replicates finished (rep1 32.4 min, rep2 32.8 min loop wall time; all 14 trainings on cuda:0; both had all 300
  demo seeds, 294 successful DART demos each; final aggregates 73.2k / 71.7k frames). In-loop val (50000-50099,
  n_exec 2 = ckpt default): rep1 iter0 95/93, iter6 100/100 (43.2/43.8 steps); rep2 iter0 92/84, iter6 100/99 (43.9/44.3).
- 18:07 **TEST replicates** (iteration 6, n_exec 1, once, `scripts/rep_test_when_done.sh`, results/exp_lift_seeds.json):
  bc_dagger_seed1 nominal 100/100 (42.8), real_perturb 99/100 (43.1), hard_perturb 75/100 (81.4);
  bc_dagger_seed2 nominal 100/100 (42.9), real_perturb 99/100 (43.6), hard_perturb 89/100 (82.0).
  -> 3 training seeds (main + 2): nominal 100/100/100, real_perturb 100/99/99, hard 75/75/89.
- **hard_perturb factor diagnosis** (post-hoc, frozen bc_dagger iter 6, val seeds 50000-50049, `diag_hard_factors.py`,
  output `diag/hard_factors_iter6.json`; NOT used for selection; 50 eps each, k/50 (avg steps on success)):
  hard n_exec1 36 (92.1) | hard without deadband 45 (80.1) | hard without latency 37 (48.8), same with n_exec2 46 (50.7) |
  hard without deadband+latency 46 (46.9) | real+deadband 0.5 deg: n_exec1 43 (45.7), n_exec2 50 (45.5) |
  real+1-step latency n_exec1 50 (75.5) | real+wrist-cam mount error n_exec1 49 (44.7).
  => the servo deadband causes most failures of the n_exec-1 student (deadlock of sub-deadband steps; executing 2 chunk
  steps per query avoids it); the 1-step observation latency mostly slows it down (~45 -> 75-92 steps); the doubled
  calibration/camera errors alone cost ~4/50.
- 18:11 cleanup: deleted rep1/data and rep2/data (1.08 GB, replicates finished and tested); kept main/data (543 MB,
  training data of the final models), all checkpoints (~107 MB per run) and the failure videos/diagnostics.
  exp/exp_lift now ~1.0 GB.

## Final summary (18:13 UTC)
| model | val 200/cond (nominal, real) | TEST nominal | TEST real_perturb | TEST hard_perturb |
|---|---|---|---|---|
| bc (main iter 0, n_exec 2) | 96/100, 90/100 (100 val eps only) | 95/100 (46.1) | 89/100 (51.7) | 64/100 (80.4) |
| bc_dagger (main iter 6, n_exec 1) | 200/200 (42.3), 200/200 (44.7) | 100/100 (42.4) | 100/100 (44.6) | 75/100 (84.3) |
| bc_dagger_seed1 (rep1 iter 6, n_exec 1) | in-loop 100/100, 100/100 (n_exec 2) | 100/100 (42.8) | 99/100 (43.1) | 75/100 (81.4) |
| bc_dagger_seed2 (rep2 iter 6, n_exec 1) | in-loop 100/100, 99/100 (n_exec 2) | 100/100 (42.9) | 99/100 (43.6) | 89/100 (82.0) |
Results: results/exp_lift_test.json (+ .md), results/exp_lift_seeds.json (+ .md), val: results/exp_lift_val.json,
results/exp_lift_rep{1,2}_val.json. Main loop wall time 86.7 min (iteration 0 = 48 min on a heavily loaded CPU);
replicates 32-33 min each (GPU).
