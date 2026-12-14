# exp_stack — running log (task: stack, training seeds 10000–19999)

All commands run from `/home/qhhu/yushi/proj` with `export MUJOCO_GL=egl`, `PY=.venv/bin/python`.
Validation seeds 50000–50199 only for selection; test seeds 100000–100099 used once per final model.
Resource limits for this agent: ≤ 6 env workers, ≤ 8 torch threads, ≤ 4 GB under `exp/exp_stack/`.

## Seed allocation (all inside 10000–19999)
- main run iter-0 DART demos: 10000–10299
- main run DAgger iter i: 10000 + 1000*i + [0, n)  (iter1 11000.., iter2 12000.., ...)

## 2026-12-01 16:00 UTC — setup
- GPU state at start: GPU0 ~0–1.3 GB free, GPU1 ~0.7 GB free -> trainer `--train.device auto` falls back to CPU
  (needs ≥ 1.7 GB free). EGL renderers only work on GPU1 at the moment (GPU0 full; `Offscreen framebuffer is not
  complete` when forced onto GPU0). learn/ picks the GPU with most free memory for EGL.
- Sanity check: stack expert under real() seeds 10000/10001: success, 85 steps each.
- `PerturbConfig.hard` attribute already exists, but `so101sim/HARD_READY` does not yet -> not used.

## 16:01 UTC — step 1: recommended recipe (learn/README section 1), out dir `exp/exp_stack/main`
```
$PY -m learn.dagger --task stack --out-dir exp/exp_stack/main --n-demos 300 --iterations 4 --rollouts-per-iter 150 \
   --train.epochs 20 --epochs-per-iter 8 --val-episodes 100 --results-name exp_stack_val --num-workers 6 \
   --demo-seed-start 10000 --dagger-seed-base 10000 --train.device auto
```
(Only deviations from the README command: 6 workers (limit), own seed range, 100 val episodes per condition instead of 50.)
Log: `exp/exp_stack/main.log`; per-iteration summary: `exp/exp_stack/main/dagger_log.json`;
val records: `results/exp_stack_val.json` (method strings `dagger_iter<i>:main`, seeds 50000–50099).

### iter 0 (DART demos) — measured
- Collection 16:01–16:07 (315 s): 296/300 episodes written; seeds 10016, 10096, 10146, 10198 lost to EGL
  `Offscreen framebuffer is not complete` (GPU1 had ~30 MB free; one of the 6 workers could not create its renderer).
  DART expert success 0.895 (265/296), 41.5k frames, 307 MB. Training uses the 265 successful demos (31 failed dropped), 29.1k frames.
- Training on CPU (GPU free {0: 1157, 1: 752} MB < 1.7 GB): 8700 steps (20 epochs), 0.21 s/step (machine load ~38/48).

## Pre-registered selection rule (written 16:10 UTC, before any val result of this run was seen)
- `bc` = iteration-0 checkpoint of the main run (`main/ckpt/iter0/ckpt_last.pt`, DART demos only, n_exec 2 default).
- `bc_dagger` = the DAgger checkpoint (iteration >= 1, any of my runs, or an adopted exp_push recipe/model) with the most
  val successes summed over nominal + real_perturb on the same val seeds 50000–50099 (100 eps/condition).
  If the top candidates are within 4 summed successes, re-evaluate them on 50100–50199 too and decide on all 200
  eps/condition. Ties -> fewer mean avg-steps-on-success; still tied -> later iteration.
  Execution options (n_exec) are part of the candidate and are selected by the same rule on val seeds only.
- Test seeds 100000–100099 evaluated exactly once per final model (nominal, real_perturb; hard_perturb after freezing).

## 16:10 UTC — decision: cap optimizer steps for DAgger iterations 1–4 (CPU budget)
At the measured 0.21 s/step (CPU, loaded machine) the README's `--epochs-per-iter 8` would take ~22/31/40/49 min of
training for iterations 1–4 (aggregate ~54k/80k/105k/130k frames) -> iteration 4 done ~19:25, too late to improve
anything before the 20:30 test deadline. `exp/exp_stack/relaunch_capped.sh` waits for iteration 0 to finish, stops the
run and resumes it with `--start-iter 1 --iter-max-steps 5000` (everything else identical; cosine LR schedule spans the
capped 5000 steps). Iteration 0 (BC on DART demos, 20 epochs) is unaffected.

## 16:21 UTC — revised: GPU-opportunistic training for DAgger iterations 1–4
GPU0 free memory fluctuates between ~0 and ~3.5 GB (other users), so `--train.device auto` (checked once at stage
start) mostly lands on CPU. `exp/exp_stack/dagger_gpu.py` = learn.dagger.run_dagger with the training call wrapped:
poll nvidia-smi for up to 4 min for a GPU with >= 1.8 GB free; if found -> train there with the configured
`--epochs-per-iter 8` (learn's allocator cap keeps it < ~1.1 GB; 25-min wall-clock safety limit), else CPU with the
optimizer steps capped at 5000 for warm-started iterations. Decisions logged in `main/device_log.jsonl`.
`relaunch_capped.sh` (watcher) now restarts the main run through this driver with `--start-iter 1` after iteration 0.
Context: exp_push's stack run A (same recipe family) got iter-0 val nominal 0.58 / real 0.45 (100 eps each).

### iter 0 result (BC on 265 DART demos, CPU 37.3 min, 8700 steps) — val seeds 50000–50099
| condition | success | avg steps (succ) |
|---|---|---|
| nominal | 51/100 | 94.3 |
| real_perturb | 41/100 | 109.5 |

Failure diagnosis (`exp/exp_stack/diag_eval.py`, privileged state read for logging only; reproduces learn.evaluate exactly:
41/100, 109.46 steps) — `diag/iter0_real.json`, contact sheets `diag/iter0_real_seed*.png`:
real_perturb failures 59 = no_grasp 21, red_on_table (grasped, then dropped/never placed) 18, still_holding 17,
green_disturbed 2, on_green_offset 1. ALL 59 failures are 400-step timeouts: the BC policy gets stuck (hovers next to the
cube without closing; or holds the lifted red cube near the robot without carrying it to green — wrist view shows
only table). Classic compounding-error / unseen-state failures -> DAgger is the right tool; placement precision is not
(yet) the bottleneck.

## 16:45 UTC — relaunch from iteration 1 via dagger_gpu.py
- iter 1 collection (beta 0.5, seeds 11000–11149): 150/150 mixture episodes succeeded, 11.6k frames, 85.5 MB, 26 s.
- iter 1 training got cuda:0 immediately (2.3 GB free): 8 epochs = 4864 steps, ~27 s/epoch (~0.045 s/step).

### iter 1 result (beta 0.5; GPU 3.7 min, 4864 steps = 8 epochs over 38.9k train frames) — val 50000–50099
nominal 75/100 (88.7 steps), real_perturb 60/100 (90.2 steps).

### 16:52 UTC — exp_push BEST_stack.json (published 16:43) and FINDINGS.md read
exp_push run A (same README recipe family, own seeds 40000+, 200 rollouts/iter, <=6000 steps/iter) val 50000–50099:
iter0 58/45, iter1 (beta .5) 69/58, iter2 (beta .25) 90/77, iter3 (beta 0) 95/92, iter4 (beta 0) 97/90.
Their findings: beta=0 (pure student) rollouts are what expose the student's own stuck states (beta .25 mixtures
succeed 200/200); n_exec=1 worse than 2 (two checkpoints); aux-loss weight 1.0 instead of 0.1 gave +17/+23 points at
the BC stage (single seed; DAgger-stage test = their run B, pending).
Plan: finish the README schedule in `main` (iter 2-4: beta .25/.125/.0625 — needed for step 1's per-iteration
tracking), then continue `main` with beta = 0 iterations (200 rollouts) until val plateaus; adopt further exp_push
findings (e.g. aux weight) if they are confirmed at the DAgger stage.

### iter 2 (beta 0.25, seeds 12000–12149): collection 149/150 success, 13.6k frames
- Training: wrapper saw 2041 MB free on GPU0 after a 70 s wait and passed cuda:0, but the child's CUDA init then hit
  out-of-memory (another process grabbed the memory) -> learn.train fell back to CPU, uncapped 8 epochs = 6448 steps at
  ~0.17 s/step (~19 min). Wrapper updated (17:00): GPU branch now capped at 8000 steps/iteration (also bounds such a CPU
  fallback); CPU branch capped at 5000. The running process still uses the old in-memory version for iterations 3–4.

## 17:02 UTC — continuation plan (watcher `continue_b0.sh 7`)
After the README schedule ends (iterations 0–4), the same run continues with beta = 0 (pure student rollouts, as in
exp_push run A) and 200 rollouts per iteration: iterations 5–7, rollout seeds 15000–15199, 16000–16199, 17000–17199,
via `dagger_gpu.py ... --iterations 7 --rollouts-per-iter 200 --beta0 0 --start-iter 5` (other args unchanged).

### iter 2 result (beta 0.25; CPU fallback, 21.2 min, 6448 steps) — val 50000–50099
nominal 84/100 (92.3 steps), real_perturb 72/100 (100.4 steps).
iter-1 diagnosis (`diag/iter1_real.json`, real_perturb, reproduces 60/100): failures 40 = red_on_table 17 (red put down
next to / half on green, then the student hovers), no_grasp 11, still_holding 6, green_disturbed 5, on_green_offset 1;
all 40 are 400-step timeouts (student stuck).
Wrapper `dagger_gpu.py` updated 17:10 (used from iteration 5 on): the training subprocess now creates its CUDA context
immediately at start-up (closes the poll->init race) and switches to the CPU settings (5000-step cap) if that fails.
Context: `so101sim/HARD_READY` exists since 16:06 (hard_perturb evaluable; held out until the final model is frozen).
Baseline test numbers for stack (results/baseline_*): rule_based 100/100 nominal (233 steps), 100/100 real (238),
90/100 hard (255); rule_based_front 100/100 nominal (178), 73/100 real (206), 19/100 hard (216).

### 17:16 UTC — iteration 3 crash and restart
- iter 3 collection (beta 0.125, seeds 13000–13149): 145/150 (0.967) mixture successes, 15.2k frames.
- iter 3 training (cuda:0) crashed at the end of epoch 1: CUDA OOM inside learn.train's end-of-epoch val pass (batch 256;
  GPU0 had 71 MB free because other users' processes grew) -> training subprocess exit 1 -> dagger exit 1.
  My first continuation watcher then wrongly started iteration 5 (it only waited for the EXIT2 line): all 200 rollouts
  failed immediately (no iter-4 checkpoint); the empty `data/iter5` was deleted. No data or results were affected.
- Fixes: `dagger_gpu.py` training child now reserves 640 MB in torch's cache right after creating its CUDA context
  (inside the 700 MB allocator cap); new robust driver `continue_b0.sh 7` (17:18): phase A = iterations 3–4 (README
  schedule), phase B = beta-0 iterations 5–7 only if iteration 4 finished, each retried up to 3x from the first
  unfinished iteration.
- 17:19:55 iter 3 retraining from the iter-2 checkpoint on cuda:0 (8 GB free at that moment), 8000-step cap.

### iter 3 result (beta 0.125; cuda:0, 3.6 min, 8000 steps) — val 50000–50099
nominal 95/100 (79.2 steps), real_perturb 82/100 (89.3 steps). iter-2 diagnosis (`diag/iter2_real.json`): failures 28 =
no_grasp 20 (hover at the pre-grasp pose, e.g. seed 50008 sheet), red_on_table 4, still_holding 2, green_disturbed 1,
on_green_offset 1 — matches exp_push's finding (expert's grasp-yaw choice flips with the current wrist roll; the
student averages the two labels to ~0 wrist motion -> fixed point).
iter 4 collection (beta 0.0625, seeds 14000–14149): 143/150 (0.953), 14.8k frames; training cuda:0 from 17:24:51.

## 17:25 UTC — recipe frozen; parallel phase (launch_parallel.sh, waits for main iteration 4)
GPU0 had ~24 GB free (other users' jobs ended), so the training-seed replicates (step 4) start now, in parallel with the
main run's beta-0 phase, sharing my limits (2 env workers each = 6; trainer threads 4 + 2 + 2):
- recipe (`run_recipe.sh`): iteration 0 = 300 DART demos -> BC 20 epochs; iterations 1–4 = README beta schedule
  (.5/.25/.125/.0625, 150 rollouts); iterations 5–7 = beta 0, 200 rollouts; each DAgger iteration = warm start,
  8 epochs over the aggregate capped at 8000 steps (GPU) / 5000 (CPU); aux weight 0.1; n_exec 2.
- main: iterations 5–7 (rollout seeds 15000.., 16000.., 17000.. +[0,200)), val 100 eps/cond -> results/exp_stack_val.json
- seed1: train seed 1, demos 10300–10599, rollouts 10300+1000*i+[0,n); seed2: train seed 2, demos 10600–10899,
  rollouts 10600+1000*i+[0,n) (all disjoint from main's seeds); val 50 eps/cond (50000–50049) ->
  results/exp_stack_seeds_val.json. Their test checkpoint will be the iteration index selected for main (not
  re-selected on their own val numbers).
- Note: main iterations 0–4 trained with device-dependent budgets (iter0 CPU 20 ep; iter1 GPU 8 ep; iter2 CPU 8 ep
  (fallback); iter3–4 GPU 8000-step cap) — documented in main/device_log.jsonl and dagger_log.json.

### iter 4 result (beta 0.0625; cuda:0, 4.9 min, 8000 steps) — val 50000–50099  [= end of the README recipe]
nominal 97/100 (79.7 steps), real_perturb 90/100 (85.9 steps). (exp_push run A iter 4: 97/100, 90/100.)
README-recipe curve (main): iter0 51/41 -> iter1 75/60 -> iter2 84/72 -> iter3 95/82 -> iter4 97/90.
17:30:39 parallel phase started (main iterations 5–7 beta 0 with 2 workers; seed1, seed2 from iteration 0 with 2 workers each).

### iter 5 result (beta 0, 200 pure-student rollouts seeds 15000–15199: 184/200 = 0.92 succeeded, 21.0k frames;
cuda:0 7.0 min, 8000 steps) — val 50000–50099: nominal 95/100 (77.2 steps), real_perturb 96/100 (94.1 steps).
Context (exp_push, read 17:33): their aux-weight-1.0 DAgger run B iter3 97/90 vs run A (aux 0.1) iter3 95/92, and a
from-scratch aux-1.0 retrain on run A's aggregate (P2) 195/200 + 186/200 vs run A iter6 199/200 + 189/200 -> no clear
DAgger-stage benefit of aux 1.0, so my frozen recipe keeps the default aux weight 0.1.

### iter 6 (beta 0, seeds 16000–16199: 187/200 = 0.935 student rollouts succeeded; cuda:0 6.4 min, 8000 steps)
val 50000–50099: nominal 99/100 (79.4), real_perturb 93/100 (92.0).
### val extension 50100–50199 (selection rule: candidates within 4 summed successes of the best) — learn.evaluate, 2 workers
| ckpt | nominal 50000–099 | nominal 50100–199 | real 50000–099 | real 50100–199 | total /400 |
|---|---|---|---|---|---|
| main iter5 | 95/100 | 99/100 | 96/100 | 93/100 | 383 |
| main iter6 | 99/100 | 100/100 | 93/100 | 96/100 | 388 |
(records in results/exp_stack_val.json, methods `dagger_iter5:main` / `dagger_iter6:main`, seeds [50100, 50199])

### iter 7 (beta 0, seeds 17000–17199: 192/200 = 0.96 student rollouts succeeded; cuda:0 5.5 min, 8000 steps)
val 50000–50099: nominal 100/100 (82.1), real_perturb 90/100 (82.0); extension 50100–50199: nominal 98/100 (77.1),
real_perturb 95/100 (82.1).

## 18:07 UTC — FINAL SELECTION (pre-registered rule, val seeds only)
50000–50099 sums: iter4 187, iter5 191, iter6 192, iter7 190 (iter0–3 lower) -> candidates within 4 of the best:
iter5, iter6, iter7 -> 200 eps/condition (50000–50199):
| ckpt | nominal /200 | real_perturb /200 | total /400 |
|---|---|---|---|
| main iter5 | 194 | 189 | 383 |
| **main iter6** | **199** | **189** | **388** |
| main iter7 | 198 | 185 | 383 |
Execution A/B on iter6 (val 50000–50099): n_exec=1 -> nominal 94/100, real 79/100 vs n_exec=2 99/100, 93/100 ->
keep n_exec=2 (checkpoint default). (`nexec1:main_iter6` records in results/exp_stack_val.json)
FROZEN: `bc` = exp/exp_stack/main/ckpt/iter0/ckpt_last.pt (n_exec 2); `bc_dagger` = exp/exp_stack/main/ckpt/iter6/ckpt_last.pt
(n_exec 2). Seed replicates will be tested at iteration 6 as well.

## 18:07–18:15 UTC — FINAL TEST (seeds 100000–100099, each model x condition run exactly once; learn.evaluate, 2 workers)
results/exp_stack_test.json (6 records, no errored episodes):
| method | ckpt | nominal | real_perturb | hard_perturb (held out) |
|---|---|---|---|---|
| bc | main/ckpt/iter0 | 53/100 (97.7 steps) | 44/100 (108.0) | 21/100 (157.9) |
| bc_dagger | main/ckpt/iter6 | 100/100 (80.1) | 90/100 (87.1) | 74/100 (150.5) |
Order: bc_dagger nominal, real -> bc nominal, real -> (everything frozen since 18:07) bc_dagger hard -> bc hard.
Same test seeds, baselines (results/baseline_*): rule_based 100/100 (233.4), 100/100 (237.8), 90/100 (255.1);
rule_based_front 100/100 (177.9), 73/100 (206.3), 19/100 (215.9).
-> bc_dagger: ties both rule-based controllers on nominal (100/100) at ~1/3 of rule_based's steps; beats
rule_based_front on real_perturb (90 vs 73) and hard_perturb (74 vs 19); does NOT beat the strong rule_based on
real_perturb (90 vs 100) or hard_perturb (74 vs 90).

### Failure modes of the selected bc_dagger (main iter6), val real_perturb 50000–50199 (diag_eval, reproduces 189/200)
`diag/iter6_real200.json`: 11 failures = no_grasp 7 (hovers at the pre-grasp pose, never closes), still_holding 3 (two
of them with red already centred on green, end xy offset 0.8 / 1.3 cm, gripper never opens = release failure; one
holding red off target), red_on_table 1. All 11 are 400-step timeouts (stuck), none is a placement-precision miss or
a knock-over. Evolution of the same diagnosis on 50000–50099: iter0 59 failures (no_grasp 21, red_on_table 18,
still_holding 17, ...) -> iter1 40 -> iter2 28 (no_grasp 20) -> iter6 (first half) 7.

## 18:18 UTC — housekeeping
- main is frozen and tested -> deleted its raw episode files (main/data/iter*/ep_*.npz, 1.2 GB: iter0 296 eps,
  iter1–4 150 each, iter5–7 200 each); kept collect_summary.json per iteration, dagger_log.json and all checkpoints.
- seed replicates: `seed_test.sh seed1|seed2` waits for iteration 6 of each replicate, stops the run (iteration 7 not
  needed), then evaluates iteration 6 once on the test seeds (nominal, real_perturb, hard_perturb) -> results/exp_stack_seeds.json.

## 18:28 UTC — training-seed replicates (step 4) — DONE
Both replicates ran the full frozen recipe on cuda:0 at every stage (no CPU fallback), 17:30–18:25, 2 env workers each.
Val (50 eps/cond, seeds 50000–50049; informational only, NOT used for selection), nominal/real successes of 50:
- seed1 (train seed 1, demos 10300–10599): it0 36/26, it1 40/33, it2 45/40, it3 49/46, it4 49/48, it5 49/50, it6 50/48
- seed2 (train seed 2, demos 10600–10899): it0 35/24, it1 36/40, it2 46/41, it3 48/44, it4 49/44, it5 50/45, it6 50/48
Both stopped after iteration 6 (seed_test.sh); iteration 6 evaluated once on test -> results/exp_stack_seeds.json:
| method | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| bc_dagger_seed1 (seed1/ckpt/iter6) | 99/100 (79.2) | 97/100 (91.7) | 67/100 (160.8) |
| bc_dagger_seed2 (seed2/ckpt/iter6) | 100/100 (80.2) | 93/100 (86.0) | 58/100 (147.7) |
| bc_dagger (main, train seed 0)     | 100/100 (80.1) | 90/100 (87.1) | 74/100 (150.5) |
Across the 3 training seeds: nominal 99–100, real_perturb 90–97 (mean 93.3), hard_perturb 58–74 (mean 66.3).
Raw episode files of seed1/seed2 deleted afterwards (checkpoints, logs, summaries kept); exp/exp_stack now ~350 MB.

## Summary for the report writer (18:30 UTC)
- Files: results/exp_stack_test.json (+ .md) = bc, bc_dagger (test); results/exp_stack_seeds.json (+ .md) =
  bc_dagger_seed1/2 (test); results/exp_stack_val.json = main per-iteration val + 50100–50199 extensions + n_exec A/B;
  results/exp_stack_seeds_val.json = replicate val curves (50 eps). Checkpoints: main/ckpt/iter0 (bc), main/ckpt/iter6
  (bc_dagger), seed1|seed2/ckpt/iter6. Per-iteration stats: main/dagger_log.json, main/device_log.jsonl.
- Wall time: main pipeline 16:01–18:02 (iteration 0 = 43.6 min incl. 37 min CPU BC; iterations 1–7 = 5–24 min each),
  selection + all 6 test cells 18:02–18:15; replicates 17:30–18:27 in parallel.
- Deviations from the learn/README stack recipe: 6 workers (later 2), 100 val eps, optimizer-step cap per DAgger
  iteration (8000 GPU / 5000 CPU), device per stage = whatever was free (logged); plus beta-0 iterations 5–7 with 200
  rollouts (exp_push finding). The README recipe alone (iteration 4) reached val 97/100, 90/100.
- Library issues hit (suggested fixes for learn/, not edited): (1) learn.train's end-of-epoch val pass (batch 256) is not
  covered by the CUDA-OOM fallback -> crash when other users fill the GPU mid-training; (2) pick_device checks free memory
  before the dataset is loaded, so the memory can be gone at CUDA init -> silent CPU fallback with GPU-sized settings;
  (3) learn.collect: a worker whose EGL device (fixed per process) is full fails every job it gets (60 s each) and those
  seeds are silently skipped (main lost 4/300 demos); re-queue or respawn would fix it.
