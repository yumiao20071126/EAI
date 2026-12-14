# r2_lift: pre-registered fixed recipe (round 2, task lift)

Written 2026-12-01 21:35 UTC, BEFORE any round-2 training, data collection or evaluation by r2_lift.
After launch this file is not changed except for infrastructure notes (device, threads, worker count, retries of
crashed/EGL-failed steps), which are logged with timestamps in `NOTES.md`.

## Teacher
**v1** (round-1 privileged expert, `make_expert("lift")`, the default; flag `--expert-variant v1` passed explicitly).
Reason: the teacher_v2 agent's final report (21:30 UTC) does NOT recommend v2 ("teacher v2 works, but I do not
recommend it as a fix for the deadlocks"; stack A/B pooled v2 208/400 vs v1 216/400, Fisher p = 0.62). The task
instruction for that case: train with v1 under the same fixed recipe and say so. The method names below keep the
round-2 names (`bc_v2`, `bc_dagger_v2`, `bc_dagger_v2_seed1`); here "v2" means "round-2 pre-registered recipe",
NOT "teacher v2".

## Fixed recipe (identical for both training seeds; only seeds differ)
- Data: `--perturb mix` (odd seeds `PerturbConfig.real()`, even seeds nominal); never hard_perturb.
- Iteration 0: 300 DART demos (`--demo-actor dart`, sigma 0.02 rad white noise x U(0.5, 1.5) per episode,
  label = clean v1 expert action); failed demos dropped (library default) -> BC from scratch, 20 epochs.
  **bc_v2 = iteration-0 checkpoint of the seed-0 run.**
- Iterations 1-6: 200 rollouts each, beta = 0.5, 0.25, 0, 0, 0, 0 (beta = P(execute expert action) per step;
  beta 0 = pure student), every visited state relabelled by the v1 expert, all data aggregated, warm start from the
  previous iteration, `--epochs-per-iter 8` capped at `--iter-max-steps 6000` optimizer steps.
- Training: library defaults otherwise (conv encoder 32/32/64/64, spatial softmax + avg pool, chunk K = 10,
  `mask_student` chunk targets, L1, batch 64, lr 3e-4 cosine, EMA 0.995, augmentation defaults),
  aux weight 0.1 (`--train.aux-weight 0.1`), cameras front + right_wrist (lift default), 96x128 images,
  JPEG q90, execution n_exec 2 (`--train.default-n-exec 2`, also passed explicitly at evaluation).
- **Final model = LAST iteration (iter 6), no checkpoint selection.** Validation (seeds 50000-50099, 100 episodes x
  {nominal, real_perturb} after every iteration) is logged for information only.

## Seeds (assigned training range 5000-9999; nothing outside it)
The library's DAgger loop uses seeds `dagger_seed_base + 1000*i + [0, 200)` for iteration i, and its beta schedule is
`beta0 * beta_decay**(i-1)`. To get beta 0.5, 0.25, 0, 0, 0, 0 inside 5000-9999, each run is executed as two segments
of the unmodified `learn.dagger` loop (resumable; segment B aggregates data/iter0..i and warm-starts from iter i-1 exactly
like an uninterrupted run): segment A = iterations 0-2 (beta0 0.5, decay 0.5), segment B = iterations 3-6 (beta0 0).

| run | train seed | demos (iter 0) | iter 1 (beta .5) | iter 2 (beta .25) | iter 3 | iter 4 | iter 5 | iter 6 |
|---|---|---|---|---|---|---|---|---|
| s0 (`bc_v2`, `bc_dagger_v2`) | `--train.seed 0` | 5000-5299 | 6000-6199 | 7000-7199 | 5400-5599 | 6400-6599 | 7400-7599 | 8400-8599 |
| s1 (`bc_dagger_v2_seed1`) | `--train.seed 1` | 5600-5899 | 6200-6399 | 7200-7399 | 6600-6799 | 7600-7799 | 8600-8799 | 9600-9799 |

(s0: segment A `--dagger-seed-base 5000`, segment B `--dagger-seed-base 2400`; s1: 5200 and 3600.) No overlap between
any two blocks; all < 50000.

## Exact training commands (driver: `exp/r2_lift/scripts/run_seed.sh s0|s1`, run from /home/qhhu/yushi/proj)
```bash
export MUJOCO_GL=egl; PY=/home/qhhu/yushi/proj/.venv/bin/python
COMMON="--task lift --out-dir exp/r2_lift/$RUN --num-workers $NW --n-demos 300 --demo-actor dart --expert-variant v1 \
  --demo-seed-start $DEMO --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix \
  --iterations 6 --rollouts-per-iter 200 --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 6000 --warm-start \
  --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed $TSEED --train.device $DEV --train.num-threads $NT \
  --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_lift_val_$RUN"
# segment A: iterations 0-2
$PY -m learn.dagger $COMMON --dagger-seed-base $BASE_A --beta0 0.5 --beta-decay 0.5 --stop-iter 2
# segment B: iterations 3-6
$PY -m learn.dagger $COMMON --dagger-seed-base $BASE_B --beta0 0.0 --beta-decay 0.5 --start-iter 3
```
s0: RUN=s0 TSEED=0 DEMO=5000 BASE_A=5000 BASE_B=2400; s1: RUN=s1 TSEED=1 DEMO=5600 BASE_A=5200 BASE_B=3600.
Infrastructure (may change, logged): NW = env workers per run (3 each when both runs are active, total <= 6),
NT = torch threads per run (4 each, total <= 8), DEV = auto (GPU only if >= 1.7 GB free, ~1.1 GB cap; else CPU).

## Confirmatory evaluation (once per model x condition; driver `exp/r2_lift/scripts/confirm.sh`)
Models: `bc_v2` = `exp/r2_lift/s0/ckpt/iter0/ckpt_last.pt`; `bc_dagger_v2` = `exp/r2_lift/s0/ckpt/iter6/ckpt_last.pt`;
`bc_dagger_v2_seed1` = `exp/r2_lift/s1/ckpt/iter6/ckpt_last.pt`. Run only when the respective run is final.
```bash
$PY -m learn.evaluate --policy learned --ckpt <ckpt> --task lift --condition <nominal|real_perturb|hard_perturb> \
   --seed-start 100100 --num-episodes 100 --num-workers <=6 --device cpu --n-exec 2 \
   --name r2_lift_confirm --method <bc_v2|bc_dagger_v2|bc_dagger_v2_seed1> --notes "..."
```
CPU inference, 1 torch thread per worker (learn.evaluate default inside workers), env images 96x128 native at the
checkpoint's cameras. A marker file `exp/r2_lift/markers/confirm_<method>_<condition>` is created before each run and
prevents any second evaluation; evaluations are serialized with `flock` (single writer of results/r2_lift_confirm.json).
Deadlines: seed 0 by 00:45 UTC, seed 1 by 01:15 UTC (skipped and reported as not done if it cannot finish).
hard_perturb is never used for training, design or selection.

## What is NOT done
No checkpoint/iteration selection, no n_exec selection, no re-runs of a confirmatory cell, no use of round-1 test seeds
100000-100099, no training on validation or confirmatory seeds.
