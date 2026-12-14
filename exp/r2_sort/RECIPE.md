# r2_sort — pre-registered fixed recipe (round 2, task sort)

Written 2026-12-01 ~21:40 UTC by agent r2_sort, BEFORE any round-2 sort training/collection was started.
Binding: SPEC.md "Round 2 pre-registration". After this file is written, only infrastructure (device, retries,
scheduling, data deletion) may change; every such change is logged in NOTES.md.

## Teacher
**v1 (round-1 teacher, `--expert-variant v1`, the default).** The teacher_v2 agent's final report (21:30 UTC) does NOT
recommend v2 ("teacher v2 works, but I do not recommend it as a fix for the deadlocks"; stack A/B iteration-2 pooled
v2 208/400 vs v1 216/400, Fisher p = 0.62). Per the task instructions the same fixed recipe is therefore trained with
v1. The method names stay the pre-registered round-2 names (`bc_v2`, `bc_dagger_v2`, `bc_dagger_v2_seed1`); "v2"
denotes the round-2 recipe, NOT teacher v2 (stated in every record's notes).

## Recipe (identical for both training runs except the seeds)
* Data: iteration 0 = 400 DART demos (actor dart, σ = 0.02 rad white noise on executed arm targets × U(0.5, 1.5) per
  episode, label = clean expert action), `--perturb mix` (even seed nominal, odd seed real()); failed demos dropped
  from training (library default). Images 96x128, all 3 cameras (front, left_wrist, right_wrist; sort default),
  stored as JPEG quality 80 (disk budget).
* iteration 0 = BC from scratch, 12 epochs (no step cap), batch 64, lr 3e-4 cosine, EMA 0.995, aux weight 0.1, default
  conv model, chunk 10, L1 (all library defaults). **bc_v2 = seed-0 run, iteration 0.**
* 6 DAgger iterations, β = 0.5, 0.25, 0, 0, 0, 0 (β = P(execute expert action) per step; β = 0 → pure student
  rollouts), 150 rollouts per iteration, every visited state labelled by the teacher, data aggregated over all
  iterations, warm start from the previous iteration, training capped at 4000 optimizer steps per iteration
  (`--epochs-per-iter 8 --iter-max-steps 4000`; the 4000 cap binds), aux weight 0.1, n_exec 2 (checkpoint default,
  also used for the student's rollouts).
* **Final model = LAST iteration (iter 6), `ckpt/iter6/ckpt_last.pt` (EMA weights). No checkpoint selection.**
* Validation for information only (never used for any decision): after every iteration, seeds 50000–50099,
  nominal + real_perturb, 100 episodes each → `results/r2_sort_val.json` (method `dagger_iter<i>:seed<k>`) and
  `<out>/dagger_log.json`.
* hard_perturb: never used for training, design or selection; only in the confirmatory evals of frozen models.

## Seeds (assigned training range 25000–29999; checked: all inside the range, pairwise disjoint, 2600 seeds)
| run | train seed (`--train.seed`) | demos (iter 0) | iter 1 | iter 2 | iter 3 | iter 4 | iter 5 | iter 6 |
|---|---|---|---|---|---|---|---|---|
| seed0 → bc_v2, bc_dagger_v2 | 0 | 25000–25399 | 26000–26149 | 27000–27149 | 25500–25649 | 26500–26649 | 27500–27649 | 28500–28649 |
| seed1 → bc_dagger_v2_seed1 | 1 | 29000–29399 | 26200–26349 | 27200–27349 | 25750–25899 | 26750–26899 | 27750–27899 | 28750–28899 |
(learn.dagger uses seeds `dagger_seed_base + 1000·i + [0,150)` for iteration i; the β schedule 0.5, 0.25, 0, 0, 0, 0
is not a geometric series, so each run is two invocations of the same code: iterations 0–2 with β0 = 0.5,
decay 0.5 and iterations 3–6 with β0 = 0; the second invocation uses another `--dagger-seed-base` so that
iterations 3–6 stay inside 25000–29999.)

## Exact commands (run from /home/qhhu/yushi/proj, `export MUJOCO_GL=egl`, PY=.venv/bin/python)
`exp/r2_sort/scripts/locked_dagger.py` = `python -m learn.dagger` (same tyro CLI, same code) whose collect/evaluate
calls hold an exclusive flock on `exp/r2_sort/workers.lock` (scheduling only: at most one 6-worker env pool of r2_sort
at a time). Driver: `bash exp/r2_sort/scripts/run_seed.sh <0|1>` (phase 1, phase 2, data deletion, confirmatory evals).

Common arguments (seed-0 run; seed-1 run: `--out-dir exp/r2_sort/seed1 --demo-seed-start 29000 --train.seed 1`):
```
COMMON="--task sort --out-dir exp/r2_sort/seed0 --num-workers 6 \
  --n-demos 400 --demo-actor dart --expert-variant v1 --demo-seed-start 25000 \
  --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix --jpeg-quality 80 \
  --iterations 6 --rollouts-per-iter 150 --epochs-per-iter 8 --iter-max-steps 4000 --warm-start \
  --train.epochs 12 --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed 0 \
  --train.device auto --train.num-threads 8 \
  --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_sort_val"
# phase 1: iterations 0-2 (iter1 beta 0.5, iter2 beta 0.25)
$PY exp/r2_sort/scripts/locked_dagger.py $COMMON --dagger-seed-base 25000 --beta0 0.5 --beta-decay 0.5 --start-iter 0 --stop-iter 2
# phase 2: iterations 3-6 (beta 0)
$PY exp/r2_sort/scripts/locked_dagger.py $COMMON --dagger-seed-base 22500 --beta0 0.0 --beta-decay 0.5 --start-iter 3 --stop-iter 6
```
seed-1 run: phase 1 `--dagger-seed-base 25200`, phase 2 `--dagger-seed-base 22750`.
`--train.device auto` = GPU only if ≥ 1.7 GB free (allocator cap ~1.1 GB), otherwise CPU (8 threads).

## Confirmatory evaluation (each frozen model × condition exactly once, after the run is final)
Models: `bc_v2` = `exp/r2_sort/seed0/ckpt/iter0/ckpt_last.pt`; `bc_dagger_v2` = `exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt`;
`bc_dagger_v2_seed1` = `exp/r2_sort/seed1/ckpt/iter6/ckpt_last.pt`. Conditions nominal, real_perturb, hard_perturb.
Seeds 100100–100199 (100 episodes), CPU inference with 1 torch thread per worker, 6 workers, n_exec 2 (ckpt default).
```
flock exp/r2_sort/workers.lock env PROX_DIR=$PWD/exp/r2_sort/prox/<method>_sort_<cond> \
  $PY exp/confirm_eval/tools/run_learned.py --policy learned --ckpt $PWD/<ckpt> --task sort --condition <cond> \
  --seed-start 100100 --num-episodes 100 --num-workers 6 --out-json $PWD/results/r2_sort_confirm.json \
  --method <method> --notes "..."
```
`run_learned.py` (confirm_eval's tool, used read-only) = `learn.evaluate` with the same CLI, run from the round-1 code
snapshot (its learned-policy path — learn/{evaluate learned path, policy, models, dataset, common, train}.py,
so101sim/env.py — is byte-identical to the shared tree that trains these models; only teacher-v2 additions differ),
plus evaluator-side arm–arm proximity side files (SPEC round 2 item 5; `--out-json` instead of `--name` because the
snapshot's results dir is not proj/results). Collision-adjusted success = success AND arms never closer than 1 cm
(mesh-surface distance), reported next to raw success. Order: bc_dagger_v2 (nominal, real, hard), bc_v2 (same), then
bc_dagger_v2_seed1. Markers `exp/r2_sort/markers/confirm_<method>_<cond>.started/.done`: a started cell is never re-run.
Deadlines: seed-0 results by 00:45 UTC; the seed-1 run's evals are skipped entirely if it is not final by 00:58 UTC.

## Resources / scheduling (infrastructure)
≤ 6 env workers in total (one pool at a time via the lock), one training process at a time (8 torch threads; the
seed-1 run starts after the seed-0 run's raw data is deleted, because one sort run needs ~2.1–2.3 GB of JPEG data and
the budget is 3 GB). Raw episode data of a run is deleted right after its iteration-6 training (checkpoints, logs,
collect summaries kept).
