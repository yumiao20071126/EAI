# r2_stack — pre-registered fixed recipe (written 2026-12-01 21:38 UTC, BEFORE any round-2 training)

Agent r2_stack, task **stack**, training-seed range 15000–19999. Binding: SPEC.md "Round 2 pre-registration".
After this file is written, nothing below changes except infrastructure (device, worker/thread counts, retries),
and every such change is logged in `NOTES.md`.

## Teacher
**Teacher v1** (`--expert-variant v1`, the library default, for the demos AND every DAgger relabel).
Reason: the teacher_v2 agent's final report (21:30 UTC) does NOT recommend v2 ("teacher v2 works, but I do not
recommend it as a fix for the deadlocks"; stack A/B −2.0 points pooled, p = 0.62). My instructions: if it does not
recommend v2, train with v1 under the same fixed recipe and say so. `so101sim/EXPERT_V2_READY` exists but is not used.
The pre-registered method names are kept (`bc_v2`, `bc_dagger_v2`, `bc_dagger_v2_seed1` = round-2 students); every
record's `notes` states "teacher v1".

## Fixed recipe (identical for both training runs except train seed and data seeds)
- Observation/model: library defaults — cameras front + right_wrist, 96x128 native render, conv encoder
  (32,32,64,64), spatial-softmax + avg pool, proprio MLP, chunk K = 10, L1 loss, EMA 0.995, batch 64, lr 3e-4 cosine
  (warmup 300, min 5 %), weight decay 1e-4, default augmentation, `mask_student` chunk targets, failed DART demos
  dropped, auxiliary privileged loss weight **0.1** (default aux keys). Execution **n_exec = 2** (checkpoint default).
- Iteration 0: **300 DART demos** (σ = 0.02 rad white noise × U(0.5, 1.5) per episode, label = clean expert action),
  `--perturb mix` (odd seeds real(), even seeds nominal) → **BC from scratch, 20 epochs**. This checkpoint = `bc_v2`.
- Iterations 1–6: **β = 0.5, 0.25, 0, 0, 0, 0** (β = 0 → pure student rollouts), **200 rollouts** per iteration,
  perturb mix, every visited state relabelled by teacher v1, data aggregated over all iterations, **warm start** from
  the previous iteration, 8 epochs over the aggregate (library default) **capped at 6000 optimizer steps** per iteration.
- **Final model = iteration 6 (`ckpt/iter6/ckpt_last.pt`, EMA weights). No checkpoint selection of any kind.**
- Validation after every iteration on seeds 50000–50099 × {nominal, real_perturb} (100 episodes each, CPU inference,
  1 thread/worker) — logged for information only, never used for any decision. hard_perturb is never used before
  the models are final.

## Seeds (all training seeds inside 15000–19999)
| run | train seed | iter-0 demos | iter 1 | iter 2 | iter 3 | iter 4 | iter 5 | iter 6 |
|---|---|---|---|---|---|---|---|---|
| `seed0` | 0 | 15000–15299 | 15300–15499 | 15500–15699 | 15700–15899 | 15900–16099 | 16100–16299 | 16300–16499 |
| `seed1` | 1 | 17000–17299 | 17300–17499 | 17500–17699 | 17700–17899 | 17900–18099 | 18100–18299 | 18300–18499 |

`learn.dagger` collects iteration i on seeds `dagger_seed_base + 1000·i + [0, n)`; a 1000-seed stride cannot fit 7
blocks into my 5000-seed range, so the driver calls `learn.dagger` once per iteration (`--start-iter i --stop-iter i`)
with `--dagger-seed-base = block_start(i) − 1000·i` and `--beta0 β_i --beta-decay 1.0` (so β_i is exact). The
resulting seeds are verified from each `data/iter<i>/collect_summary.json` (`config.seed_start`).

## Commands
Driver: `exp/r2_stack/run_recipe.sh <run> <train_seed> <block_start>` (resumable; per iteration it sources
`exp/r2_stack/res_<run>.env` for the infrastructure-only knobs NW = env workers, NT = torch threads, and retries a
failed iteration up to 4 times — e.g. EGL / CUDA-OOM crashes; finished episodes/trainings are skipped on retry).
```bash
cd /home/qhhu/yushi/proj && export MUJOCO_GL=egl
nohup bash exp/r2_stack/run_recipe.sh seed0 0 15000 > exp/r2_stack/seed0.log 2>&1 &
nohup bash exp/r2_stack/run_recipe.sh seed1 1 17000 > exp/r2_stack/seed1.log 2>&1 &
```
Each iteration i runs exactly (β_i, BASE_i as above; NW/NT from the env file; same for both runs):
```bash
.venv/bin/python -m learn.dagger --task stack --out-dir exp/r2_stack/<run> --num-workers $NW \
  --n-demos 300 --demo-actor dart --expert-variant v1 --demo-seed-start <block_start> \
  --noise-std 0.02 --noise-corr 0.0 --noise-scale-range 0.5 1.5 --perturb mix \
  --iterations 6 --rollouts-per-iter 200 --beta0 $BETA_i --beta-decay 1.0 --dagger-seed-base $BASE_i \
  --epochs-per-iter 8 --iter-max-steps 6000 --warm-start \
  --train.epochs 20 --train.aux-weight 0.1 --train.default-n-exec 2 --train.seed <train_seed> \
  --train.device auto --train.num-threads $NT \
  --val-seed-start 50000 --val-episodes 100 --val-conditions nominal real_perturb --results-name r2_stack_val \
  --start-iter $i --stop-iter $i
```
Validation records: `results/r2_stack_val.json` (methods `dagger_iter<i>:<run>`), per-iteration summary
`exp/r2_stack/<run>/dagger_log.json`.

## Confirmatory test (seeds 100100–100199, each frozen model × condition exactly ONCE)
Models: `bc_v2` = `seed0/ckpt/iter0/ckpt_last.pt`; `bc_dagger_v2` = `seed0/ckpt/iter6/ckpt_last.pt`;
`bc_dagger_v2_seed1` = `seed1/ckpt/iter6/ckpt_last.pt`. Run by `exp/r2_stack/confirm.sh <run> <iter> <method>`
(once-markers in `exp/r2_stack/markers/`; refuses to re-run a cell), conditions in the order nominal, real_perturb,
hard_perturb:
```bash
.venv/bin/python -m learn.evaluate --policy learned --ckpt exp/r2_stack/<run>/ckpt/iter<i>/ckpt_last.pt --task stack \
  --condition <cond> --seed-start 100100 --num-episodes 100 --num-workers $NW --device cpu --n-exec 2 \
  --name r2_stack_confirm --method <method> --notes "..."
```
(CPU inference, 1 torch thread per worker — `learn.evaluate` workers always use 1 thread.)
