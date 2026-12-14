# learn/ — privileged-teacher → RGB-student distillation (DART + action chunking + DAgger)

Owner: learning agent. Status: **READY** (end-to-end verified on `so101sim` lift; all numbers below are measured).

```
learn/
  collect.py   parallel expert-labelled rollouts (expert | dart | student | mixture), 1 npz per episode
  dataset.py   ChunkDataset (obs_t -> K expert actions), Normalizer, GPU/CPU image augmentation
  models.py    multi-view encoder (small conv | ResNet18-trunc) + spatial-softmax/avg pooling + proprio MLP -> K x 12
  train.py     tyro CLI trainer (EMA, cosine LR, warm start, aux privileged loss, json/png logs, GPU w/ CPU fallback)
  policy.py    LearnedPolicy(ckpt): reset(); get_action(obs) -> float32[h,12]   (course dummy_eval interface)
  evaluate.py  parallel closed-loop eval of learned / expert / any module:factory policy -> proj/results/<name>.json
  dagger.py    full loop: demos -> BC -> [student rollouts w/ beta mixing -> expert relabel -> aggregate -> retrain] x M
  viz.py       data stats + contact sheet of an episode
  mock_env.py  tiny SPEC-API mock (unit tests: python -m learn.tests.test_mock)
```
Run everything from `/home/qhhu/yushi/proj` with `export MUJOCO_GL=egl` and `PY=/home/qhhu/yushi/proj/.venv/bin/python`.
Every module has `--help` (tyro). Nested options use dots, e.g. `--train.model.encoder resnet18`, `--train.aug.shift-pad 0`.

## 1. One command per task (recommended recipe)

> Status: **validated on lift** (section 2b: val 100/100 nominal and 100/100 real_perturb on all 100 val seeds; ≈10 min
> wall with GPU training). stack/sort use the same pipeline (expert/DART measured in section 3) but were not trained by me.
> On CPU (GPU often full) training is ~5-6x slower: budget ≈ 1 h for lift, ≈ 1.5–2 h for stack; for sort use the lighter
> variant below (3 cameras, ~3x longer episodes).

```bash
cd /home/qhhu/yushi/proj && export MUJOCO_GL=egl
# lift (right arm; cameras front + right_wrist)
$PY -m learn.dagger --task lift  --out-dir exp/<you>/lift  --n-demos 300 --iterations 4 --rollouts-per-iter 150 \
    --train.epochs 20 --epochs-per-iter 8 --val-episodes 50 --results-name <you>_lift_val
# stack (right arm; front + right_wrist)
$PY -m learn.dagger --task stack --out-dir exp/<you>/stack --n-demos 300 --iterations 4 --rollouts-per-iter 150 \
    --train.epochs 20 --epochs-per-iter 8 --val-episodes 50 --results-name <you>_stack_val
# sort (both arms; all 3 cameras by default -> ~1.6x slower training per frame, ~3x longer episodes) - lighter variant
$PY -m learn.dagger --task sort  --out-dir exp/<you>/sort  --n-demos 200 --iterations 3 --rollouts-per-iter 100 \
    --train.epochs 12 --iter-max-steps 4000 --val-episodes 50 --results-name <you>_sort_val
```
* Iteration 0 = DART demos (`--demo-actor dart`, σ=0.02 rad white noise on executed arm targets × U(0.5,1.5) per episode,
  label = clean expert action) under `--perturb mix` (odd seeds `real()`, even seeds nominal; domain randomization).
* Iteration i ≥ 1: student rollouts with β_i = `beta0 * beta_decay**(i-1)` (defaults 0.5, 0.5) on fresh train seeds
  (`dagger_seed_base + 1000*i + [0,n)`), every visited state labelled by the expert, data aggregated, warm-start retrain
  (`--epochs-per-iter` epochs over the aggregate, or cap with `--iter-max-steps`).
* After every iteration: closed-loop val eval on seeds 50000.. (`--val-episodes`, both conditions by default) appended to
  `proj/results/<results-name>.json` and summarized in `<out-dir>/dagger_log.json` (per-stage times, success, disk).
* Resumable: rerun the same command (existing episodes are skipped; finished trainings have a `DONE` marker).
  `--start-iter/--stop-iter` run a subset. Checkpoints: `<out-dir>/ckpt/iter<i>/ckpt_last.pt` (~8 MB each, EMA weights).
* **What to run / pick** (please follow, so all agents report comparable numbers):
  - iterations: 4 DAgger iterations after BC (lift saturates already at iter 1; stack/sort should benefit more).
  - execution: keep the checkpoint default `n_exec=2` (section 2 sweep; do NOT use ACT-style temporal ensembling).
  - checkpoint: always `ckpt/iter<i>/ckpt_last.pt` (EMA weights; this is what the val evals use). Ignore `ckpt_best.pt`
    (lowest val *loss* is not best closed-loop success). Pick the iteration `i` with the highest val success summed over
    nominal + real_perturb (`<out-dir>/dagger_log.json` or `proj/results/<you>_<task>_val.json`); if tied (e.g. saturated),
    re-evaluate the tied candidates on all 100 val seeds (`--seed-start 50000 --num-episodes 100`) and then prefer the later
    iteration. Selection uses ONLY val seeds 50000–50099; the test seeds are evaluated once, after selection.
* Final test (never tune on it): seeds 100000–100099, both conditions:
```bash
for c in nominal real_perturb; do $PY -m learn.evaluate --policy learned --ckpt exp/<you>/lift/ckpt/iter<i>/ckpt_last.pt \
   --task lift --condition $c --seed-start 100000 --num-episodes 100 --name <you>_lift_test --method "<your method name>"; done
```
  (`--name` appends a record to `proj/results/<name>.json`; use `--no-append` to overwrite.)
* **Held-out stress test `hard_perturb`** (alias `hard`, = `PerturbConfig.hard()`; EVALUATION ONLY — it is not in the
  training `mix` distribution nor in dagger's default val conditions). Available once `proj/so101sim/HARD_READY` exists
  (before that `learn.evaluate --condition hard_perturb` stops immediately with a clear error and writes nothing):
```bash
$PY -m learn.evaluate --policy learned --ckpt <selected ckpt> --task lift --condition hard_perturb \
   --seed-start 100000 --num-episodes 100 --name <you>_lift_test --method "<your method name>"
```

## 2. Measured smoke test (lift, READY sim, 2026-12-01)

`$PY -m learn.dagger --task lift --out-dir exp/learn_smoke/lift --n-demos 100 --iterations 1 --rollouts-per-iter 100
 --beta0 0.5 --val-episodes 20 --train.epochs 15 --epochs-per-iter 6 --results-name learn_smoke_lift_val`

| stage | what | wall time | result |
|---|---|---|---|
| iter 0 collect | 100 DART demos (mix), 8 workers | 8 s | expert succ 92/100 (8 noisy failures dropped), 9.9k frames, 71 MB |
| iter 0 train | 15 epochs, 7.2k frames, GPU (cuda:0, <1.1 GB) | 0.6 min | val L1 0.26 (normalized) |
| iter 0 val | 20 val seeds × 2 conditions | 13 s | **nominal 18/20 (0.90), real_perturb 11/20 (0.55)** |
| iter 1 collect | 100 rollouts, β=0.5 | 8 s | 100/100, 4.9k frames, 35 MB |
| iter 1 train | 6 epochs warm start on 12.4k frames, CPU (GPU was full) | 2.0 min | |
| iter 1 val | 20 val seeds × 2 conditions | 9 s | **nominal 19/20 (0.95), real_perturb 17/20 (0.85)** |

Execution-mode sweep of the iter-1 checkpoint, 50 val seeds (50000–50049) each (`proj/results/learn_smoke_lift_exec_sweep.json`):

| mode | nominal | real_perturb |
|---|---|---|
| n_exec=1 (re-plan every step) | 0.86 | 0.80 |
| **n_exec=2 (default)** | **0.90** | **0.80** |
| n_exec=4 | 0.90 | 0.68 |
| n_exec=8 | 0.50 | 0.42 |
| temporal ensemble (ACT, te_m=0.1) | 0.62 | 0.42 |
| temporal ensemble newest-weighted (te_m=-0.3, te_window=4) | 0.88 | 0.74 |

→ keep `n_exec=2` (checkpoint default); ACT-style ensembling averages stale predictions and lags this fast expert.

## 2b. Measured recipe validation (lift, READY sim, 2026-12-01)

`$PY -m learn.dagger --task lift --out-dir exp/learn_smoke/lift_recipe --n-demos 300 --iterations 4 --rollouts-per-iter 150
 --train.epochs 20 --epochs-per-iter 8 --val-episodes 50 --results-name learn_recipe_lift_val`  (all trainings ran on cuda:0)

| iter | β | collected (succ) | train frames | collect / train / eval time | val nominal (50) | val real_perturb (50) |
|---|---|---|---|---|---|---|
| 0 (BC on DART demos) | – | 300 demos, 21.7k frames (0.99) | 20.8k | 16 s / 116 s / 9 s | **48/50** | **48/50** |
| 1 | 0.5 | 150 rollouts (1.00) | 27.3k | 8 s / 62 s / 8 s | 50/50 | 50/50 |
| 2 | 0.25 | 150 (1.00) | 33.8k | 9 s / 79 s / 9 s | 50/50 | 50/50 |
| 3 | 0.125 | 150 (1.00) | 40.5k | 9 s / 89 s / 9 s | 50/50 | 50/50 |
| 4 | 0.0625 | 150 (0.99) | 47.4k | 10 s / 149 s / 15 s | 50/50 | 50/50 |

Total ≈ 10 min wall, 427 MB disk (data + 5 checkpoints). All 100 val seeds (50000–50099,
`proj/results/learn_recipe_lift_val100.json`): iter 1 → nominal 100/100, real_perturb 99/100; **iter 4 → 100/100 and 100/100**.
Compare the 100-demo smoke run (section 2): 18/20 and 11/20 after BC — **demo count matters more than anything else**;
use ≥ 300 demos. Reference checkpoint: `exp/learn_smoke/lift_recipe/ckpt/iter4/ckpt_last.pt` (not evaluated on test seeds by me).
Its aggregated dataset (`exp/learn_smoke/lift_recipe/data/iter0..4`, 47k frames, 427 MB) can serve as a fixed dataset for
model/encoder ablations on lift (`--data-dirs` all five dirs); it may be deleted if disk gets tight.
Remaining failure mode seen with small data (100 demos) under real_perturb: the gripper ends 1–2 cm off the cube (front-camera
extrinsic error) and hovers/pushes instead of backing off and re-centering with the wrist view; more data + DAgger fixed it on lift.

## 3. Runtime / disk reference (measured)

* Sim: ~540 steps/s/process with the expert at 96x128. Collection of 100 lift demos with 8 workers ≈ 8 s; collection is never
  the bottleneck — training is.
* Training throughput (batch 64, default model, 2 views): **CPU 8 threads ≈ 480–580 samples/s** (≈ 0.11–0.13 s/step incl.
  augmentation); 3 views ≈ 330 samples/s; ResNet18 (layer2) 2 views ≈ 180 samples/s on CPU (use only on GPU).
  **GPU ≈ 3000 samples/s** (data loading bound). `--train.device auto` uses a GPU only if ≥ 1.7 GB is free (others occupy the
  GPUs), caps the allocator so the process stays < ~1.1 GB, falls back to CPU on OOM. DAgger trains in a subprocess so
  the CUDA context is released before collection/eval.
  Rule of thumb on CPU: 50k frames × 20 epochs ≈ 30–35 min (2 views) / ≈ 50 min (3 views).
* Episode lengths (expert, steps @20 Hz): lift 44, stack 76, sort 151; with DART σ=0.02: 63–79 / 126 / 245.
  Expert success with DART σ=0.02 (48 eps, mix): lift 98–100 %, stack 92 %, sort 94 % (σ=0.01: 100 % on all).
* Disk (JPEG q90 at 96x128): ≈ 7 KB/frame for 2 cameras (5.7 nominal, 8.6 with `real()` pixel noise), ≈ 10–11 KB/frame for 3.
  Per 100 episodes: lift demos 35–70 MB, stack 55–95 MB, sort 150–265 MB (3 cams). 4 GB budget ⇒ thousands of episodes.
  Full lift recipe (300 demos + 4×150 rollouts) = 427 MB. Failing student rollouts run to `max_steps` (sort: 600 steps ×
  3 cams ≈ 6.6 MB each), so watch `du -sh` on sort; `--jpeg-quality 80` and fewer `--rollouts-per-iter` reduce disk; old
  `data/iter*` dirs can be deleted after the final training (checkpoints are self-contained).
* RAM: images stay JPEG-compressed in memory and are decoded per batch (4 threads) → ~1 GB per 100k frames.
* Eval: 20 episodes ≈ 5–10 s (lift) with 8 workers.

## 4. Individual stages

```bash
# collect (actors: expert | dart | student | mixture); perturb: none | real | mix; resumable (skips existing ep_*.npz)
$PY -m learn.collect --task lift --out-dir exp/<you>/data/demo --actor dart --num-episodes 300 --seed-start 0 --perturb mix
$PY -m learn.collect --task lift --out-dir exp/<you>/data/d1 --actor mixture --beta 0.5 --student-ckpt <ckpt> \
    --num-episodes 150 --seed-start 11000
# train (any number of data dirs; warm start with --init-ckpt)
$PY -m learn.train --data-dirs exp/<you>/data/demo exp/<you>/data/d1 --out-dir exp/<you>/ckpt/bc --epochs 20
# evaluate (learned | expert | module:factory); videos optional
$PY -m learn.evaluate --policy learned --ckpt exp/<you>/ckpt/bc/ckpt_last.pt --task lift --condition real_perturb \
    --seed-start 50000 --num-episodes 50 --name <you>_lift_val --video-dir exp/<you>/videos --num-videos 4
$PY -m learn.evaluate --policy expert --task stack --condition nominal --num-episodes 20      # privileged upper bound
$PY -m learn.evaluate --policy mypkg.mymod:make_policy --policy-kwargs '{"horizon": 1}' --task sort ...
# inspect data
$PY -m learn.viz --data-dir exp/<you>/data/demo
```
Factory policies get `factory(task=..., **kwargs)`; if the object has `bind_env(env)` it is called before every `reset()`
(for controllers that need e.g. `env.unwrapped.camera_params`). Evaluation follows `dummy_eval.py` exactly: the whole
returned action sequence is executed, the episode ends on terminated/truncated.

Python use (scripts that start worker pools must have an `if __name__ == "__main__":` guard — pools use `spawn`):
```python
import sys; sys.path.insert(0, "/home/qhhu/yushi/proj")
from learn.policy import LearnedPolicy
pol = LearnedPolicy("exp/<you>/lift/ckpt/iter4/ckpt_last.pt")   # n_exec / temporal_ensemble / device overrides
pol.reset(); actions = pol.get_action(obs)                       # float32[n_exec, 12] absolute joint targets
```
`obs` may contain full-resolution 480x640 images (resized with cv2.INTER_AREA) or already-reduced ones; the single-arm course
format (`images["wrist"]`) is mapped to the wrist camera. The task id is parsed from `obs["prompt"]` (for task-conditioned models).
Note: the sim renders 96x128 natively (not by downsampling 480x640). Evaluation uses the env at the checkpoint's resolution
by default (identical to training). If a policy must consume 480x640 frames, collect with `--render-full-res` so training
images go through the same INTER_AREA path (`learn.evaluate --full-res` tests that path).

## 5. Method details / options worth ablating

* **Observation**: per-camera images at 96x128 (`DEFAULT_CAMERAS`: lift/stack `front,right_wrist`; sort all three) +
  12-d measured joint state (normalized). `--cameras` / `--train.data.cameras` to ablate (e.g. front only, wrist only).
* **Action**: chunk of K=10 future expert actions; arm joints as *delta from the current measured state* (the expert's
  commands are "current true joints + bounded step" + calibration offset, so these labels are calibration-offset invariant),
  gripper absolute; per-(k, joint) mean/std normalization; L1 loss; EMA(0.995) weights for inference.
* **Chunk labels on student data** (`--train.data.chunk-target`): `mask_student` (default) trains chunk element k ≥ 1 only if
  no student-executed step lies in [t, t+k-1] (otherwise the target would contain the student's own motion);
  `realized` = plain a_{t+k} − s_t; `integrated` = Σ expert deltas (leads the real motion by the servo lag).
* **Model** (`--train.model.*`): default per-view conv (32,32,64,64; strides 2,2,1,1; GroupNorm) → spatial-softmax
  32 keypoints + global avg-pool → 128-d per view; proprio MLP 128; trunk 3×512 (LayerNorm, GELU, dropout 0.1); 0.99 M params.
  `--train.model.encoder resnet18 --train.model.resnet-layers 2` = ImageNet-pretrained ResNet18 up to layer2 (frozen BN) — GPU only.
  `--train.model.shared-encoder`, `--train.model.view-dropout 0.1`, `--train.model.task-cond` (one-hot from the prompt;
  for multi-task training on dirs of several tasks collected with the same `--cameras`).
* **Auxiliary loss** (`--train.aux-weight 0.1`, keys `--train.data.aux-keys`): regress privileged red/green cube positions,
  ee positions and grasp flags from the shared features (training only; free at test time). `--train.aux-weight 0` to ablate.
* **Augmentation** (`--train.aug.*`): random shift ±6 px (covers ~2 cm front-camera extrinsic error), brightness/contrast/
  saturation ±0.25, random 3×3 colour mixing ±0.06 (one fused affine per image); pixel noise off by default (real() has it).
* **Execution** (`policy_defaults` in ckpt, overridable): `n_exec=2`; `--temporal-ensemble True --te-m -0.3 --te-window 4`.
* **DART**: `--noise-std` (0.02), `--noise-corr` (0 = white; this expert integrates executed noise, so σ ≥ 0.04 or correlated
  noise makes it fail often), `--noise-scale-range` (0.5,1.5). Failed `expert`/`dart` episodes are dropped from training
  by default (`--train.data.no-drop-failed-demos` keeps their states — labels are still valid); student/mixture
  episodes are always kept.

## 6. Data format (`ep_<seed>.npz`, one per episode)

`jpg_<cam>` uint8 bytes + `jpg_<cam>_off` int64[T+1] offsets (or `img_<cam>` uint8[T,H,W,3] with `--img-format raw`),
`state` f32[T,12] measured joints, `expert_action` f32[T,12] (label), `action` f32[T,12] (executed), `src` u8[T] (1 = student
acted), `aux` f32[T,A] + `aux_keys`/`aux_sizes` (flattened `info["priv"]`), `success`, `success_step`, `steps`, `seed`, `task`,
`prompt`, `perturb` ("none"/"real"), `actor`, `beta`, `noise_std`, `cameras`. `collect_summary.json` per directory.
Frame t holds the observation *before* action t. Images are RGB.

## 7. Caveats

* Val numbers with 20 episodes have ±10 % standard error — use ≥ 50 val episodes to compare variants.
* The biggest gap is `real_perturb` (front-camera extrinsic error, joint offsets, lighting): DAgger under `--perturb mix`
  closed most of it in the smoke test (0.55 → 0.85 on 20 seeds); more demos / iterations should help further.
* Robot-robot collisions are disabled in the sim (see so101sim/README.md).
* GPU memory is shared and scarce; sim workers pick the GPU with most free memory for EGL and retry env creation
  (see `SIM_ISSUES.md`). If a run dies with EGL errors, just rerun (resumable).

## 8. Teacher variant `--expert-variant` (round 2, added by agent teacher_v2)

`so101sim.make_expert(task, variant=...)`: `v1` = round-1 teacher (**default everywhere, bit-identical**); `v2` = the
round-2 teacher: grasp-yaw choice from the scene only (option whose target wrist roll is closest to the neutral/HOME
roll; no dependence on the current wrist roll except a small documented hysteresis while the cube is already between
the jaws), wrist always turned toward that target roll; `v2r` = experimental v2 + rotation-free backoff/reopen (not
recommended). Details: `so101sim/README.md`, "Teacher v2". The flag selects the teacher for the demos AND for every
DAgger relabel (all labels of a run come from it):
```bash
$PY -m learn.dagger  ... --expert-variant v2           # demos + relabeling with teacher v2
$PY -m learn.collect ... --expert-variant v2           # any actor (expert | dart | student | mixture)
$PY -m learn.evaluate --policy expert --expert-variant v2 --task stack --condition nominal ...   # teacher success
python -m so101sim.tools.eval_expert --seeds 0 200 --variant v2 --out ...                        # fast, render=False
```
The variant is recorded in `<data dir>/collect_summary.json` (`config.expert_variant`) and in `dagger_config.json`
(+ `expert_variant` in `dagger_log.json` records when ≠ v1); the episode npz files are unchanged. Do not mix data dirs
labelled by different variants in one training run, and do not warm-start a v2 run from a v1-trained checkpoint unless
that is the intended experiment (the two teachers pick opposite grasp directions in some states).

### Learnability A/B (stack; measured 20:48–21:30 UTC; `exp/teacher_v2/NOTES.md`)
Budget per arm (deliberately small): 150 DART demos (σ 0.02, mix) → BC 4000 steps → 2 DAgger iterations with β = 0
(150 pure-student rollouts each, every state relabelled by the arm's teacher) → warm start 2000 steps each; default
model, 2 cameras, cuda:0; val seeds 50000–50099, 100 episodes per condition, n_exec 2. All arms of a replicate use the
same seeds (rep 1: demos 45000–45149, DAgger 46000–46149 / 47000–47149, train seed 0; rep 2: 45500–45649,
46500–46649 / 47500–47649, train seed 1). Scripts: `exp/teacher_v2/scripts/run_ab_stack.sh <variant>`,
`run_ab_stack_rep2.sh <variant> <threads>`; records `results/teacher_v2_ab_stack_*.json`.

| replicate | teacher | iter 0 (BC) nom / real | iter 1 nom / real | **iter 2 nom / real** | **iter 2 sum /200** |
|---|---|---|---|---|---|
| 1 | v1 | 33 / 20 | 56 / 36 | 65 / 52 | **117** |
| 1 | v2 (code before fix 3) | 35 / 16 | 73 / 30 | 76 / 43 | **119** |
| 1 | v2r (code before fix 3) | 31 / 25 | 71 / 34 | 58 / 31 | **89** |
| 2 | v1 | 40 / 14 | 65 / 21 | 69 / 30 | **99** |
| 2 | v2 (final code) | 33 / 24 | 65 / 38 | 53 / 36 | **89** |
| pooled 1+2 | v1 | | 178/400 | 134/200, 82/200 | **216/400 (54.0 %)** |
| pooled 1+2 | v2 | | 206/400 | 129/200, 79/200 | **208/400 (52.0 %)** |

Primary metric (fixed before the iteration-2 results): iteration-2 success, nominal + real. **v2 − v1 = −2.0 points
pooled (208 vs 216 of 400; Fisher p = 0.62; nominal −2.5, real −1.5): no improvement.** Exploratory only: after
iteration 1 v2 was ahead in both replicates (206 vs 178 of 400, p = 0.056) and the iteration-1 v2 students also succeeded
more often in their own training-seed rollouts (171/300 vs 142/300), but the advantage did not persist at iteration 2.
v2r (rotation-free recovery) was worst in replicate 1 (89 vs 117) and was dropped.

Offline check of the hypothesis (`exp/teacher_v2/scripts/roll_learnability.py`): on held-out frames visited by the
student's own next-iteration rollouts with a teacher wrist-roll step ≥ 0.05 rad, the student predicts the roll
DIRECTION at chance level with either teacher (sign agreement v1 0.63 / 0.56 / 0.43 / 0.57, v2 0.53 / 0.49 / 0.36 /
0.42 for rep1 iter0→1, rep1 iter1→2, rep2 iter0→1, rep2 iter1→2; 3000 frames each; BC students predict |step| < 0.01 on
~90 % of these frames). In the replayed round-1 deadlocks the label is a constant max-rate roll for v1 and v2 alike
(`so101sim/README.md`, Teacher v2): the student does not learn to turn the wrist, whichever direction the teacher picks.

**Recommendation.** v2 is a correct, drop-in teacher (teacher success 200/200 in all six dev cells, recovery
120/120, v1 untouched) whose labels no longer flip with the robot's own state (stack-student states: grasp-option flips
10.7 % → 0.2 %, roll-direction flips 10.5 % → 0.0 %). **But it did not make the student better at the tested budget
(−2.0 points pooled, not significant), and the deadlock mechanism it targeted turned out not to be label flipping at the
deadlock states.** Do not expect `--expert-variant v2` to fix the grasp deadlocks; if the round-2 plan trains
`bc_v2`/`bc_dagger_v2` anyway, expect the same success as v1 within noise. More promising (untested): make the cube's
face orientation learnable (e.g. an auxiliary target sin/cos(4·cube yaw relative to the gripper) in `--train.data.aux-keys`,
higher-resolution wrist crops, the ResNet encoder), or a teacher that tolerates ~20° misalignment and lets the parallel
jaws square the cube (the fixed jaw clears a 3 cm cube up to ~25° misalignment) so fewer precise roll labels are needed.
