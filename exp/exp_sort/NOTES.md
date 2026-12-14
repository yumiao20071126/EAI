# exp_sort — running log (sort task, RGB student via privileged-teacher distillation)

## SUMMARY (written 18:17 UTC; details and every command below)
FINAL TEST (seeds 100000–100099, 100 eps/cell, once per model; results/exp_sort_test.json, notes results/exp_sort_test.md):
| method | ckpt | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc | exp/exp_sort/main/ckpt/iter0/ckpt_last.pt | 82/100 (171.1 steps) | 65/100 (173.4) | 31/100 (305.3) |
| bc_dagger | exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt | 86/100 (195.1) | 77/100 (203.0) | 25/100 (348.7) |
VAL (seeds 50000–50099 / 50100–50199; results/exp_sort_val.json): bc 76/100 nominal, 69/100 real; bc_dagger
91+92/200 nominal (183/200), 87+85/200 real (172/200). Section 11/12 has all candidates; section 15 the failure analysis.
Main finding: DAgger fixes most right-arm grasp deadlocks; the remaining failures (all time-outs) are grasp deadlocks
with a misaligned wrist roll, now mostly on the left arm; the final student never let the arms interpenetrate on the
200 val episodes analysed. Robustness to hard_perturb is poor for both students.
TRAINING-SEED REPLICATES (same recipe, own seeds; results/exp_sort_seeds.json, section 16): bc_dagger_seed1 92/91/40,
bc_dagger_seed2 90/81/31 (test nominal/real/hard, k/100) -> 3-run mean 89.3 / 83.0 / 32.0 %; the submitted run is the
weakest of the three. Context (other agents, same test seeds): rule_based 100/98/75, rule_based_front 100/79/27 — the
student is ~1.8x faster when it succeeds but does not beat the rule-based controllers on success rate for sort.

Agent: exp_sort. Launched 2026-12-01 15:59 UTC. Training seeds: 20000–29999 only. Val seeds 50000–50199 (selection).
Test seeds 100000–100099 used once per final model. hard_perturb = evaluation only.
Resources: <= 6 env workers, <= 8 torch threads; GPU had only ~640–730 MB free at start (CPU training); GPU 0 freed up
intermittently later — the device of every training is listed in the per-iteration tables.

All commands are run from /home/qhhu/yushi/proj with `export MUJOCO_GL=egl`, `PY=/home/qhhu/yushi/proj/.venv/bin/python`.

## 1. Main run: learn/README lighter sort recipe (200 DART demos + 3 DAgger iterations)

Started 16:01 UTC:
```
$PY -m learn.dagger --task sort --out-dir exp/exp_sort/main \
  --n-demos 200 --iterations 3 --rollouts-per-iter 100 --train.epochs 12 --iter-max-steps 4000 \
  --val-episodes 100 --results-name exp_sort_val --num-workers 6 \
  --demo-seed-start 20000 --dagger-seed-base 20000 --train.device auto
```
Deviations from the README command (none change the recipe): `--val-episodes 100` (instead of 50; >= 100 val episodes per
condition for decisions, seeds 50000–50099), `--num-workers 6` (agent limit), demo seeds 20000–20199 and DAgger seeds
21000–21099 / 22000–22099 / 23000–23099 (own seed range). Log: exp/exp_sort/main.log; per-iteration summary
exp/exp_sort/main/dagger_log.json; val records in results/exp_sort_val.json (method "dagger_iter<i>:main").

### iter 0 collection (measured, 16:01–16:05 UTC)
200 DART demos (sigma 0.02 x U(0.5,1.5), perturb mix): expert success 183/200 (0.915), 51,516 frames, 544 MB (JPEG q90,
3 cameras 96x128), 209 s wall with 6 workers. Training uses the 183 successful episodes (41,316 frames; 17 dropped).
First training attempt: CPU (GPU free memory {0: 1577, 1: 29} MB < 1700 MB threshold), 8 threads, ~0.19 s/step
(batch 64); it was stopped at 16:10 and restarted on cuda:0 (see section 4) — the iter0 checkpoint comes from that GPU run.

## 2. Arm-arm clearance tool (robot-robot contacts are disabled in the sim)
`exp/exp_sort/analyze.py` (analysis only). Per step it computes, from the true joint angles, the min signed distance
between the two arms with `mujoco.mj_geomDistance`, in two ways:
* **hull**: all link meshes of both arms as convex hulls (+ collision boxes). Over-estimates the volume (the gripper
  mesh hull includes the space between the jaws) -> an upper bound on "collisions".
* **box**: only the primitive gripper collision boxes (pads, palm, housing, jaw/wrist hulls), which lie inside the real
  gripper -> a negative value is a near-certain collision on hardware (lower bound; misses forearm-forearm contacts).
Also per-cube outcome taxonomy (never lifted / held at end / outside box / in box), contact sheets of failures.

Teacher reference (measured 16:06–16:07):
| data | episodes | hull penetration (eps) | box penetration (eps) | hull clearance < 1 cm (eps) |
|---|---|---|---|---|
| DART demos iter0 (offline, stored q_true) | 200 | 18 | 2 | n/a |
| clean expert, val 50000–50099 nominal | 100 (100 success, 151.6 steps) | 1 (seed 50077, gripper-gripper, -2.8 cm) | 0 | 7 |
| clean expert, val 50000–50099 real_perturb | 100 (100 success, 152.1 steps) | 1 (seed 50077) | 0 | 6 |
The expert runs both arms concurrently in the middle box when green is >= 8 cm left of red; that is where the close
calls happen (left gripper vs right gripper/wrist). DART noise makes them more frequent.

## 3. Selection rule (written down before any val result was seen, 16:10 UTC)
* Primary metric: mean success rate over nominal and real_perturb on val seeds 50000–50099 (100 episodes each).
* If the best two candidates are within 3 points, both are also run on val seeds 50100–50199 (100 more per condition)
  and the pooled 200-episode-per-condition mean decides; remaining ties -> fewer avg steps (successful episodes).
* bc = main/ckpt/iter0 (fixed by the task definition, no selection). bc_dagger = best DAgger checkpoint by the rule above.
* hard_perturb is never looked at before both final checkpoints are frozen and their nominal/real test evals are written.

## 4. Event log
* 16:10 UTC: GPU 0 suddenly had ~10 GB free. I killed MY OWN main run (it was 5 min into the CPU training of iter 0,
  log kept as exp/exp_sort/main_attempt1_cpu_killed.log) and relaunched the identical command (resumable: the 200 demos
  were reused, training restarted from scratch). Training now on cuda:0 (allocator cap 700 MB), ~0.063 s/step vs
  ~0.19 s/step on CPU. Every later training re-checks GPU memory (`--train.device auto`).
* 16:10–16:12: while the GPU trained, collected 200 EXTRA DART demos for later use (no torch; same settings as iter 0
  except JPEG quality 80): `$PY -m learn.collect --task sort --out-dir exp/exp_sort/extra/demo2 --actor dart
  --num-episodes 200 --seed-start 20200 --perturb mix --num-workers 6 --jpeg-quality 80` -> 181/200 expert success
  (0.905), 51,932 frames, 382 MB, 102 s. Not part of the README recipe; only used in clearly labelled later runs.

## 5. Main run results per iteration (val seeds 50000–50099, 100 episodes per condition, n_exec=2, ckpt_last.pt)
| iter | beta | data (episodes / train frames) | train (device, steps, time) | val nominal k/n (avg steps) | val real_perturb k/n (avg steps) |
|---|---|---|---|---|---|
| 0 = bc (DART demos only) | – | 183 successful demos / 41,316 frames | cuda:0, 7392 steps (12 epochs), 7.2 min | 76/100 (181.8) | 69/100 (180.8) |
| 1 | 0.5 | +100 mixture rollouts (100/100 succ, 16,436 frames, 169 MB) -> 283 eps / 57,752 frames | cuda:0, 4000 steps, 4.0 min | 88/100 (174.5) | 85/100 (178.9) |

### Failure seeds vs initial layout (16:29, from the per-episode val records; layout via env.reset(render=False))
Only 5/100 val seeds start "concurrent" (green >= 8 cm left of red, the expert then moves both arms at once). iter0 val
failures: nominal 24 (1 concurrent), real 31 (1 concurrent); iter1: nominal 12 (1), real 15 (1). Failures are not
concentrated on concurrent starts or on a particular lateral order of the cubes; many failing seeds recur across
iterations/conditions (e.g. 50007, 50013, 50027, 50043, 50074/75, 50093).

### Compute situation (16:27–16:31)
iter2 training fell back to CPU (GPU free {0: 988, 1: 752} MB) and the machine is oversubscribed (load ~89 on 48 cores,
several other 6–8-thread trainings): CPU training runs at ~0.62 s/step (3.3x slower than at 16:05) -> 4000 steps ~41 min.
`exp/exp_sort/gpu_watch.py` (own processes only) restarts MY main run with `--start-iter <current>` if a GPU gets >= 2000 MB
free while my training is on CPU and < 60 % done (`gpu_free.log` logs free GPU memory every 20 s). GPU memory is contested
(other agents' trainings grab ~1.1 GB each whenever GPU 0 frees up).
* 16:42: machine load average 173 (1-min) / ~100–125 typical; user qhhu (all our agents together) at ~7400 % CPU on 48
  cores, plus ~20 headless-chromium renderers. My iter2 CPU training slowed to 0.5–0.95 s/step. Nothing I can do
  without disturbing others; I keep my own usage within the limits (<= 6 env workers, <= 8 torch threads).

(main run table continued)
| 2 | 0.25 | +100 mixture rollouts (98/100 succ, 18,663 frames, 193 MB) -> 383 eps / 76,415 frames | CPU (GPU busy), 4000 steps, 31.8 min | 91/100 (176.0) | 86/100 (183.6) |
| 3 | 0.125 | +100 mixture rollouts (96/100 succ, 19,559 frames, 203 MB) -> 483 eps / 95,974 frames | CPU (GPU busy), 4000 steps, 15.9 min | 86/100 (177.7) | 78/100 (196.6) |

Main recipe wall time 16:10–17:18 UTC (~68 min after the GPU restart; iteration times 9.0 / 6.2 / 34.0 / 18.8 min),
disk 1179 MB. Mean val success (nominal+real)/2: iter0 72.5 %, iter1 86.5 %, iter2 88.5 %, iter3 82.0 %.
iter3 is worse than iter2 (nominal -5, real -8 points; ~1.8 standard errors on the pooled 200 episodes) -> not
clearly significant, but DAgger did not improve monotonically after iter2.

## 6. Plan after the main recipe (decided 17:01, before iter3 val was known)
`exp/exp_sort/chain_after_main.sh` (background): when main iter3 is done ->
1. TEST evals of **bc** (= main/ckpt/iter0/ckpt_last.pt, fixed by definition) on seeds 100000–100099, nominal and
   real_perturb, `--name exp_sort_test --method bc` (hard_perturb only later, after bc_dagger is frozen).
2. **cont** = DAgger continuation with `exp/exp_sort/dagger_ext.py` (same mechanics/hyper-parameters as learn.dagger
   iterations >= 1: beta_i = 0.5*0.5^(i-1), every visited state expert-labelled, aggregate, warm start, 4000 steps,
   lr 3e-4 cosine, EMA): iterations 4..7 (stopped when time runs out), 150 rollouts per iteration on seeds
   20000+1000*i+[0,150), JPEG q80. Aggregate = main data iter0..3 + the 200 extra DART demos (extra/demo2) + cont data.
   Val after every iteration on seeds 50000–50099 (100/condition) into results/exp_sort_val.json, method "dagger_iter<i>:cont".
   Torch threads: 2 when the GPU is used, 8 on CPU. `gpu_watch_ext.py` moves a CPU training to the GPU if one frees up.

## 7. FINAL TEST — bc (run once, 17:18–17:20 UTC, results/exp_sort_test.json, method "bc")
ckpt exp/exp_sort/main/ckpt/iter0/ckpt_last.pt, seeds 100000–100099, n_exec 2:
* nominal: **82/100** (avg steps of successes 171.1), wall 44 s
* real_perturb: **65/100** (173.4), wall 64 s
(hard_perturb for bc: run later, after bc_dagger is frozen and its nominal/real test evals are written.)

## 8. Failure analysis of main iter3 (val seeds 50000–50099, analyze.py; reproduces the val numbers exactly: 86/100 and
78/100, so rollouts are deterministic) — exp/exp_sort/analysis/main_iter3/{summary_*.json,sheets/,traces/}
All failures are time-outs (600 steps). Per-cube outcome in the FAILED episodes:
| condition | failures | red (right arm) never lifted | red placed but green (left arm) never lifted | green outside box | green held at end | other |
|---|---|---|---|---|---|---|
| nominal | 14 | 8 (green then also never lifted: left arm waits) | 5 | 1 (seed 50021: both cubes held ~7 cm above the right box at the end) | 0 | – |
| real_perturb | 22 | 15 | 4 | 2 | 1 | – |
Contact sheets (e.g. sheets/fail_nominal_50020.jpg, fail_nominal_50026.jpg) show the dominant mode: the gripper reaches
the cube, then **hovers above it, slightly off-centre, for the rest of the episode** (a fixed point of the policy: it neither
descends/closes nor backs off to re-centre). Right arm (red) more often than left arm (green); when the right arm is stuck
the left arm correctly keeps waiting at HOME (red never leaves the middle box), so one stuck grasp fails the episode.
Arm-arm clearance (student iter3): hull penetration in 1/100 (nominal; seed 50075, failed, gripper-gripper, -2.0 cm,
274 steps) and 2/100 (real; 50013 success -0.6 cm 7 steps; 50077 failed -2.2 cm 57 steps, left moving jaw vs right
wrist); gripper-box penetration 0/100 nominal, 1/100 real. Teacher on the same seeds: 1/100 hull, 0/100 box.
=> the student does occasionally let the arms pass through each other (would be a collision on hardware), at a rate
similar to the teacher's own close calls (both use the concurrent middle-box phase); it is not a dominant failure cause.

## 9. Side experiment "consol_pilot" (17:24): does longer, gentler training on the same data help?
GPU 0 suddenly had ~28 GB free and load dropped to ~30. In parallel to cont (no env workers; 1 torch thread on GPU, so
cont's 6 env workers + <=2 training threads + this 1 thread stay within 6 workers / 8 threads):
`$PY -m learn.train --data-dirs main/data/iter0..3 extra/demo2 --out-dir exp/exp_sort/consol_pilot
 --init-ckpt main/ckpt/iter3/ckpt_last.pt --epochs 1000 --max-steps 10000 --lr 1e-4 --num-threads 1 --device auto`
(= main iter3 fine-tuned 10k steps at lr 1e-4 on main data + extra demos, no new rollouts). Val later, in a window when
cont is not using env workers.

## 10. Why the student deadlocks (17:30–17:33 diagnostics; replays of the recorded student actions, render=False)
* Bug found & fixed in my analysis tool: traces of the two conditions were written to the same file name (the
  real_perturb run overwrote the nominal traces); now `traces/ep_<condition>_<seed>.npz`. The main_iter3 traces on disk
  are the real_perturb ones.
* Replaying real_perturb failures 50024 (right arm) and 50028 (left arm) with the expert queried at every state: the
  grasp site sits ~3 mm (xy) / 3.1 cm (z) from the cube centre, i.e. the open jaws REST ON the cube top because the
  closing axis is not aligned with the cube faces. The expert's phase there is `backoff` for 509–559 of 600 steps:
  back off up along the approach axis and rotate the wrist at the max rate (|d wrist_roll| = 0.1 rad/step). The
  student outputs ~0 wrist roll and a tiny push down -> stuck until time-out.
* Labels with |d wrist_roll| > 0.08 (max-rate roll) are 7 % of right-arm frames in DART demos but 34–35 % in DAgger data
  (main iter3, cont iter4): the student systematically fails to roll the wrist when the expert wants it to.
* On 238 such frames from cont/data/iter4 (its own TRAINING data), the cont-iter4 student predicts the right
  roll sign only 64.7 % of the time (label signs: 144 +, 94 -), |pred| median 0.037 (label 0.1), 24.8 % of
  predictions ~0. -> the roll direction (which of the 4 face-aligned grasp yaws the expert picked, i.e. the cube yaw
  relative to the jaws) is poorly resolved by the small conv encoder at 96x128; a unimodal L1 head then averages
  +/- roll into ~0. More DAgger data alone is unlikely to fix this.
* Try (17:33, GPU had ~23 GB free; learn's 700 MB allocator cap — the process then showed ~1.27 GB in nvidia-smi,
  see the GPU-memory note in section 11): ImageNet-pretrained **ResNet18 (up to layer2,
  frozen BN) encoder**, batch 32 (to fit the 700 MB allocator cap), 16k steps, 1 torch thread, trained from scratch on
  all data so far (main iter0–3 + extra demos + cont iter4–5): exp/exp_sort/resnet/r0 (log exp/exp_sort/resnet_r0.log).

## 11. Val results so far (17:39; seeds 50000–50099 unless noted; k/100 (avg steps of successes))
| candidate | ckpt | nominal | real_perturb | mean |
|---|---|---|---|---|
| main iter0 (= bc) | main/ckpt/iter0 | 76 (181.8) | 69 (180.8) | 72.5 |
| main iter1 | main/ckpt/iter1 | 88 (174.5) | 85 (178.9) | 86.5 |
| main iter2 | main/ckpt/iter2 | 91 (176.0) | 86 (183.6) | 88.5 |
| main iter2, seeds 50100–50199 | main/ckpt/iter2 | 90 (182.2) | 76 (180.8) | 83.0 |
| main iter3 | main/ckpt/iter3 | 86 (177.7) | 78 (196.6) | 82.0 |
| consol_pilot (iter3 + 10k steps lr 1e-4 on main data + extra demos) | consol_pilot/ckpt_last.pt | 84 (171.4) | 87 (195.1) | 85.5 |
| cont iter4 (beta 0.0625, 150 rollouts 139/150 succ) | cont/ckpt/iter4 | 86 (189.7) | 83 (184.5) | 84.5 |
| cont iter5 (beta 0.031, 150 rollouts, 0.95 succ) | cont/ckpt/iter5 | 92 (188.1) | 88 (196.9) | 90.0 |
cont iteration wall times: iter4 7.3 min, iter5 9.3 min (GPU training 3.6 / 4.1 min).
Note on GPU memory: learn's allocator cap (700 MB) gives ~1.25–1.28 GB per training process in nvidia-smi (CUDA
context + cuDNN), slightly above SPEC's "< 1.2 GB" guideline; same for the other agents' runs of the library.
* 17:43: the ResNet run crashed at the end of its first epoch: CUDA OOM inside learn.train's held-out validation pass
  (it uses batch 256; the training-step OOM fallback does not cover it) under the 700 MB allocator cap. No checkpoint was
  written (7 min lost). Restarted identically but with `--val-frac 0` (no held-out loss pass; every training episode is
  used), log exp/exp_sort/resnet_r0.log (crashed log kept as resnet_r0_crashed_oom_val.log).
  Suggested library fix (not applied, learn/ is not mine): run_val should use batch_size (or catch OOM).
* cont iter5 on the 2nd val half (seeds 50100–50199, 5 workers, run while cont iter6 trained on the GPU; cont's training
  was paused 14 s by hold_cont.sh so the two never used env workers at the same time): nominal 88/100 (197.6),
  real_perturb 83/100 (191.2). Pooled 200/condition: cont iter5 nominal 180/200, real 171/200 (mean 87.75 %) vs
  main iter2 nominal 181/200, real 162/200 (mean 85.75 %).
* cont iter6 (beta 0.016, 150 rollouts 0.95 succ): val nominal 95/100 (189.7), real 83/100 (195.7), mean 89.0.
* 17:51: stopped my cont GPU watcher (its pgrep pattern also matched its own command line, so a restart would have
  killed itself; it never triggered because every cont training ran on the GPU).
* cont iter6 on seeds 50100–50199: nominal 90/100 (190.2), real 82/100 (199.5). Pooled 200/condition: nominal 185/200,
  real 165/200, mean 87.5 % (cont iter5 pooled: 180/200, 171/200, mean 87.75 %).
* cont iter7 (beta 0.008, 150 rollouts 0.92 succ): val nominal 91/100 (188.3), real 87/100 (207.6), mean 89.0.
  cont run finished 17:57 (iterations 4–7: 7.3 / 9.3 / 8.4 / 9.4 min; cont dir 1008 MB).
* cont iter7 on seeds 50100–50199: nominal 92/100 (201.9), real 85/100 (206.9). Pooled 200/condition: nominal 183/200,
  real 172/200, mean 88.75 % -> currently the best by the pre-registered rule (cont5 87.75, cont6 87.5, main iter2 85.75).
  (Pooled 400-episode means have a standard error of ~1.6 points: the cont iterations 5–7 are statistically tied.)
* ResNet r0 training finished (15.6 min, 16k steps, batch 32, cuda); its val started 17:59.
* 18:00: **INVALID record** in results/exp_sort_val.json: `resnet_r0:all_data_16k` nominal 0/100 — all 100 episodes
  ERRORED (notes say "[100 episodes errored]"), not a policy result. Cause = learn/ bug: `build_model_from_ckpt` rebuilds
  a pretrained-ResNet encoder with resnet_pretrained=False, which converts BatchNorm->GroupNorm, so the checkpoint
  ("Unexpected key(s) ... running_mean") cannot be loaded by LearnedPolicy. Work-around (no edit of learn/):
  exp/exp_sort/resnet_policy.py (factory that builds the encoder as in training), used with
  `learn.evaluate --policy exp.exp_sort.resnet_policy:make_policy --policy-kwargs '{"ckpt": ...}' --env-image-size 96 128`.
  ResNet student inference: 13.9 ms/query on 1 CPU thread (conv student 5.0 ms).
* ResNet r0 (loaded correctly): val nominal 38/100 (231.4) on 50000–50099 -> far below the conv students; the
  real_perturb val was stopped (candidate dropped). Probably under-trained (16k steps x batch 32 from scratch); no time
  left to pursue it (DAgger with this student would also need a patched collect worker).

## 12. FINAL SELECTION (frozen 18:06 UTC, before any bc_dagger test run)
By the pre-registered rule: on 50000–50099 the best is cont iter5 (90.0); cont iter6 and iter7 (89.0) and main iter2
(88.5) are within 3 points -> all four were also run on 50100–50199; pooled 200 episodes/condition:
| candidate | nominal | real_perturb | pooled mean |
|---|---|---|---|
| **cont iter7** | 183/200 | 172/200 | **88.75 %** |
| cont iter5 | 180/200 | 171/200 | 87.75 % |
| cont iter6 | 185/200 | 165/200 | 87.5 % |
| main iter2 | 181/200 | 162/200 | 85.75 % |
=> **bc_dagger = exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt** (n_exec 2). The differences between cont 5/6/7 are within
noise (s.e. ~1.6 points); DAgger plateaued at ~88 % after iteration 5.
Final recipe of bc_dagger: 200 DART demos (sigma 0.02, mix) -> BC 12 epochs -> DAgger iters 1–3 (100 rollouts, beta
0.5/0.25/0.125, 4000 steps each, warm start) [= learn/README lighter sort recipe] -> + 200 extra DART demos -> DAgger
iters 4–7 (150 rollouts, beta 0.0625/0.031/0.016/0.008, 4000 steps each, warm start, lr 3e-4 cosine, EMA). Aggregate
at iter7: main iter0–3 + extra + cont iter4–7 = 1,264 episodes / 268,843 frames (36 failed DART demos dropped). Conv encoder (1.14 M params), 3 cameras 96x128, chunk 10.

## 13. FINAL TEST — bc_dagger (run once, 18:06–18:08 UTC, results/exp_sort_test.json, method "bc_dagger")
ckpt exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt, seeds 100000–100099, n_exec 2:
* nominal: **86/100** (avg steps of successes 195.1), wall 54 s
* real_perturb: **77/100** (203.0), wall 54 s
(bc: 82/100 (171.1) and 65/100 (173.4).) Test success is below the val estimate for the selected checkpoint
(val pooled 91.5 % / 86 %): part selection bias (best of 8+ candidates on val), part seed-set variance (iter2 also
dropped from 86 to 76 on real_perturb between the two val halves).

## 14. hard_perturb TEST (held-out stress test; run once per final model at 18:08–18:12, AFTER both models were frozen
and their nominal/real test evals were written; never used for any decision) — results/exp_sort_test.json
* bc: **31/100** (avg steps of successes 305.3)
* bc_dagger: **25/100** (348.7)
Both students degrade strongly under hard_perturb (2x camera/joint-calibration errors + wrist-camera mount error + servo
deadband + 1-step observation latency); DAgger (trained only on none/real) does not help there (31 vs 25 is within
noise, s.e. ~4.5 points each).

## 15. Failure analysis of the FINAL models on val seeds 50000–50099 (analyze.py; reproduces the val numbers exactly)
exp/exp_sort/analysis/final_{bc,bc_dagger}/ (summary_*.json, sheets/fail_*.jpg, traces/ep_<cond>_<seed>.npz)
| model / condition | success | failed episodes by (red outcome, green outcome) | arm-arm hull pen. (eps) | gripper-box pen. (eps) | clearance < 1 cm (eps) |
|---|---|---|---|---|---|
| bc nominal | 76/100 | (never lifted, never lifted) 17; (placed, never lifted) 4; (never lifted, placed) 2; (placed, held at end) 1 | 0 | 0 | 6 |
| bc real_perturb | 69/100 | (never, never) 22; (placed, never) 7; (placed, outside box) 1; (held at end, never) 1 | 2 | 1 | 4 |
| bc_dagger nominal | 91/100 | (placed, never lifted) 7; (never lifted, never lifted) 2 | 0 | 0 | 2 |
| bc_dagger real_perturb | 87/100 | (placed, never lifted) 6; (never lifted, never lifted) 7 | 0 | 0 | 1 |
(red = right arm -> right box, green = left arm -> left box. "never lifted" = grasp never achieved. When red is never
lifted the left arm normally keeps waiting at HOME because red stays in the middle box; bc twice placed green anyway.)
* All failures are 600-step time-outs; none is a drop/placement/release error in bc_dagger. The failure mode is a
  grasp deadlock: the open gripper arrives above the cube with the closing axis not aligned to the cube faces, the
  jaws rest on the cube top and the policy hovers there (the expert would back off and rotate the wrist roll at
  0.1 rad/step; the student predicts ~0 roll, see section 10). Example sheets: final_bc_dagger/sheets/fail_nominal_50003.jpg
  (left arm hovers over green from t~140 to 600), main_iter3/sheets/fail_nominal_50020.jpg (right arm over red).
* DAgger mostly fixed the right-arm (red) deadlocks (episodes with red never lifted: bc 19 nominal / 22 real ->
  bc_dagger 2 / 7); the remaining failures are dominated by the LEFT arm failing to grasp green (7 / 6).
* Arms passing through each other: bc_dagger 0/200 val episodes with any interpenetration (hull or gripper box),
  min clearance < 1 cm in 3/200. bc: 2/200 hull, 1/200 box (real_perturb). Teacher: 2/200 hull, 0/200 box.
  So the final student does not exploit the missing robot-robot collisions on these seeds; it keeps the expert's
  "left arm waits while red is in the middle box" coordination.
* 18:15: deleted my training data (main/data, cont/data, extra: 2.4 GB) after all final evals/diagnostics;
  checkpoints, logs and analysis kept (310 MB). Training-seed replicates started (section 16).

## 16. Training-seed replicates of the final recipe (optional item; started 18:15 UTC, sequential, 6 workers)
`exp/exp_sort/final_chain.sh` -> `exp/exp_sort/replicate.sh <rep> 7 6` for rep 1, 2: identical recipe (learn.dagger
iters 0–3 + 200 extra DART demos + dagger_ext iters 4–7), own disjoint training seeds and torch seed = rep:
* rep1: demos 20400–20599, DAgger iters 1–3 at 21100/22100/23100 (+0..99), extra demos 20800–20999,
  cont iters 4–7 at 24300/25300/26300/27300 (+0..149), --train.seed 1
* rep2: demos 20600–20799, DAgger iters 1–3 at 21200/22200/23200, extra demos 24700–24899,
  cont iters 4–7 at 24500/25500/26500/27500, --train.seed 2
No val-based selection for the replicates (fixed recipe: iteration 7, the same index as bc_dagger; per-iteration val
reduced to 1 nominal episode, not recorded). Each replicate's iter7 checkpoint is evaluated ONCE on the test seeds
(nominal, real_perturb, hard_perturb) -> results/exp_sort_seeds.json, methods bc_dagger_seed1 / bc_dagger_seed2;
its training data is deleted afterwards (disk budget).

### Per-iteration log summary (from main/dagger_log.json and cont/dagger_log.json; training data itself deleted at 18:15)
| run/iter | beta | collected (succ) | frames collected | aggregate eps / frames | train device, time | iter wall time | val nominal / real (50000–50099) |
|---|---|---|---|---|---|---|---|
| main 0 | – | 183/200 DART | 51,516 | 183 / 41,316 | cuda, 7.3 min (7392 steps) | 9.0 min | 76 / 69 |
| main 1 | 0.5 | 100/100 | 16,436 | 283 / 57,752 | cuda, 4.1 min | 6.2 min | 88 / 85 |
| main 2 | 0.25 | 98/100 | 18,663 | 383 / 76,415 | CPU, 31.9 min | 34.0 min | 91 / 86 |
| main 3 | 0.125 | 96/100 | 19,559 | 483 / 95,974 | CPU, 15.9 min | 18.8 min | 86 / 78 |
| (extra) | – | 181/200 DART | 51,932 | | | 1.7 min | |
| cont 4 | 0.0625 | 139/150 | 33,770 | 814 / 170,276 | cuda, 3.6 min | 7.3 min | 86 / 83 |
| cont 5 | 0.031 | 142/150 | 32,361 | 964 / 202,637 | cuda, 4.2 min | 9.3 min | 92 / 88 |
| cont 6 | 0.016 | 143/150 | 31,870 | 1,114 / 234,507 | cuda, 3.7 min | 8.4 min | 95 / 83 |
| cont 7 | 0.008 | 138/150 | 34,336 | 1,264 / 268,843 | cuda, 4.1 min | 9.4 min | 91 / 87 |
All trainings 4000 steps x batch 64 except main 0 (12 epochs = 7392 steps). Wall time from launch (15:59) to the frozen
final model 18:06; final test evals done 18:12.

## 17. Context: other methods on the same sort test seeds (read from results/ AFTER my models were frozen and tested;
numbers measured by other agents, copied here for convenience; k/100 (avg steps of successes))
| method | nominal | real_perturb | hard_perturb | file |
|---|---|---|---|---|
| teacher (privileged) | 100 (150.2) | 100 (150.7) | 100 (154.9) | results/expert_privileged.json |
| rule_based | 100 (352.1) | 98 (361.2) | 75 (384.6) | results/baseline_rule_based_sort_*.json |
| rule_based_front | 100 (353.3) | 79 (378.2) | 27 (409.9) | results/baseline_rule_based_front_sort_*.json |
| bc (mine) | 82 (171.1) | 65 (173.4) | 31 (305.3) | results/exp_sort_test.json |
| bc_dagger (mine) | 86 (195.1) | 77 (203.0) | 25 (348.7) | results/exp_sort_test.json |
Honest reading for sort: the student is ~1.8x faster than both rule-based controllers when it succeeds, but it does
NOT beat them in success rate: below both on nominal, about equal to rule_based_front on real_perturb (77 vs 79) and
hard_perturb (25 vs 27), clearly below the strong rule_based everywhere.

### Replicate 1 (18:15–18:44 UTC, all trainings on cuda:0; 29 min incl. test evals; peak disk of my dir 2.9 GB)
Data: 200 DART demos 181/200 succ (0.905), DAgger iters 1–3: 100/100, 98/100, 97/100 succ; extra demos 171/200 (0.855);
cont iters 4–7 rollouts: 146/150, 0.933, 0.900, 0.953 succ. ckpt exp/exp_sort/rep1/cont/ckpt/iter7/ckpt_last.pt.
TEST (once; results/exp_sort_seeds.json, method bc_dagger_seed1): nominal **92/100** (181.8), real_perturb
**91/100** (189.1), hard_perturb **40/100** (362.65). Training data deleted afterwards (disk 450 MB).
-> the same recipe with another training seed scores +6 / +14 / +15 points above the selected bc_dagger: run-to-run
variance of this pipeline is large compared with the iteration-to-iteration differences used for selection.

### Replicate 2 (18:44–19:11 UTC, all trainings on cuda:0; peak disk 3.1 GB)
Data: demos 172/200 (0.86), DAgger iters 1–3: 1.00, 1.00, 0.93 succ; extra demos 179/200 (0.895); cont iters 4–7
rollouts 0.94, 0.88, 0.95, 0.87 succ. ckpt exp/exp_sort/rep2/cont/ckpt/iter7/ckpt_last.pt.
TEST (once; results/exp_sort_seeds.json, method bc_dagger_seed2): nominal **90/100** (198.5), real_perturb
**81/100** (207.5), hard_perturb **31/100** (384.1). Training data deleted afterwards (disk 591 MB).

### Training-seed variance of the final recipe (3 independent runs, iteration 7, TEST seeds)
| run | nominal | real_perturb | hard_perturb |
|---|---|---|---|
| main (= bc_dagger, torch seed 0) | 86 (195.1) | 77 (203.0) | 25 (348.7) |
| rep1 (seed 1) | 92 (181.8) | 91 (189.1) | 40 (362.65) |
| rep2 (seed 2) | 90 (198.5) | 81 (207.5) | 31 (384.1) |
| mean (min–max) | 89.3 (86–92) | 83.0 (77–91) | 32.0 (25–40) |
The submitted bc_dagger is the weakest of the three runs on test; the spread (6 / 14 / 15 points) is larger than the
differences between DAgger iterations on val, so single-run comparisons of the student with other methods should be
read with about +-5–7 points of training-run uncertainty.
* Post-hoc VAL (seeds 50000–50099, 19:11–19:13, not used for any decision; results/exp_sort_val.json methods
  dagger_iter7:rep1/rep2): rep1 nominal 96/100 (188.4), real 89/100 (195.1); rep2 nominal 91/100 (188.0), real 82/100
  (190.0). Val -> test (mean of nominal+real): main 89.0 -> 81.5, rep1 92.5 -> 91.5, rep2 86.5 -> 85.5: the replicates'
  val predicted their test well; the submitted run lost ~7.5 points, consistent with a winner's-curse effect of picking
  the best of several statistically tied checkpoints on val plus seed-set variance.
