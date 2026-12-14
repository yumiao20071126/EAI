# r2_sort — running log (round 2, task sort)

Agent r2_sort. Launched 20:50 UTC (started work 21:30 UTC, after the teacher_v2 report). Training seeds 25000–29999 only;
val 50000–50099 (information only); confirmatory test seeds 100100–100199 (once per frozen model × condition);
round-1 test seeds 100000–100099 never used. hard_perturb only in confirmatory evals of frozen models.
Limits: ≤ 6 env workers, ≤ 8 torch threads in total; GPU only via --train.device auto; ≤ 3 GB under exp/r2_sort.
All commands from /home/qhhu/yushi/proj with `export MUJOCO_GL=egl`, PY=/home/qhhu/yushi/proj/.venv/bin/python.

## 21:30–21:40 UTC — reading + decisions
* Read SPEC.md (incl. Round 2 pre-registration), so101sim/learn/baseline READMEs, AUDIT_{stats,fairness,repro}.md,
  exp/exp_sort/NOTES.md (round-1 sort timings: GPU iteration ≈ 6–9 min, CPU training ≈ 3–8x slower),
  exp/confirm_eval/NOTES.md + tools (arm-proximity instrumentation).
* teacher_v2 report: v2 NOT recommended → **train with teacher v1** under the fixed recipe (task instruction).
* Disk: q80 JPEG ≈ 7.4 KB/frame (3 cams, round-1 measurement) → one run ≈ 400 demos (~0.76 GB) + 6×150 rollouts
  (~1.4 GB) ≈ 2.1–2.3 GB; budget 3 GB → the two runs cannot hold their data at the same time → seed-1 run starts after
  the seed-0 run's data is deleted (its training then overlaps seed-0's confirmatory evals).
* learn.dagger's β schedule is geometric → two invocations per run (iters 0–2 β0 0.5 decay 0.5; iters 3–6 β0 0),
  second invocation with another --dagger-seed-base so that all seeds stay in 25000–29999 (checked: inside, disjoint).
* Machine at 21:34: load ~5–9 on 48 cores, GPU0 ~29 GB free, GPU1 full; r2_lift, r2_stack (2 runs × 3 workers each)
  and confirm_eval (6 workers) running.
* 21:40 RECIPE.md written (pre-registration) BEFORE any training: exp/r2_sort/RECIPE.md.

## 21:38 UTC — launched (driver exp/r2_sort/scripts/run_seed.sh; logs exp/r2_sort/logs/run_seed{0,1}.log)
`nohup bash exp/r2_sort/scripts/run_seed.sh 0 > exp/r2_sort/logs/run_seed0.log 2>&1 &`
`nohup bash exp/r2_sort/scripts/run_seed.sh 1 > exp/r2_sort/logs/run_seed1.log 2>&1 &` (waits for markers/seed0_data_deleted)
Exact dagger commands = RECIPE.md (printed verbatim at the top of each phase in the logs).

### seed0 iteration 0 (measured)
* 400 DART demos (seeds 25000–25399, mix): expert success 352/400 (0.880; 48 failed demos dropped from training),
  109,907 frames, 812.9 MiB (JPEG q80, 7.5 KiB/frame), 211 s wall with 6 workers (21:39–21:42).
* BC: 352 episodes / 81,107 frames (77,244 train, 3,863 held-out), 1,206 steps/epoch × 12 = 14,472 steps,
  cuda:0 (29.1 GB free; allocator cap 700 MB), 0.026 s/step.
* iter 0 val (seeds 50000–50099, information only): nominal 79/100 (180.5 steps), real_perturb 76/100 (185.1);
  iteration wall 11.9 min (BC training 6.8 min on cuda:0).
* 21:51 tested exp/r2_sort/scripts/val_videos.py (failure re-runs with evaluator-side cube-state capture + video
  contact sheets) on 2 failed iter-0 nominal val episodes (50005, 50012), under the worker lock, 2 workers:
  both reproduced the val record exactly (success + steps). 50005: red placed, left arm hovers over green until
  t = 600 (green misaligned ~30–40° to the jaws) = the known grasp deadlock. Output exp/r2_sort/videos/test_iter0/.
* iter 1 (β 0.5, seeds 26000–26149): 150/150 rollout success, 22,763 frames, 161.6 MiB; train 4000 steps cuda 2.2 min;
  val nominal 80/100 (182.9), real 74/100 (187.3); iteration 4.3 min.
* iter 2 (β 0.25, seeds 27000–27149): 149/150, 25,150 frames, 179.5 MiB; train 1.9 min; val 85/100 (182.1),
  82/100 (190.5); iteration 4.0 min. Phase 1 done 21:58:47; phase 2 (β 0) started, iter3 seeds 25500– verified.
* iter 3 (β 0 = pure student rollouts, seeds 25500–25649): rollout success 121/150 (0.807), 40,267 frames, 270.4 MiB;
  train 1.8 min cuda; val 92/100 (180.1), 94/100 (181.1); iteration 3.7 min.
* iter 4 (β 0, seeds 26500–26649): 142/150 (0.947), 31,539 frames, 222.7 MiB; train 1.8 min; val 93/100 (184.3),
  97/100 (197.2); iteration 3.8 min. Disk 1.8 GB (22:06).
* iter 5 (β 0, seeds 27500–27649): 146/150 (0.973), 30,505 frames, 219.8 MiB; train 1.9 min; val 95/100 (196.5),
  94/100 (192.0); 3.9 min.
* iter 6 (β 0, seeds 28500–28649): 137/150 (0.913), 33,390 frames, 235.9 MiB; train 1.8 min; val 92/100 (187.3),
  90/100 (180.1); 3.7 min. Final aggregate 1252 episodes / 264,721 frames. All 7 trainings on cuda:0.
* **seed0 run final at 22:13:57** (wall 21:38:32 → 22:13:57 = 35.4 min incl. per-iteration val). Peak disk 2.2 GB.
  Raw data deleted (2106 MiB) 22:13:57; collect summaries kept in exp/r2_sort/seed0/collect_summaries/.
  sha256: iter0 (bc_v2) 50466a59…, iter6 (bc_dagger_v2) c88d2775… (exp/r2_sort/seed0/ckpt_sha256.txt).
* The iter-6 val (92/90) is below iters 4–5 (93/97, 95/94); irrelevant for the model choice (pre-registered: last
  iteration), all within ±2 SE of each other (SE ≈ 2.5–3 points per 100-episode cell).
* 22:14:14 seed-1 run started (after the marker); its demo collection and the seed-0 confirmatory cells interleave
  through the worker lock.

## Confirmatory evals, seed-0 run (seeds 100100–100199, each cell once; commands in RECIPE.md / run_seed.sh)
Each cell: `flock exp/r2_sort/workers.lock env PROX_DIR=<abs>/exp/r2_sort/prox/<method>_sort_<cond> $PY
exp/confirm_eval/tools/run_learned.py --policy learned --ckpt <abs ckpt> --task sort --condition <cond> --seed-start 100100
--num-episodes 100 --num-workers 6 --out-json /home/qhhu/yushi/proj/results/r2_sort_confirm.json --method <method>
--notes "..."` (CPU inference, 1 torch thread per worker, n_exec 2 = ckpt default; logs exp/r2_sort/logs/confirm_*.log).
| method (ckpt) | condition | k/100 | avg steps (succ) | collision-adj. k/100 | wall | time (UTC) |
|---|---|---|---|---|---|---|
| bc_dagger_v2 (seed0/ckpt/iter6) | nominal | **90** | 174.6 | 90 | 27 s | 22:13:57–22:14:24 |
| bc_dagger_v2 | real_perturb | **85** | 184.2 | 84 (100147 removed) | 38 s | 22:14:24–22:16:55 (waited for lock) |
| bc_dagger_v2 | hard_perturb | **45** | 344.8 | 44 (100147 removed) | 68 s | 22:16:55–22:18:04 |
| bc_v2 (seed0/ckpt/iter0) | nominal | **81** | 190.0 | 81 | 36 s | 22:18:04–22:18:40 |
| bc_v2 | real_perturb | **81** | 191.7 | 81 | 40 s | 22:18:40–22:19:21 |
| bc_v2 | hard_perturb | **40** | 313.7 | 38 (100145, 100161 removed) | 69 s | 22:19:21–22:20:30 |
No errored episodes; proximity side files 100/100 per cell, success+steps cross-checked against the records
(`python exp/r2_sort/scripts/summarize.py confirm --write` -> exp/r2_sort/confirm_sort_collisions_r2.json).
Arm–arm < 1 cm episodes: bc_dagger_v2 real 100147 (success, 3 interpenetration steps), hard 100144 (failure, arms
entangled 544 steps), 100147 (success, min 0.84 cm), 100161 (failure, min 0.49 cm); bc_v2 real 100105 (failure),
hard 100117, 100144, 100183 (failures), 100145, 100161 (successes).
Context (other agents, same seeds, results/confirm_*.json + results/confirm_sort_collisions.json, raw → collision-adj.):
rule_based 100/96/77 → 91/88/70; rule_based_front 100/80/21 → 89/73/20; teacher 100/100/100 → 89/90/89;
round-1 bc 83/65/37; bc_dagger 87/86/48; seed1 95/95/50; seed2 89/83/38; explore 94/90/46.

## 22:20–22:21 UTC — failure analysis of the seed-0 final model on VAL seeds (information only)
`flock exp/r2_sort/workers.lock $PY exp/r2_sort/scripts/val_videos.py --ckpt exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt
 --method dagger_iter6:seed0 --cond <nominal|real_perturb> --n-videos 3 --max-eps 40 --workers 6 --out exp/r2_sort/videos/seed0_iter6`
All 18 failed val episodes re-run and reproduced exactly (success + steps). All are 600-step time-outs.
| condition | failures | red never lifted (left arm then waits at HOME) | red placed, green never lifted | other |
|---|---|---|---|---|
| nominal | 8 | 6 | 2 | – |
| real_perturb | 10 | 6 (+1 where green was placed, +1 green held at end) → 8 | 1 | 1 (red placed, green dropped just outside the left box, then re-grasp hover) |
Viewed contact sheets (exp/r2_sort/videos/seed0_iter6/*_sheet.jpg): nominal 50020 (right arm reaches red by t≈100 and
hovers over it with the cube rotated relative to the jaws until t = 600; left arm waits), real 50013 (red placed; left
arm hovers over a rotated green cube from t≈100 to 600), real 50014 (green lifted, dropped at the left-box tape, then
hover). Same grasp-deadlock mode as round 1, now mostly on the RIGHT arm (first grasp) instead of the left.

## seed1 run (22:14:14 → 22:43:16 UTC, 29.0 min; all trainings cuda:0; peak disk 2.2 GB)
Per-iteration (val seeds 50000–50099, 100 episodes per condition, information only; `summarize.py val`):
| iter | β | collected (succ) | frames | train eps / frames | steps | train min | iter min | val nominal (steps) | val real (steps) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | – | 400 DART (355) | 105,344 | 355 / 78,344 | 13,980 | 5.9 | 8.7 | 91 (158.5) | 88 (164.4) |
| 1 | 0.5 | 150 (150) | 23,295 | 505 / 101,639 | 4000 | 1.8 | 3.2 | 91 (176.2) | 85 (177.2) |
| 2 | 0.25 | 150 (149) | 25,125 | 655 / 126,764 | 4000 | 1.7 | 3.2 | 91 (176.0) | 85 (174.2) |
| 3 | 0 | 150 (128) | 36,652 | 805 / 163,416 | 4000 | 1.7 | 3.4 | 96 (181.4) | 94 (180.7) |
| 4 | 0 | 150 (146) | 27,985 | 955 / 191,401 | 4000 | 1.8 | 3.3 | 96 (185.2) | 93 (178.7) |
| 5 | 0 | 150 (144) | 30,523 | 1105 / 221,924 | 4000 | 1.8 | 3.5 | 92 (192.5) | 93 (186.8) |
| 6 | 0 | 150 (136) | 33,687 | 1255 / 255,611 | 4000 | 1.8 | 3.6 | 94 (188.5) | 95 (184.8) |
Raw data deleted 22:43:16 (2042 MiB). sha256 iter6 51e46b43… (exp/r2_sort/seed1/ckpt_sha256.txt).
Note: same recipe, different training seed → iter-0 BC val 91/88 (seed1) vs 79/76 (seed0): large run-to-run variance.

## Confirmatory evals, seed-1 run (22:43:16–22:45:16, each cell once, same command pattern)
| method | condition | k/100 | avg steps (succ) | collision-adj. | wall |
|---|---|---|---|---|---|
| bc_dagger_v2_seed1 (seed1/ckpt/iter6) | nominal | **90** | 191.9 | 87 (2 interpen., 4 eps < 1 cm) | 34 s |
| bc_dagger_v2_seed1 | real_perturb | **93** | 196.4 | 91 (1 interpen., 4 eps < 1 cm) | 31 s |
| bc_dagger_v2_seed1 | hard_perturb | **49** | 358.8 | 49 (1 interpen., 1 eps < 1 cm) | 55 s |
results/r2_sort_confirm.json now holds 9 records (3 models × 3 conditions); verified: seeds [100100, 100199], 100
episodes, 0 errored, success/avg_steps recompute, no duplicates; all 9 `.started` and `.done` markers present.

## Paired exact McNemar (confirmatory seeds; `python exp/r2_sort/scripts/paired.py`; comparators from results/confirm_*.json
and results/confirm_sort_collisions.json of confirm_eval), raw | collision-adjusted:
* bc_dagger_v2 vs rule_based: nominal 90 vs 100 p=0.002 | 90 vs 91 p=1; real 85 vs 96 p=0.013 | 84 vs 88 p=0.48;
  hard 45 vs 77 p=9e-6 | 44 vs 70 p=1.6e-4.
* bc_dagger_v2_seed1 vs rule_based: 90 vs 100 p=0.002 | 87 vs 91 p=0.5; 93 vs 96 p=0.51 | 91 vs 88 p=0.63;
  49 vs 77 p=8e-6 | 49 vs 70 p=0.0015.
* vs rule_based_front: nominal 90 vs 100 p=0.002 (both runs); real 85 vs 80 p=0.46, 93 vs 80 p=0.011; hard 45 vs 21
  p=7e-4, 49 vs 21 p=1.3e-4.
* vs the round-1 students (same seeds): bc_dagger_v2 vs bc_dagger 90/85/45 vs 87/86/48 (all p ≥ 0.63);
  bc_dagger_v2_seed1 vs bc_dagger_seed1 90/93/49 vs 95/95/50 (p ≥ 0.27); bc_v2 vs bc 81/81/40 vs 83/65/37
  (real p=0.02, more demos: 400 vs 200). Run-to-run: bc_dagger_v2 vs _seed1 real 85 vs 93 (p=0.077).
=> The round-2 recipe with teacher v1 reproduces round-1 sort performance; no improvement, as expected from the
   teacher_v2 finding (same teacher, same failure mode).

## 22:45–22:52 UTC — failure analysis of the seed-1 final model on VAL (information only)
`val_videos.py --ckpt exp/r2_sort/seed1/ckpt/iter6/ckpt_last.pt --method dagger_iter6:seed1 --cond <c> --n-videos 2
 --out exp/r2_sort/videos/seed1_iter6` (+ `--seeds 50093 --workers 1`): all 11 failures reproduced exactly; all 600-step
time-outs. nominal 6: red placed + green never lifted 3, red never lifted 2, 50093 both cubes "held at end" (right arm
hovered over red ~t 60–500 with green touching red, then lifted both together; sheet viewed). real 5: red never
lifted 4, red placed + green dropped just outside the left box 1.
Incident (infrastructure, no effect on any result): at 22:46 an ad-hoc analysis snippet started a spawn Pool from
stdin (`python -`), whose workers cannot import `<stdin>` → it hung holding the worker lock for ~5 min; I killed that
process tree by PID (my own processes only; all trainings/evals had finished at 22:45:16), then re-ran it via the
script (`--seeds`). Kept only 3 mp4s (seed0 nominal 50020, real 50013; seed1 nominal 50093) + all contact sheets.

## Summary of wall time / resources
seed0 run 35.4 min + 6 confirmatory cells 6.5 min; seed1 run 29.0 min + 3 cells 2.0 min; everything 21:38:32–22:45:16
(66.7 min). All 14 trainings on cuda:0 (allocator cap 700 MB). ≤ 6 env workers at any time (lock), 1 training at a
time (8 torch threads). Peak disk 2.2 GB; now ~0.28 GB (checkpoints, logs, prox side files, sheets).
