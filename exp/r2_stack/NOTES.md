# r2_stack — running log (round 2, task stack, training seeds 15000–19999)

All commands from `/home/qhhu/yushi/proj`, `export MUJOCO_GL=egl`, `PY=.venv/bin/python`.
Limits: ≤ 6 env workers and ≤ 8 torch threads in total across my runs; ≤ 3 GB under exp/r2_stack; GPU only via
`--train.device auto` (≥ 1.7 GB free, ~1.1 GB cap). Val seeds 50000–50099 for information only; confirmatory seeds
100100–100199 once per frozen model × condition; round-1 test seeds 100000–100099 never touched.

## 21:30–21:38 UTC — setup
- Read SPEC (incl. Round 2 pre-registration), so101sim/learn/baseline READMEs, AUDIT_stats/fairness/repro, round-1
  exp_stack NOTES, teacher_v2 report.
- **Teacher decision: v1.** The teacher_v2 report does not recommend v2 (stack A/B −2.0 points pooled, p = 0.62; the
  deadlocks are not label flips at the deadlocked states). Per instructions → train with v1 under the same fixed recipe.
- Machine at 21:34: load ~7–9 / 48 cores; GPU0 31.7 GB free, GPU1 0.8 GB free; disk / 40 GB free.
- 21:34:27 (file mtime) wrote `RECIPE.md` (pre-registration) + `run_recipe.sh` (per-iteration driver, explicit seed blocks) BEFORE any
  training. Dry-parsed all 14 per-iteration CLI configs: seeds/betas exactly as in RECIPE.md.
- Resources: seed0 and seed1 in parallel, NW=3 env workers + NT=4 torch threads each (total 6 / 8).
- Note: the RECIPE.md header says "written 21:38 UTC" — a typo; true write time = file mtime 21:34:27 UTC,
  run_recipe.sh 21:34:44, launch 21:35:06/08. RECIPE.md is left untouched after launch. sha256 at launch:
  RECIPE.md 27b8a1a41c37e147…, run_recipe.sh a067801fa1ef4383…

## 21:35 UTC — launched (iteration 0 = 300 DART demos, both runs in parallel)
```
nohup bash exp/r2_stack/run_recipe.sh seed0 0 15000 > exp/r2_stack/seed0.log 2>&1 &
nohup bash exp/r2_stack/run_recipe.sh seed1 1 17000 > exp/r2_stack/seed1.log 2>&1 &
```

### iteration 0 collection (measured)
| run | seeds | episodes | DART success | frames | disk | wall (3 workers) |
|---|---|---|---|---|---|---|
| seed0 | 15000–15299 | 300/300 written, 0 errors | 280/300 (0.933) | 38,600 | 288 MB | 85 s |
| seed1 | 17000–17299 | 300/300 written, 0 errors | 277/300 (0.923) | 40,407 | 300 MB | 97 s |
BC trains on the successful demos only (library default): seed0 28,620 train frames → 8,940 steps (20 epochs);
seed1 29,170 → 9,100 steps. Both trainings on cuda:0 (GPU0 ~28–29 GB free), ~0.028 s/step.

### iteration 0 result (BC on DART demos = `bc_v2` for seed0) — val 50000–50099, 100 eps per condition
| run | train steps / device / time | val nominal (avg steps) | val real_perturb (avg steps) | iteration wall |
|---|---|---|---|---|
| seed0 | 8,940 / cuda:0 / 3.7 min | 56/100 (85.1) | 47/100 (94.6) | 6.6 min |
| seed1 | 9,100 / cuda:0 / 3.8 min | 71/100 (94.4) | 68/100 (90.1) | 6.5 min |
(round-1 exp_stack main iter0 on the same val seeds: 51/100, 41/100 — CPU-trained, 265 demos.)
21:41:42 both drivers started iteration 1 (β 0.5; seed0 seeds 15300–15499, seed1 17300–17499).
- 21:46 iteration 1 (β 0.5, 200 mixture rollouts, all on cuda:0): seed0 val 75/100 nom, 72/100 real (4.4 min);
  seed1 91/100, 81/100 (4.2 min).
- 21:50 iteration 2 (β 0.25): seed0 90/100, 82/100; seed1 99/100, 89/100 (4.3–4.4 min each). exp/r2_stack 1.2 GB.
  Load average 18 / 48 cores, GPU0 ~30 GB free.
- 21:55 iteration 3 (β 0, pure student rollouts; student collect success seed0 0.88, seed1 0.94): seed0 val 92/100, 81/100; seed1 97/100, 88/100.
- 21:59 iteration 4 (β 0; student collect success 0.88 / 0.87): seed0 val 96/100, 93/100; seed1 98/100, 93/100. Each run ~970 MB.
- 22:02 iteration 5 (β 0; student collect success 0.93 / 0.94): seed0 val 97/100, 95/100; seed1 100/100, 96/100.
- 22:05 iteration 6 (β 0; student collect success 0.96 / 0.96): seed0 val 98/100, 94/100; seed1 100/100, 95/100.
  seed0 ALL ITERATIONS COMPLETE 22:05:29, seed1 22:05:02 (each run 30 min wall).

## 22:05 UTC — recipe adherence verified, models FROZEN
Checked every iteration's `data/iter<i>/collect_summary.json` and `ckpt/iter<i>/config.json` + `train_result.json`:
seeds/β/actor exactly as RECIPE.md, expert_variant v1, perturb mix, iteration 0 = 20 epochs from scratch, iterations
1–6 warm-started from the previous iteration with 8 epochs capped at 6000 steps (iteration 1 = 5432 / 5560 steps =
8 epochs < cap; iterations 2–6 = 6000), aux 0.1, n_exec 2, train seed 0 / 1, all 14 trainings on cuda:0,
every stage succeeded at attempt 1 (no retries, no errors). Final aggregates: seed0 1480 episodes / 151,736 frames,
seed1 1477 / 148,658 (failed DART demos dropped: 20 / 23).
| method | checkpoint | sha256 (16) | written |
|---|---|---|---|
| bc_v2 | exp/r2_stack/seed0/ckpt/iter0/ckpt_last.pt | 1dfa9dd97e05fce7 | 21:40:12 |
| bc_dagger_v2 | exp/r2_stack/seed0/ckpt/iter6/ckpt_last.pt | 80e9d04a393076ba | 22:04:54 |
| bc_dagger_v2_seed1 | exp/r2_stack/seed1/ckpt/iter6/ckpt_last.pt | b93148fb98839d95 | 22:04:19 |
(seed1 iter0 = db6421a43703c6c5, not a reported method.)

## 22:05:56 UTC — confirmatory evaluation started (seeds 100100–100199, each model × condition once; confirm.sh)
```
nohup bash -c "bash exp/r2_stack/confirm.sh seed0 6 bc_dagger_v2 3; bash exp/r2_stack/confirm.sh seed0 0 bc_v2 3" > exp/r2_stack/confirm_seed0.log 2>&1 &
nohup bash exp/r2_stack/confirm.sh seed1 6 bc_dagger_v2_seed1 3 > exp/r2_stack/confirm_seed1.log 2>&1 &
```
- 22:07 confirmatory cells done (results/r2_stack_confirm.json): bc_dagger_v2 nominal 99/100 (79.8 steps),
  real 92/100 (81.4), hard 80/100 (140.4); bc_dagger_v2_seed1 100/100 (77.5), 93/100 (81.3), 73/100 (153.6).
  bc_v2 cells running (3 workers).

## 22:08 UTC — failure diagnosis of the final models on VAL seeds 50000–50099 (diag_eval.py, 3 workers)
- 22:07–22:09 bc_v2 cells done: nominal 56/100 (98.6 steps), real 51/100 (104.8), hard 29/100 (162.7).

### Confirmatory table (results/r2_stack_confirm.json; seeds 100100–100199; each cell evaluated once; 0 errored episodes;
every failure is a 400-step timeout)
| method | checkpoint | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc_v2 | seed0/ckpt/iter0 | 56/100 (98.6) | 51/100 (104.8) | 29/100 (162.7) |
| bc_dagger_v2 | seed0/ckpt/iter6 | 99/100 (79.8) | 92/100 (81.4) | 80/100 (140.4) |
| bc_dagger_v2_seed1 | seed1/ckpt/iter6 | 100/100 (77.5) | 93/100 (81.3) | 73/100 (153.6) |
Exact commands: `confirm_commands.log` (learn.evaluate --policy learned --ckpt <ckpt> --task stack --condition <c>
--seed-start 100100 --num-episodes 100 --num-workers 3 --device cpu --n-exec 2 --name r2_stack_confirm --method <m>).
Order: bc_dagger_v2 / bc_dagger_v2_seed1 (parallel, 3 workers each) nominal → real → hard, then bc_v2 nominal → real → hard.

### Failure diagnosis on VAL seeds (diag_eval.py, privileged state only logged; reproduces the val records exactly)
- seed0 iter6 real_perturb 94/100: 6 failures = no_grasp 4 (seeds 50018, 50082, 50085, 50095), still_holding 2 (50042,
  50090); nominal 98/100: no_grasp 1 (50058), green_disturbed 1 (50082: grasped twice, pushed green 2.9 cm, then hovers).
- seed1 iter6 real_perturb 95/100: no_grasp 4 (50027, 50032, 50052, 50082), still_holding 1 (50051).
- All failures are 400-step timeouts. Contact sheets viewed (diag/*.png): no_grasp = the gripper reaches the red cube
  by t≈50–100 and then hovers motionless above it for 300 steps without closing (50018: cube face ~45° to the jaws in
  the wrist view, the wrist never rolls; 50052: cube nearly aligned but offset low in the wrist image, never descends);
  still_holding = red lifted and carried over green (end xy offset 0.6–1.6 cm), held 0.4–2.4 cm above its resting
  height, never lowered/released. Same deadlock family as round 1.

### Context (read 22:19, AFTER freezing and after my confirmatory runs; other agents' records on the same seeds)
results/confirm_stack.json + confirm_baseline_*stack*.json (confirm_eval agent): rule_based 100 / 99 / 91,
rule_based_front 100 / 66 / 17, round-1 bc_dagger 97 / 92 / 69 (seed1 98/94/67, seed2 98/92/69, explore 99/96/77),
round-1 bc 66 / 43 / 18, teacher 100 / 100 / 100. Paired exact McNemar (uncorrected):
- vs rule_based: nominal tie (99 vs 100, 100 vs 100); real 92 vs 99 (p = 0.039), 93 vs 99 (p = 0.031); hard 80 vs 91
  (p = 0.035), 73 vs 91 (p = 0.0021) → round-2 students still do NOT beat rule_based; significantly worse on real/hard.
- vs rule_based_front: real 92/93 vs 66 (p ≤ 6e-6), hard 80/73 vs 17 (p ≤ 7e-14) → better.
- vs round-1 bc_dagger (same seeds): real 92 vs 92 (p = 1), 93 vs 92 (p = 1); hard 80 vs 69 (p = 0.08), 73 vs 69
  (p = 0.64); nominal 99/100 vs 97 (n.s.) → no significant change from round 1.
- bc_v2 vs round-1 bc: 56 vs 66 (p = 0.087), 51 vs 43 (p = 0.33), 29 vs 18 (p = 0.061) → n.s.

## 22:18 UTC — cleanup
Wrote `seed{0,1}/data_manifest.json` (per-episode seed/actor/perturb/β/success/steps/student fraction for all 1500
episodes per run; seeds verified: seed0 15000–16499, seed1 17000–18499, all unique, all in my range), then deleted the
raw `data/iter*/ep_*.npz` (peak usage 2.6 GB at 22:05, now 224 MB). Kept: checkpoints (ckpt_last + ckpt_best per
iteration), collect_summary.json, dagger_log.json, dagger_config_iter*.json, logs, diag/.
Wall time: training 21:35:06 → 22:05:29 (both runs in parallel, 30.4 min each); confirmatory 22:05:56 → 22:08:58.
RECIPE.md and run_recipe.sh hashes unchanged since launch (27b8a1a41c37e147…, a067801fa1ef4383…).
