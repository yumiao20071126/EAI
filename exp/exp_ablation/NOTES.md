# exp_ablation — running log (task: lift ablations of the student recipe; training seeds 30000-39999)

Agent: exp_ablation. Launched 2026-12-01 15:59 UTC. All commands run from /home/qhhu/yushi/proj with
`export MUJOCO_GL=egl`, PY=.venv/bin/python. Limits: <= 6 env workers, <= 8 torch threads, <= 4 GB under exp/exp_ablation.
Nothing in proj/so101sim, proj/learn, proj/baseline, proj/report is edited.

## Design (fixed before any result was seen)
Reference = learn/README lift recipe with the same budget: 300 iteration-0 DART demos (sigma 0.02 x U(0.5,1.5), perturb mix),
4 DAgger iterations x 150 rollouts (beta 0.5/0.25/0.125/0.0625), BC 20 epochs, then 8 epochs per iteration over the
aggregate (warm start), cameras front+right_wrist, default model/augmentation/aux loss, n_exec 2.
Each ablation changes exactly ONE factor:

| method | change | command difference |
|---|---|---|
| abl_no_dart | iteration-0 demos from the clean expert | `--demo-actor expert` |
| abl_no_dr | all data + DAgger rollouts nominal only (no domain randomization; image augmentation unchanged) | `--perturb none` |
| abl_no_wrist | front camera only | `--cameras front` |
| abl_bc_equal_data | pure BC on 900 DART demos (= 300 + 4x150 episodes), 20 epochs, no DAgger | `--n-demos 900 --iterations 0` |

Full-recipe reference: exp_lift runs exactly the README recipe with the same budget (exp/exp_lift/NOTES.md, 16:03 entry,
out dir exp/exp_lift/main, seeds 0-299 / 2000-5149). I point to it; if time allows I additionally run the same recipe
with MY seeds as `abl_full_ref` (seed-matched reference), see below.

Seeds (all in my range 30000-39999): iteration-0 demos 30000-30299 (bc900: 30000-30899); DAgger iteration i:
30000 + 1000*i + [0,150) -> 31000-31149, 32000-32149, 33000-33149, 34000-34149. Same seeds for every ablation.
Validation: 50000-50049 after every iteration inside the loop (50 eps/condition, files
`results/exp_ablation_iterval_<job>.json`), and 50000-50199 (200 eps/condition) for the final checkpoint
(`results/exp_ablation_val.json`, canonical method strings). No checkpoint selection: the final model is ALWAYS the
last-iteration checkpoint (`ckpt/iter4/ckpt_last.pt`, bc900: `ckpt/iter0/ckpt_last.pt`).
Test: 100000-100099, each final checkpoint ONCE per condition (nominal, real_perturb) -> `results/exp_ablation_test.json`.
hard_perturb (eval-only, optional) only after all trainings are frozen.

Resources: two lanes (= at most two trainings at a time), each `--num-workers 2` for collection/in-loop val,
`--train.num-threads 4 --train.data.decode-threads 2 --train.device auto`; final evals 3 workers, serialized across lanes
with flock -> at most 5 env workers and 8 torch threads at any time.

Scripts: `exp/exp_ablation/abl_dagger.py` = learn.dagger.run_dagger unchanged, except that each collection is re-run
(resumable) until ALL requested episodes exist (EGL env creation fails intermittently on the full GPUs and learn.collect
would otherwise just skip those episodes = silently smaller budget). `exp/exp_ablation/lane.sh` = per-job driver
(training -> val 200 -> test once). Logs: `exp/exp_ablation/logs/<job>.log`, `logs/lanes.log`;
per-iteration summary `exp/exp_ablation/<job>/dagger_log.json`.

## Log
### 16:05 UTC — launched two lanes (GPU at launch: GPU0 ~0.4-0.8 GB free, GPU1 ~0.03 GB -> trainings fall back to CPU)
```
printf "no_wrist\nbc900\n" > exp/exp_ablation/queue.txt          # jobs pulled by whichever lane is free first
nohup setsid bash exp/exp_ablation/lane.sh A no_dart &           # then queue
nohup setsid bash exp/exp_ablation/lane.sh B no_dr &             # then queue
```
Each job runs (see lane.sh for the exact strings):
```
$PY exp/exp_ablation/abl_dagger.py --task lift --n-demos 300 --iterations 4 --rollouts-per-iter 150 --train.epochs 20 \
  --epochs-per-iter 8 --val-episodes 50 --num-workers 2 --train.num-threads 4 --train.data.decode-threads 2 \
  --train.device auto --demo-seed-start 30000 --dagger-seed-base 30000 <ABLATION FLAG> --out-dir exp/exp_ablation/<job> \
  --results-name exp_ablation_iterval_<job>
#   no_dart: --demo-actor expert | no_dr: --perturb none | no_wrist: --cameras front
#   bc900:   --n-demos 900 --iterations 0 (no DAgger flags)
for c in nominal real_perturb: $PY -m learn.evaluate --policy learned --ckpt <final ckpt> --task lift --condition $c \
  --seed-start 50000 --num-episodes 200 --num-workers 3 --name exp_ablation_val --method <method> --notes "..."
for c in nominal real_perturb: $PY -m learn.evaluate ... --seed-start 100000 --num-episodes 100 --name exp_ablation_test ...
```

### 16:08-16:25 UTC — CPU oversubscribed; GPU-aware restarts (infrastructure only, recipe unchanged)
- Machine load average rose from ~13 to ~88 (48 cores) right after all agents started; my 4-thread CPU trainings run at
  0.39-0.45 s/step (vs ~0.28 s/step at the start). At that speed a full ablation takes ~2-3 h on CPU -> not all four
  would finish before 20:30. GPU memory: GPU0 0.4-1.9 GB free, GPU1 0.03-0.75 GB free (fluctuating).
- 16:19 I killed the no_dr iteration-0 CPU training (step 2000/6080) to let it restart on GPU0 (1.88 GB free at that
  moment); by the time the resumed run picked its device the GPU had 1.57 GB free -> CPU again. ~14 min of no_dr
  training lost (no data/results affected; the iteration-0 training simply restarted from scratch).
- 16:22 abl_dagger.py extended (see its docstring): the training child picks its device BEFORE loading data and reserves
  its capped GPU memory; a CPU training is restarted from scratch on a GPU that becomes free (>= 1.7 GB, same rule as
  `--train.device auto`) if >= 8 min of CPU work remain. Same train() code, same config and seed; only the device
  differs (the device of every stage is recorded in ckpt/iter<i>/config.json meta.device).
- 16:22 lane B (no_dr) restarted with `lane2.sh` (= lane.sh with 6 instead of 3 retry attempts) and the new wrapper;
  no_dr iteration 0 restarted from scratch (data kept). An orphaned old no_dr process (left over because my first kill
  did not reach the children) was killed at 16:23 before it could write anything (it was in iteration-0 training).
- Lane A (no_dart) is restarted the same way right after its iteration-0 training finishes (resume skips the finished
  training; only the iteration-0 in-loop val eval is re-run -> duplicate, identical-seed record in
  results/exp_ablation_iterval_no_dart.json possible).

### 16:24-16:31 UTC — iteration 0 results (in-loop val, seeds 50000-50049, 50 eps/condition)
- 16:24:14 the GPU-aware wrapper caught GPU0 with >= 1.7 GB free and restarted no_dr iteration-0 training on cuda:0
  (CPU run had ~34 min left): 6080 steps in 4.6 min.
- no_dr  iter 0 (BC, 300 DART demos, nominal only; 295 kept, 20236 frames): val nominal 49/50 = 0.98, real_perturb 47/50 = 0.94.
- no_dart iter 0 (BC, 300 clean-expert demos, mix; 300 kept, 12999 frames — clean demos are shorter): val nominal
  42/50 = 0.84, real_perturb 29/50 = 0.58  (CPU, 3840 steps, 23.5 min).
- 16:29:38 lane A restarted with lane2.sh after no_dart iteration-0 training finished (training skipped on resume).
- queue now: no_wrist, bc900, full_ref (full_ref = optional seed-matched reference; only if time allows).

### 16:51 UTC — abl_no_dart DONE (training 16:05-16:49, final evals 16:49-16:51)
In-loop val (50000-50049): iter0 42/50, 29/50 -> iter1 46/50, 36/50 -> iter2 47/50, 44/50 -> iter3 50/50, 49/50 ->
iter4 50/50, 50/50 (nominal, real_perturb). Stages 1-4 trained on cuda:0 (GPU-aware wrapper), stage 0 on CPU.
Final = no_dart/ckpt/iter4/ckpt_last.pt (900 episodes, 40283 frames in the last aggregate).
- VAL 50000-50199: nominal 200/200 (avg steps 43.4), real_perturb 197/200 (44.3; failed seeds 50051, 50078, 50104).
- TEST 100000-100099 (once): nominal 100/100 (43.29), real_perturb 100/100 (43.61). No errored episodes.

### 17:00 UTC — abl_no_dr DONE (training 16:22-16:58, final evals 16:58-17:00)
In-loop val (50000-50049), nominal / real_perturb: iter0 49/50, 47/50 -> iter1 50/50, 49/50 -> iter2 50/50, 45/50 ->
iter3 50/50, 44/50 -> iter4 50/50, 47/50. All five stages ended up on cuda:0 (stage 0 after the 16:24 restart).
Final = no_dr/ckpt/iter4/ckpt_last.pt (895 episodes, 45774 frames; all nominal).
- VAL 50000-50199: nominal 200/200 (43.3), real_perturb 185/200 = 0.925 (52.0). All 15 failures time out at 300 steps.
- TEST 100000-100099 (once): nominal 100/100 (43.17), real_perturb 93/100 (49.33); failures (all 300-step timeouts):
  100014, 100020, 100031, 100049, 100052, 100055, 100056. No errored episodes.
- Note: with nominal-only DAgger the real_perturb val did not improve over iterations (47 -> 49 -> 45 -> 44 -> 47 of 50).

### 17:11 UTC — abl_no_wrist DONE (lane A, training 16:51-17:09, all stages ended on cuda:0)
In-loop val (50000-50049), nominal / real_perturb: iter0 44/50, 36/50 -> iter1 44/50, 41/50 -> iter2 46/50, 43/50 ->
iter3 46/50, 35/50 -> iter4 47/50, 39/50. Final = no_wrist/ckpt/iter4/ckpt_last.pt (896 episodes, 64281 frames: the
front-only student times out more often during DAgger rollouts, those 300-step episodes are kept -> more frames).
- VAL 50000-50199: nominal 191/200 = 0.955 (52.6), real_perturb 134/200 = 0.670 (68.6). All failures are 300-step timeouts.
- TEST 100000-100099 (once): nominal 93/100 (55.05), real_perturb 56/100 (67.54). All failures are 300-step timeouts.

### 17:13 UTC — abl_bc_equal_data DONE (lane B, 900 DART demos collected 17:00-17:04, training on cuda:0 from the start)
900 demos collected (expert(DART) success 0.987), 888 kept, 62805 frames; 18680 steps (20 epochs) in 8.3 min.
In-loop val (50000-50049): nominal 50/50, real_perturb 50/50.
- VAL 50000-50199: nominal 200/200 (42.8), real_perturb 197/200 (43.6; failures 50063, 50067, 50104, timeouts).
- TEST 100000-100099 (once): nominal 100/100 (42.63), real_perturb 99/100 (43.57; failure 100066, timeout).
No errored episodes in any final eval so far.

### 17:13-17:15 UTC — housekeeping, optional replicates
- Deleted the training data (data/iter*) of no_dart, no_dr, no_wrist, bc900 after their test evals (disk 1.8 GB -> 0.4 GB);
  checkpoints, logs and dagger_log.json (collection stats per iteration) are kept. Collections were complete
  (300 + 4 x 150 episode files; 900 for bc900).
- Lane A: abl_full_ref (seed-matched full recipe, same seeds as the ablations) started 17:11 (optional reference; the
  report's "full model" row is exp_lift's bc_dagger).
- OPTIONAL training-seed replicates (lane3.sh, jobs rep2_*): identical commands with independent seeds (demos 35000-35299,
  DAgger 36000-39149, bc900 demos 35000-35899, --train.seed 1). Method strings `<method>_rep2`, results in
  results/exp_ablation_rep2_{val,test}.json (separate names so the report builder never mixes them with the primary
  canonical records). Order: rep2_no_wrist (lane B, started 17:15), then queue3: rep2_no_dr, rep2_full_ref, rep2_bc900,
  rep2_no_dart. Each replicate's final checkpoint is a separate model -> evaluated once on the test seeds.
- hard_perturb (HARD_READY at 16:06): evaluated only after all primary trainings (incl. abl_full_ref) are finished.

### 17:16 UTC — reference decision: exp_lift's run is NOT the same-budget README recipe -> abl_full_ref is needed
exp/exp_lift/NOTES.md (read 17:15): exp_lift capped every DAgger-iteration training at 2500 optimizer steps
(`--iter-max-steps 2500`, decided 16:43 because of the CPU load; the README recipe trains 8 full epochs over the aggregate,
~3200-5600 steps), had 290 instead of 300 iteration-0 demos (10 EGL-errored seeds), plans 2 extra beta=0 iterations x 300
rollouts and selects its bc_dagger checkpoint over iterations on val. So I do not use it as the same-budget reference;
my abl_full_ref (exact README budget, same seeds 30000-34149 as the ablations, last-iteration checkpoint) is the
reference row of this ablation study. exp_lift's `bc` test record (its iteration-0 = BC on 287 kept DART demos):
nominal 95/100, real_perturb 89/100 (results/exp_lift_test.json) — quoted only for context.

### 17:38 UTC — abl_full_ref DONE (lane A, training 17:11-17:35; all stages ended on cuda:0)
In-loop val (50000-50049), nominal / real_perturb: iter0 48/50, 47/50 -> iter1 50/50, 49/50 -> iter2 50/50, 50/50 ->
iter3 50/50, 50/50 -> iter4 50/50, 49/50. Final = full_ref/ckpt/iter4/ckpt_last.pt (896 episodes, 47251 frames).
(Consistency check: its iteration-0 data = 296 kept episodes / 20760 frames, identical to no_wrist's iteration 0 —
same seeds, same DART noise; the camera set does not change the physics.)
- VAL 50000-50199: nominal 200/200 (42.6), real_perturb 197/200 (44.5; failures 50035, 50059, 50171, timeouts).
- TEST 100000-100099 (once): nominal 99/100 (42.61; failure 100078, timeout), real_perturb 100/100 (43.87).
All 5 primary trainings are now finished/frozen -> hard_perturb test evals of the 5 final checkpoints (17:39, once each,
`bash exp/exp_ablation/hard_evals.sh exp_ablation_test full_ref=abl_full_ref no_dart=abl_no_dart no_dr=abl_no_dr
no_wrist=abl_no_wrist bc900=abl_bc_equal_data`), before lane A continues with the optional replicates.

### 17:39-17:42 UTC — hard_perturb TEST (held-out, eval-only; each frozen final checkpoint once; results/exp_ablation_test.json)
| method | hard_perturb test 100000-100099 | avg steps (success) |
|---|---|---|
| abl_full_ref | 91/100 | 79.3 |
| abl_no_dart | 82/100 | 80.2 |
| abl_no_dr | 85/100 | 85.8 |
| abl_no_wrist | 25/100 | 110.3 |
| abl_bc_equal_data | 95/100 | 73.5 |
All failures are 300-step timeouts; no errored episodes. Nothing was trained, tuned or selected on these numbers.
- 17:42 lane B finished training rep2_no_wrist (replicate); lane A restarted with `lane3.sh A` (pulls queue3: rep2_no_dr,
  then rep2_full_ref, rep2_bc900, rep2_no_dart). Replicates' hard_perturb evals (if any) only after their trainings end.

### 17:44 UTC — replicate rep2_no_wrist DONE (seeds 35000+, --train.seed 1; results/exp_ablation_rep2_{val,test}.json)
In-loop val (50000-50049) iter0 43/50, 33/50 -> iter4 45/50, 31/50. Final = rep2_no_wrist/ckpt/iter4/ckpt_last.pt.
- VAL 50000-50199: nominal 187/200 (47.9), real_perturb 125/200 (68.2).
- TEST 100000-100099 (once): nominal 98/100 (48.99), real_perturb 57/100 (70.19).
-> the no-wrist-camera effect replicates (primary run: test 93/100, 56/100).

### 18:08-18:10 UTC — replicates rep2_no_dr and rep2_full_ref DONE (seeds 35000+, --train.seed 1)
- rep2_no_dr  in-loop val iter0..4 (nominal/real, of 50; from rep2_no_dr/dagger_log.json): 49/49, 50/48, 50/45, 50/45, 50/45.
  VAL 200: nominal 200/200 (43.0), real_perturb 182/200 = 0.91 (48.5). TEST once: nominal 100/100 (43.18), real_perturb 91/100 (47.33).
- rep2_full_ref in-loop val iter0..4 (from rep2_full_ref/dagger_log.json): 48/48, 49/49, 50/49, 50/50, 50/50.
  VAL 200: nominal 200/200 (42.9), real_perturb 200/200 (43.9). TEST once: nominal 100/100 (42.97), real_perturb 100/100 (43.95).
-> no-DR effect under real_perturb replicates (primary 93/100, replicate 91/100 vs full recipe 100/100 and 100/100).
- 18:08 lane A started rep2_bc900, 18:09 lane B rep2_no_dart (last replicates).

### 18:20 UTC — lift completely done -> STACK ablations added (task text: "add stack only if lift is completely done early")
Same scripts/recipe with `--task stack` (`lane_stack.sh`; README stack recipe budget: 300 DART demos + 4 x 150 rollouts,
20 + 8/iter epochs, cameras front+right_wrist, last-iteration checkpoint). Stack training seeds (my range): demos
30000-30299 (bc900: 30000-30899), DAgger 31000-34149, --train.seed 0. Canonical method strings with task=stack in
results/exp_ablation_{val,test}.json. exp_stack's own run is not the same-budget recipe either (extra beta=0
iterations, selected iteration 6; exp/exp_stack/NOTES.md), so a stack abl_full_ref is run first.
Priority (time-boxed; no new stack job starts after 19:30 UTC so that its test eval lands before 20:30):
lane A stack_full_ref, lane B stack_bc900 (DAgger vs equal data = the open question from lift), then queue_stack:
stack_no_wrist, stack_no_dr, stack_no_dart. Both lanes start when the last lift replicates (rep2_bc900, rep2_no_dart) finish.

### 18:22-18:29 UTC — last lift replicates DONE + replicate hard_perturb tests
- rep2_bc900: 900 DART demos (seeds 35000-35899; 885 kept, 59788 frames), 17760 steps on cuda:0 (7.6 min).
  In-loop val 50/50, 50/50. VAL 200: 200/200 (42.5), 199/200 (43.6). TEST once: nominal 100/100 (42.6), real_perturb 99/100 (43.4).
- rep2_no_dart: in-loop val iter0..4 (nominal/real of 50): 41/36, 46/43, 49/47, 50/49, 50/50.
  VAL 200: 200/200 (43.1), 197/200 (43.5). TEST once: nominal 99/100 (43.4), real_perturb 98/100 (43.7).
- hard_perturb TEST of the 5 frozen replicate checkpoints (once each, 2 workers, results/exp_ablation_rep2_test.json):
  abl_full_ref_rep2 98/100 (74.4), abl_no_dart_rep2 79/100 (76.9), abl_no_dr_rep2 81/100 (87.2),
  abl_no_wrist_rep2 31/100 (105.4), abl_bc_equal_data_rep2 98/100 (72.8). All 50 replicate + primary records: 0 errored episodes.

### LIFT SUMMARY (TEST 100000-100099, successes/100 per training seed: primary / rep2; avg steps on success in brackets)
| method | nominal | real_perturb | hard_perturb (held out) |
|---|---|---|---|
| abl_full_ref (README recipe) | 99 (42.6) / 100 (43.0) | 100 (43.9) / 100 (44.0) | 91 (79.3) / 98 (74.4) |
| abl_no_dart | 100 (43.3) / 99 (43.4) | 100 (43.6) / 98 (43.7) | 82 (80.2) / 79 (76.9) |
| abl_no_dr | 100 (43.2) / 100 (43.2) | 93 (49.3) / 91 (47.3) | 85 (85.8) / 81 (87.2) |
| abl_no_wrist | 93 (55.1) / 98 (49.0) | 56 (67.5) / 57 (70.2) | 25 (110.3) / 31 (105.4) |
| abl_bc_equal_data | 100 (42.6) / 100 (42.6) | 99 (43.6) / 99 (43.4) | 95 (73.5) / 98 (72.8) |
Pooled over both seeds (200 test episodes): hard_perturb full_ref 189, no_dart 161, no_dr 166, no_wrist 56, bc900 193;
real_perturb full_ref 200, no_dart 198, no_dr 184, no_wrist 113, bc900 198.
Reading: wrist camera >> DR > DART for robustness; DART/DR effects show up mainly under hard_perturb (and DR also under
real_perturb); on lift, DAgger gives NO measurable gain over pure BC on the same number of DART episodes (900).

### 18:41-18:45 UTC — STACK abl_full_ref and abl_bc_equal_data DONE (GPU0 had ~30 GB free from ~18:25 -> all on cuda:0)
- stack abl_full_ref: iteration-0 demos 300 DART (expert(DART) success 0.91 -> 273 kept, 30025 frames).
  In-loop val (50000-50049) nominal/real of 50: iter0 24/25 -> iter1 40/33 -> iter2 46/44 -> iter3 49/49 -> iter4 49/49.
  Final = stack_full_ref/ckpt/iter4/ckpt_last.pt (873 episodes, 82059 frames).
  VAL 200: nominal 193/200 (79.1), real_perturb 190/200 (81.2). TEST once: nominal 97/100 (78.36), real_perturb 91/100 (85.63).
- stack abl_bc_equal_data: 900 DART demos (seeds 30000-30899, success 0.902 -> 812 kept, 91436 frames), 27160 steps, 8.4 min.
  In-loop val 46/50, 47/50. VAL 200: nominal 179/200 (74.7), real_perturb 181/200 (77.1).
  TEST once: nominal 92/100 (81.68), real_perturb 89/100 (88.96).
  All stack failures so far are 400-step timeouts; no errored episodes.
-> on stack, BC with 900 DART demos is far better than BC with 300 (in-loop iter-0 val 46-47/50 vs 24-25/50), and the
   full DAgger recipe is moderately better than equal-data BC on val (193 vs 179 nominal, 190 vs 181 real, of 200);
   on test the gap is 97 vs 92 and 91 vs 89 (of 100, within noise).
- 18:43 lane B started stack_no_wrist, 18:45 lane A stack_no_dr; stack_no_dart next if a lane frees before 19:30.

### 19:02-19:07 UTC — STACK abl_no_wrist and abl_no_dr DONE
- stack abl_no_wrist: VAL 200: nominal 172/200 (101.5), real_perturb 80/200 (116.3).
  TEST once: nominal 81/100 (95.70), real_perturb 33/100 (138.64).
- stack abl_no_dr: VAL 200: nominal 199/200 (77.7), real_perturb 143/200 = 0.715 (94.1).
  TEST once: nominal 100/100 (82.54), real_perturb 74/100 (102.12).
- 19:02 lane B started stack_no_dart (last stack ablation, before the 19:30 cutoff).
- 19:07 lane A: OPTIONAL stack replicate rep2_stack_full_ref (lane_stack_rep2.sh = lane_stack.sh with seeds 35000+,
  --train.seed 1, methods *_rep2 in results/exp_ablation_rep2_{val,test}.json); rep2_stack_bc900 follows on lane B after
  stack_no_dart (to check the DAgger-vs-equal-data gap on stack with a second training seed).

### 19:22-19:27 UTC — STACK abl_no_dart DONE; all 5 primary stack models frozen -> stack hard_perturb tests
- stack abl_no_dart: iteration-0 300 clean-expert demos (300 kept, 22168 frames). In-loop val nominal/real of 50:
  iter0 19/14 -> iter1 31/23 -> iter2 36/33 -> iter3 43/39 -> iter4 49/40.
  VAL 200: nominal 195/200 (77.4), real_perturb 170/200 (81.3). TEST once: nominal 92/100 (78.40), real_perturb 85/100 (84.99).
- stack in-loop val of the other runs (nominal/real of 50): no_dr 23/11 -> 36/23 -> 46/33 -> 48/36 -> 49/38;
  no_wrist 26/20 -> 30/24 -> 30/20 -> 42/27 -> 40/19.
- stack hard_perturb TEST (held-out, eval-only, once each, `TASK=stack NW=2 bash hard_evals.sh exp_ablation_test ...`):
  abl_full_ref 62/100 (143.8), abl_no_dart 27/100 (153.7), abl_no_dr 37/100 (168.1), abl_no_wrist 13/100 (205.3),
  abl_bc_equal_data 59/100 (132.9). All 50 primary records (lift+stack): 0 errored episodes; all failures are timeouts.

### STACK SUMMARY (TEST 100000-100099, one training seed; avg steps on success)
| method | nominal | real_perturb | hard_perturb (held out) | VAL nominal / real (of 200) |
|---|---|---|---|---|
| abl_full_ref (README recipe) | 97 (78.4) | 91 (85.6) | 62 (143.8) | 193 / 190 |
| abl_no_dart | 92 (78.4) | 85 (85.0) | 27 (153.7) | 195 / 170 |
| abl_no_dr | 100 (82.5) | 74 (102.1) | 37 (168.1) | 199 / 143 |
| abl_no_wrist | 81 (95.7) | 33 (138.6) | 13 (205.3) | 172 / 80 |
| abl_bc_equal_data | 92 (81.7) | 89 (89.0) | 59 (132.9) | 179 / 181 |
- 19:27 deleted exp/exp_ablation/full_ref/data (lift full_ref final model evaluated incl. hard; collections were complete: 301/151/151/151/151 files incl. summaries).

### 19:28-19:30 UTC — OPTIONAL stack replicate rep2_stack_full_ref DONE (seeds 35000+, --train.seed 1)
In-loop val (nominal/real of 50): iter0 36/30 -> iter1 42/40 -> iter2 49/44 -> iter3 49/46 -> iter4 49/47.
VAL 200: nominal 196/200 (76.5), real_perturb 182/200 (82.0). TEST once: nominal 99/100 (78.05), real_perturb 90/100 (90.08).
(primary stack abl_full_ref: VAL 193/190, TEST 97/91.)

### 19:36-19:39 UTC — OPTIONAL stack replicate rep2_stack_bc900 DONE + stack replicate hard tests; all work finished
- rep2_stack_bc900: 900 DART demos (seeds 35000-35899, success 0.930 -> 837 kept, 93718 frames), 27960 steps on cuda:0 (8.0 min).
  In-loop val 49/50, 47/50. VAL 200: nominal 193/200 (74.6), real_perturb 189/200 (77.4).
  TEST once: nominal 97/100 (76.73), real_perturb 95/100 (76.48).
- hard_perturb TEST (once each): abl_full_ref_rep2 (stack) 56/100 (142.2), abl_bc_equal_data_rep2 (stack) 84/100 (133.0).
- Final check of results files: exp_ablation_val.json 20 records, exp_ablation_test.json 30, exp_ablation_rep2_val.json 14,
  exp_ablation_rep2_test.json 21; no errored episodes, no duplicate (method, task, condition) within a file, seeds fields
  50000-50199 (val) / 100000-100099 (test). In-loop val records: results/exp_ablation_iterval_<job>.json.
- Disk at the end: ~1.0 GB under exp/exp_ablation (all training data deleted after the final evals; checkpoints kept).
- No lanes/background jobs of mine are left running.

## FINAL SUMMARY (all numbers measured; TEST = seeds 100000-100099, each final checkpoint evaluated once per condition)

LIFT (two independent training seeds per configuration: primary seeds 30000+ / replicate seeds 35000+; k of 100)
| method | nominal | real_perturb | hard_perturb | VAL 200 nominal / real (primary; rep2) |
|---|---|---|---|---|
| abl_full_ref (README recipe) | 99 / 100 | 100 / 100 | 91 / 98 | 200/197 ; 200/200 |
| abl_no_dart | 100 / 99 | 100 / 98 | 82 / 79 | 200/197 ; 200/197 |
| abl_no_dr | 100 / 100 | 93 / 91 | 85 / 81 | 200/185 ; 200/182 |
| abl_no_wrist | 93 / 98 | 56 / 57 | 25 / 31 | 191/134 ; 187/125 |
| abl_bc_equal_data (BC, 900 DART demos) | 100 / 100 | 99 / 99 | 95 / 98 | 200/197 ; 200/199 |

STACK (primary seeds; full_ref and bc900 also with a replicate; k of 100)
| method | nominal | real_perturb | hard_perturb | VAL 200 nominal / real |
|---|---|---|---|---|
| abl_full_ref (README recipe) | 97 / 99 | 91 / 90 | 62 / 56 | 193/190 ; 196/182 |
| abl_no_dart | 92 | 85 | 27 | 195/170 |
| abl_no_dr | 100 | 74 | 37 | 199/143 |
| abl_no_wrist | 81 | 33 | 13 | 172/80 |
| abl_bc_equal_data (BC, 900 DART demos) | 92 / 97 | 89 / 95 | 59 / 84 | 179/181 ; 193/189 |

Findings: (1) the wrist camera is by far the most important ingredient (lift real 56-57 vs 100, hard 25-31 vs 91-98;
stack real 33 vs 91, hard 13 vs 62). (2) Domain randomization matters whenever the test is perturbed (lift real 93/91
vs 100/100; stack real 74 vs 91; hard lift 85/81 vs 91/98, stack 37 vs 62). (3) DART matters a lot for plain BC
(iteration-0 val lift 42/29 vs 48/47 of 50, stack 19/14 vs 24/25); after 4 DAgger iterations the gap closes on
nominal/real for lift but remains under hard_perturb (lift 82/79 vs 91/98; stack 27 vs 62) and on stack real (85 vs 91).
(4) DAgger vs equal-data BC: with the same number of expert-labelled episodes (900), pure DART-BC is as good as the
full DAgger recipe on lift (all conditions), and on stack it is not consistently worse (seed 1: worse on val/test
nominal; seed 2: equal or better; hard 59/84 vs 62/56). The benefit of "DAgger" over BC-300 seen in the main runs is
therefore largely an amount-of-data effect in this simulator; the claim "DAgger is needed" is NOT supported by these runs.
