# exp_push (explorer) — running log

Agent: exp_push. Launched 2026-12-01 15:59 UTC. Tasks: stack first, then lift, then sort if time remains.
Training seed range: 40000–49999. Val seeds 50000–50199 only for selection. Test 100000–100099 once per final model.
Resource limits: ≤ 6 env workers (`--num-workers 6`), ≤ 8 torch threads, `--train.device auto`, ≤ 4 GB under this dir.
All numbers below are measured; nothing is extrapolated. Comparisons are logged in `FINDINGS.md`.

## FINAL SUMMARY (18:30 UTC) — final models, all tests run exactly once (results/exp_push_test.json, method bc_dagger_explore)

| task | final checkpoint | val 50000–50199 nominal / real (avg steps) | test nominal | test real_perturb | test hard_perturb |
|---|---|---|---|---|---|
| stack | `exp/exp_push/stack_a/ckpt/iter6/ckpt_last.pt` | 199/200 / 189/200 (76.4,75.7 / 79.5,79.1) | 98/100 (80.5) | 95/100 (81.9) | 81/100 (142.4) |
| lift | `exp/exp_push/lift_b/ckpt/iter2/ckpt_last.pt` | 200/200 / 194/200 (43.8,43.0 / 46.3,44.4) | 100/100 (43.3) | 97/100 (45.2) | 91/100 (80.1) |
| sort | `exp/exp_push/sort_b/ckpt/iter5/ckpt_last.pt` | 182/200 / 182/200 (188.8,186.0 / 192.9,191.6) | 91/100 (188.5) | 88/100 (186.9) | 49/100 (361.1) |

Selection rule (fixed before selection): most val successes (nominal + real_perturb) on 50000–50199; hard_perturb only
evaluated on test after freezing. Recipes:
* stack run A: README stack recipe (300 DART demos, aux 0.1) + 6 DAgger iterations, betas 0.5, 0.25, 0, 0, 0, 0,
  rollouts 200,200,200,200,400,400, <= 6000 optimizer steps per iteration (warm start), n_exec 2.
* lift_b: README lift recipe + aux 1.0 + betas 0.5, 0 (2 iterations x 150 rollouts), <= 4000 steps per iteration.
* sort_b: README lighter sort recipe (200 demos, 3 cameras, 12 BC epochs, 100 rollouts/iter, <= 4000 steps/iter)
  + aux 1.0 + betas 0.5, 0, 0, 0, 0 (5 iterations).
(aux 1.0 in lift_b/sort_b turned out not to matter on stack; see FINDINGS.)
Training data deleted after the tests (regenerable from seeds); checkpoints, logs, dagger_log.json kept.

## Commands run (chronological)

### 16:03 stack run A (`run_stack_a.sh`, log `logs/stack_a.log`, out `stack_a/`)
```
python -m learn.dagger --task stack --out-dir exp/exp_push/stack_a --num-workers 6 \
  --n-demos 300 --demo-seed-start 40000 --dagger-seed-base 41000 \
  --iterations 6 --rollouts-per-iter 200 --beta0 0.5 --beta-decay 0.5 \
  --train.epochs 20 --epochs-per-iter 8 --iter-max-steps 6000 --train.device auto --train.num-threads 8 \
  --val-episodes 100 --results-name exp_push_stack_val
```
Differences vs the learn/README default recipe: 6 instead of 4 DAgger iterations, 200 instead of 150 rollouts/iter,
optimizer steps per DAgger iteration capped at 6000 (CPU budget), 100 instead of 50 val episodes per condition.
Seeds: demos 40000–40299, DAgger iter i rollouts 41000+1000·i+[0,200).
- 16:04 iter-0 collection: 300 DART demos, expert success 272/300 (28 failed demos dropped), 30644 frames used, 312 MB.
- 16:05–16:10 iter-0 BC training on cuda:0 (2281 MB free at start), 9040 steps, 4.8 min.
- 16:10 killed and restarted the same command with `--num-workers 4` (to keep 2 env workers free for diagnosis runs;
  learn.dagger is resumable: collection/training were skipped, only the iter-0 val was re-run).
- iter-0 val (100 eps/cond, seeds 50000–50099): nominal 58/100, real_perturb 45/100
  (results/exp_push_stack_val.json, method `dagger_iter0:stack_a`).
- 16:11 `diag.py` on iter-0, real_perturb, seeds 50000–50049, 2 workers -> diag/stack_a_iter0_real.json:
  25/50 success; failures: never_grasped 12 (jaw resting on the cube, expert phase "backoff", student frozen),
  red_on_table 7 (red put down next to green, then the student hovers), still_holding_red 4, on_green_offset 2
  (final xy offset 1.52 / 1.53 cm, just above the 1.5 cm threshold). Contact sheets in diag/sheets/.
  Reading: classic covariate-shift failures (student stuck in states the demos never visit) -> DAgger target.
- 16:12 iter-1 collection (200 rollouts, beta 0.5, seeds 42000–42199): 200/200 success, 15888 frames, 116 MB.
- 16:12 GPU full (66 MB free) -> learn.dagger's iter-1 training started on CPU fp32 at ~0.35 s/step (machine load ~58).
  Killed it and switched run A to my driver `push_dagger.py` (same recipe/seeds/data layout, resumes from iter 1;
  waits up to 120 s for a GPU with >= 1.75 GB free, otherwise trains on CPU with bf16 autocast).
  CPU micro-benchmark (default model, 2 views, batch 64, 8 threads, while the machine was loaded):
  fp32 0.141 s/step, bf16 autocast 0.082 s/step; fp32 at 120x160: 0.262 s/step.
  Command: `run_stack_a2.sh --dagger.start-iter 1` (log logs/stack_a2.log).
- 16:12 a CPU BC A/B (aux weight 1.0) was started and killed after 200 steps (0.36–0.41 s/step on 4 threads = ~1 h):
  no result, not used.
- 16:15 `eval_ab.sh` (learn.evaluate wrapper, 2 workers): iter-0 checkpoint with `--n-exec 1`: nominal 39/100,
  real_perturb 44/100 (vs n_exec=2: 58/100, 45/100) -> FINDINGS S0b.
- 16:17 added GPU race to push_dagger (if a training started on CPU and a GPU gets >= 1.75 GB free within
  `--gpu-race-s`, the training is restarted on the GPU). Restarted run A from iter 1:
  `run_stack_a2.sh --dagger.start-iter 1 --gpu-wait-s 20 --gpu-race-s 1200` (log logs/stack_a3.log).
  (Killed process tree of the previous attempt, incl. an orphaned CPU training subprocess.)
- 16:18–16:22 iter-1 training on cuda:0 (3239 MB free at start), 5544 steps (8 epochs over 44.4k frames), ~4 min.
- iter-1 val: nominal 69/100 (avg 102.4 steps), real_perturb 58/100 (avg 102.5).
- 16:20 BC A/B "aux weight 1.0" on iter-0 data (train_race.py = learn.train + GPU wait/race + bf16 on CPU):
  `train_race.py --train.data-dirs exp/exp_push/stack_a/data/iter0 --train.out-dir exp/exp_push/bcab/stack_aux1
   --train.epochs 20 --train.aux-weight 1.0 --train.device auto --train.num-threads 6 --gpu-wait-s 600 --gpu-race-s 1800 --bf16-cpu`
  (log logs/bcab_stack_aux1.log). Trained on GPU.
- 16:23 diag iter-1 (real_perturb, 50000–50049): 30/50; never_grasped 10 (hovering near the cube; expert phase
  "approach"/"backoff"), red_on_table 6, still_holding_red 3, green_knocked 1. Every failure is a 400-step timeout
  (student stuck). Red-cube yaw does not explain the stuck cases (mean |yaw mod 90| 25.9° never_grasped vs 21.8° success).
- 16:24 iter-2 collection (beta 0.25, seeds 43000–43199): 200/200 success, mean 84 steps. Observation: with the expert
  acting on 25 % of the steps the mixture never gets stuck, so beta>0 rollouts hardly visit the student's own failure
  states (student alone: 69 %/58 %). Hypothesis: beta = 0 (pure student) rollouts are needed to label them.
- 16:25 iter-2 training started on CPU (my BC A/B held the GPU). Restarted run A at iter 2 with a live schedule override
  `stack_a/schedule_override.json = {"betas": [0.5, 0.25, 0, 0, 0, 0]}` (iterations 3–6 pure student rollouts):
  `run_stack_a2.sh --dagger.start-iter 2 --gpu-wait-s 20 --gpu-race-s 1500` (log logs/stack_a4.log).
  Run A is from here on "default recipe + beta->0 from iter 3 + 200 rollouts/iter + 6000-step cap + more iterations".
- 16:29 BC A/B "aux 1.0" evaluated (eval_ab.sh, 2 workers, val 50000–50099): nominal 75/100 (89.9), real_perturb
  68/100 (93.7) vs default aux 0.1: 58/100, 45/100 -> FINDINGS S1. Trained on cuda:0 fp32, same data/steps as S0.
- 16:29 BC A/B "phase oversampling" started: `train_race.py --train.data-dirs exp/exp_push/stack_a/data/iter0
  --train.out-dir exp/exp_push/bcab/stack_os10x3 --train.epochs 20 --train.max-steps 9040 --oversample-window 10
  --oversample-factor 3 ...` (frames within 10 steps before / 3 after each gripper-label switch x3; 8065/28977 frames).
- 16:32 stack run B started (`run_stack_b.sh --dagger.start-iter 1 --dagger.num-workers 2 --dagger.train.num-threads 4`,
  log logs/stack_b.log): identical to run A (betas 0.5, 0.25, 0, 0, 0, 0; 200 rollouts; 6000-step cap) except
  aux weight 1.0; iter 0 = the S1 checkpoint (copied), demos = run A's iter-0 data (symlink);
  rollout seeds 41500+1000*i+[0,200) (disjoint from run A's 41000+1000*i+[0,200)).
- 16:35 BC A/B "phase oversampling" (bcab/stack_os10x3) val: nominal 72/100 (93.1), real_perturb 57/100 (106.7) -> FINDINGS S2.
- 16:35–16:41 run A iter-3: 200 pure-student rollouts (beta 0, seeds 44000–44199): 160/200 success, 32.8k frames;
  training on cuda:0 (6000 steps). Val: nominal 95/100 (76.9), real_perturb 92/100 (81.9) -> FINDINGS S4.
- 16:39 n_exec=1 on run A iter-2 (2 workers): nominal 87/100, real_perturb 67/100 (vs n_exec=2: 90/77) -> FINDINGS S3b.
- 16:39 BC A/B aux 1.0 + oversampling (bcab/stack_aux1_os10x3) launched (train_race, waits for GPU; fell back to CPU bf16).
- 16:43 published BEST_stack.json = run A iter 3 (main exp_stack had no val numbers yet; its iter-0 BC was still
  training on CPU).
- 16:43 killed the aux+oversampling BC A/B (was on CPU, slowing run B; to be re-run when the GPU is less contended).
- 16:44 run A iter-4 collection (beta 0, seeds 45000–45199): 192/200 success, mean 95 steps, 19.0k frames.
  Restarted run A at iter 4 with `--dagger.train.num-threads 4` so that runs A and B together stay within 8 torch threads
  when both train on CPU (log logs/stack_a5.log). Run B uses 4 threads.
- 16:44 diag of run A iter-3 on 100 val episodes per condition started (2 workers; log logs/diag_stack_a_iter3.log).
- 16:45 diag run A iter-3 real_perturb (100 eps): 92/100; never_grasped 6, still_holding_red 2. Stuck-episode probe
  (single env, seeds 50091/50066, student vs expert actions printed every 10 steps): student wrist-roll delta ~0 while
  the expert commands -0.07..-0.1 rad/step wrist roll (phase "approach") -> FINDINGS "Remaining stack failure mode".
- 16:46 run A schedule override: rollouts 400 for iterations 5 and 6 (more pure-student failure states per iteration).
- 16:47 push_dagger: device is now chosen in the training subprocess BEFORE data loading (a GPU found free during the
  race was lost while the dataset loaded) and up to 4 GPU-race restarts are allowed. (Takes effect on the next restart.)
- 16:50 run A iter-4 val: nominal 97/100 (77.1), real_perturb 90/100 (79.7) -> FINDINGS S5.
- 16:51 lift run started (`run_lift_b.sh --dagger.num-workers 2`, log logs/lift_b.log, out lift_b/): default lift recipe
  + aux 1.0 + betas 0.5, 0, 0 (3 iterations x 150 rollouts) + <= 4000 steps/iteration; demos 48000–48299, iteration i
  rollouts 48150+150*i+[0,150); training waits up to 3600 s for a free GPU (then CPU bf16, 4 threads).
  Main exp_lift at that time: iter-0 BC val 96/100, 90/100.
- 16:53–17:02 run A iter-5 (400 rollouts, seeds 46000–46399: 386/400 success) and iter-6 (400, seeds 47000–47399:
  379/400), both trained on cuda:0. Val: iter5 nominal 100/100 (77.8), real_perturb 93/100 (80.7);
  iter6 99/100 (76.4), 93/100 (79.5). Run A finished (data 190k frames, 1.6 GB).
- 17:00 run B iter-1 val (aux 1.0, trained on CPU bf16): nominal 82/100 (93.1), real_perturb 72/100 (92.3)
  vs run A iter-1 (aux 0.1) 69/100, 58/100.
- 17:03 restarted run B at iter 2 with 4 env workers (run A's workers are free now; log logs/stack_b2.log).
- 17:04 lift: iter-0 BC (aux 1.0) val 97/100 (46.9), 88/100 (55.4); iter-1 (beta 0.5) val 99/100, 97/100.
- 17:04 polish P2 (stack): from scratch on run A's full aggregate (iter0–6, 190k frames), aux 1.0, 24000 steps, GPU only:
  `train_race.py --train.data-dirs exp/exp_push/stack_a/data/iter{0..6} --train.out-dir exp/exp_push/stack_p2
   --train.epochs 100 --train.max-steps 24000 --train.aux-weight 1.0 --train.device auto --train.num-threads 4
   --gpu-wait-s 5400 --gpu-only` (log logs/stack_p2.log). First attempt crashed (CUDA OOM while reserving memory:
  three of my trainings picked the GPU at the same moment). Fixed push_dagger/train_race: device picks are serialized
  with a lock file, reservation OOM -> child exits (code 3) and is retried; relaunched 17:05.
- 17:08 second half of val (50100–50199, 4 workers) for run A iter5/iter6: iter5 nominal 99/100 (76.9), real 95/100 (79.7);
  iter6 100/100 (75.7), 96/100 (79.1). Totals over 200 eps/cond: iter5 199/200 + 188/200; iter6 199/200 + 189/200.
  BEST_stack.json updated -> run A iter 6.
- 17:09 P2 training started on cuda:0 (24000 steps).
- 17:10 sort run started (`run_sort_b.sh --dagger.num-workers 2`, log logs/sort_b.log, out sort_b/): README lighter sort
  recipe (200 DART demos, 12 BC epochs, 100 rollouts/iter, <= 4000 steps/iter) + aux 1.0 + betas 0.5, 0, 0; GPU-only
  training; demos 49000–49199, iteration i rollouts 49100+100*i+[0,100).
- 17:12 lift second val half (50100–50199): iter2 100/100 (43.0), 98/100 (44.4); iter1 100/100, 94/100.
  -> lift_b iter 2 = 200/200 + 194/200 on 200 val eps/cond (exp_lift main iter2: 200/200 + 192/200). BEST_lift.json published.
- 17:12 diag run A iter6, real_perturb, 200 val eps: 189/200; never_grasped 7, still_holding_red 4 (all stuck timeouts).
- 17:13 lift frozen at iter 2 (stopped the lift run while its iter-3 training was waiting for the GPU; iter-3 rollouts were
  150/150 successes, i.e. no new failure states). FINAL lift TEST started: `test_final.sh lift_b/ckpt/iter2/ckpt_last.pt lift 2`
  -> results/exp_push_test.json, method bc_dagger_explore, seeds 100000–100099, nominal + real_perturb + hard_perturb.
- 17:07–17:13 run B iter-2 training: two GPU-race restarts were lost (free memory 2045/2366 MB at the check, 1544/1139 MB a
  few seconds later in the child -> CPU again, progress discarded). Race threshold raised to 2600 MB free. Restarted run B
  at iter 2 with `--dagger.train.num-threads 8` (no other CPU training of mine is running: P2 on GPU, sort GPU-only)
  (log logs/stack_b4.log).
- 17:14 FINAL lift TEST (lift_b iter 2, once): nominal 100/100 (43.3 steps), real_perturb 97/100 (45.2),
  hard_perturb 91/100 (80.1) -> results/exp_push_test.json (method bc_dagger_explore).
- 17:16 deleted lift_b/data (lift frozen and tested; checkpoints kept) to stay under the 4 GB budget.
- 17:20 P2 trained (cuda:0, 11.4 min). Val 50000–50199: nominal 195/200 (87.4), real_perturb 186/200 (90.5) -> FINDINGS S9
  (worse than run A iter 6: 199/200, 189/200).
- 17:22 deleted stack_a/data/iter1..iter6 (1.3 GB; run A finished and P2 trained; iter0 kept because run B uses it).
- 17:24 run B iter-2 (trained on cuda:0 after a successful race): val nominal 93/100 (94.5), real_perturb 84/100 (86.9).
- 17:28 sort iter-0 BC (aux 1.0; 200 DART demos, 178 kept, 89 % DART success; trained on cuda:0): val nominal 77/100 (187.5),
  real_perturb 54/100 (219.9). Main exp_sort iter-0 (aux 0.1): 76/100, 69/100.
- 17:28 GPU 0 suddenly had ~24 GB free (another user's 18 GB job ended). Set run B rollouts to 200,200,200,200,400,400
  (same as run A; iter5/6 seeds 46500–46899 / 47500–47899).
- 17:29 BC seed replicates of the aux comparison (training seed 1, same 300 demos, 9000 steps, GPU):
  bcab/stack_aux01_seed1 (aux 0.1) and bcab/stack_aux1_seed1 (aux 1.0) (logs logs/bcab_stack_aux*_seed1.log).
- 17:30 run B iter-3 (beta 0; 172/200 rollouts succeeded): val nominal 97/100 (90.4), real_perturb 90/100 (90.5)
  (run A iter-3: 95/100 (76.9), 92/100 (81.9)).
- gated_eval.sh: runs val jobs with 4 workers only while run B is training with >= 120 s left (keeps me <= 6 workers).
- 17:40–17:49 BC seed-1 replicates evaluated (gated, 4 workers): aux 0.1 72/100, 61/100; aux 1.0 71/100, 62/100.
  -> The seed-0 aux effect (S1 vs S0) did not replicate; FINDINGS corrected (aux effect not established).
- 17:37 run B iter-4 val 95/100 (79.1), 92/100 (82.2); 17:49 run B iter-5 val 95/100 (80.8), 91/100 (83.1).
- 17:43 sort iter-1 (beta 0.5, 100 rollouts 99 % success): val nominal 83/100 (178.2), real_perturb 75/100 (193.5)
  (main exp_sort iter-1: 88/100, 85/100).
- 17:54 run B iter-6 val (first half): 97/100 (79.5), 92/100 (83.5) -> run B (aux 1.0) never exceeded run A.
- 17:54 stack frozen: final = run A iter 6 (pre-declared rule: most val successes nominal+real on 50000–50199;
  iter6 388/400 > iter5 387/400 > P2 381/400; run B iterations were behind on the first half: best 189/200 vs 192/193).
  FINAL stack TEST started: `test_final.sh stack_a/ckpt/iter6/ckpt_last.pt stack 4` (nominal, real_perturb, hard_perturb).
- 17:57 FINAL stack TEST (run A iter 6, once): nominal 98/100 (80.5 steps), real_perturb 95/100 (81.9),
  hard_perturb 81/100 (142.4) -> results/exp_push_test.json (method bc_dagger_explore).
- 18:00 sort iter-2 (beta 0; 74/100 student rollouts succeeded): val nominal 92/100 (181.7), real_perturb 76/100 (189.8)
  (main exp_sort iter-2: 91/100, 86/100). Restarted the sort run at iter 3 with 6 env workers (run B and the tests are done).
- 18:01 training-seed check of the last DAgger step: retrain run B's iteration 6 (warm start from run B iter 5, same data
  iter0–6, same 6000 steps, aux 1.0) with `--train.seed 1` -> exp/exp_push/stack_b6_seed1 (log logs/stack_b6_seed1.log).
- 18:07 sort iter-3 (beta 0, 90/100 rollouts succeeded): val nominal 96/100 (192.3), real_perturb 87/100 (202.6).
  Continued the sort run with 2 more beta-0 iterations (`run_sort_b.sh --dagger.start-iter 4 --dagger.iterations 5
  --dagger.num-workers 6`, seeds 49500–49599 / 49600–49699, log logs/sort_b3.log).
- 18:07 deleted stack_b/data/iter1..6 (0.95 GB; B6 seed-1 retrain finished, stack frozen). exp_push = 2.1 GB.
- 18:05 B6 seed-1 retrain done (cuda:0, 4.0 min). Its val + B6 second half queued via gated_eval (gate = sort training).
- 18:12 sort iter-4 val 92/100 (187.7), 89/100 (206.9); 18:18 sort iter-5 val 92/100 (188.8), 90/100 (192.9).
- 18:08–18:15 B6 seed-1 retrain, first val half: 96/100 (78.5), 93/100 (87.0) (B6 seed 0: 97/100, 92/100).
- 18:18 second val half (50100–50199) for sort iter 3/5/4 (6 workers, log logs/val2_sort.log).
- 18:23 sort second val half: iter3 91/100 (184.5), 82/100 (208.0); iter5 90/100 (186.0), 92/100 (191.6);
  iter4 88/100 (194.9), 79/100 (203.3). 400-episode totals: iter5 364 (182+182), iter3 356 (187+169), iter4 348.
  -> sort frozen at iter 5 (pre-declared rule: most val successes nominal+real over 50000–50199).
  Main exp_sort best on the same 400 val episodes: dagger_iter7:cont 355/400 (91+87, 92+85).
- 18:24 FINAL sort TEST started: `test_final.sh sort_b/ckpt/iter5/ckpt_last.pt sort 6`.
- 18:27 FINAL sort TEST (sort_b iter 5, once): nominal 91/100 (188.5 steps), real_perturb 88/100 (186.9),
  hard_perturb 49/100 (361.1) -> results/exp_push_test.json (method bc_dagger_explore).
- 18:27 optional extras (val only): B6 / B6-seed-1 second val half (training-seed variance of the last DAgger step),
  sort failure diagnosis on val.
- 18:29 deleted all remaining training data (sort_b/data 2.0 GB, stack_a/data/iter0 0.3 GB) after all three tasks were frozen and tested; kept checkpoints, logs, configs and the collect summaries (data_summaries/).
- 18:29 B6 second val half: 100/100 (78.0), 97/100 (82.1) -> run B iter 6 = 386/400; B6 seed-1 second half 100/100 (77.6),
  97/100 (82.5) -> 386/400. (run A iter 6: 388/400.) -> FINDINGS "Run-to-run / seed variance".
- 18:29 diag sort_b iter 5, real_perturb, val 50000–50099 (3 workers): 90/100; 8 never-grasped-red (right arm hovering,
  phase "approach"), 1 green not grasped, 1 red not placed (all timeouts) -> FINDINGS Sort section.
- 18:31 removed lift_b/ckpt/iter3 (partial training, killed at 17:13, never evaluated). All final-chain checkpoints (stack_a iter0-6, lift_b iter0-2, sort_b iter0-5) were trained on cuda:0 in fp32 (config.json meta.device); bf16-on-CPU was used for exactly one evaluated model: run B iter 1 (stack_b/ckpt/iter1, CPU bf16); every other evaluated checkpoint (incl. P2, B6 seed 1, all BC A/Bs) was trained on cuda:0 fp32. bcab/stack_aux1_os10x3 was killed (partial, never evaluated).
