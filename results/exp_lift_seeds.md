# exp_lift_seeds — training-seed replicates of the final lift bc_dagger recipe (test seeds 100000-100099)

Agent exp_lift, 2026-12-01. Log: `exp/exp_lift/NOTES.md`; launcher `exp/exp_lift/scripts/run_rep.sh REP 6`.
Each replicate retrains the final recipe of `exp_lift_test` bc_dagger (300 DART demos, perturb mix, 20 BC epochs; DAgger
iterations 1-4: 150 rollouts with beta 0.5/0.25/0.125/0.0625; iterations 5-6: 300 pure-student rollouts; 2500 warm-start
steps per iteration) with a different model init / batch order (`--train.seed`) AND disjoint data seeds; the final model
is its iteration 6 evaluated with n_exec 1 (the frozen recipe, no re-selection). Each cell evaluated once.

| method | training seed / data seeds | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc_dagger (main, results/exp_lift_test.json) | seed 0; demos 0-299, DAgger base 1000 | 100/100 (42.4) | 100/100 (44.6) | 75/100 (84.3) |
| bc_dagger_seed1 | seed 1; demos 300-599, DAgger base 1300 | 100/100 (42.8) | 99/100 (43.1) | 75/100 (81.4) |
| bc_dagger_seed2 | seed 2; demos 600-899, DAgger base 1600 | 100/100 (42.9) | 99/100 (43.6) | 89/100 (82.0) |

(avg steps over successful episodes in brackets.) Across the 3 training seeds: nominal 300/300, real_perturb 298/300,
hard_perturb 239/300 (75, 75, 89 -> the stress-test result varies by +-7 points between seeds).
Replicate differences vs the main run (infrastructure, not recipe): all replicate trainings ran on GPU, the main run's
iterations 0-4 on CPU; the replicates had all 300 demo seeds (the main run lost 10 to EGL errors).
Checkpoints: `exp/exp_lift/rep{1,2}/ckpt/iter6/ckpt_last.pt`; in-loop val (n_exec 2, 100 eps/condition) in
`results/exp_lift_rep{1,2}_val.json`. Replicate training data were deleted after testing (disk).
