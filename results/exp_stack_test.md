# exp_stack — stack, final test (seeds 100000–100099, 100 episodes per cell, each model × condition run once)

| method | checkpoint | nominal | real_perturb | hard_perturb (held out) |
|---|---|---|---|---|
| `bc` | exp/exp_stack/main/ckpt/iter0/ckpt_last.pt | 53/100 (97.7 steps) | 44/100 (108.0) | 21/100 (157.9) |
| `bc_dagger` | exp/exp_stack/main/ckpt/iter6/ckpt_last.pt | 100/100 (80.1) | 90/100 (87.1) | 74/100 (150.5) |

(steps = mean episode length over successful episodes, 20 Hz; no episode errored.)

Recipe (`exp/exp_stack/run_recipe.sh`, full log `exp/exp_stack/NOTES.md`):
300 DART demos (σ = 0.02 rad × U(0.5,1.5), perturb mix, seeds 10000–10299; 265 successful demos used) → BC 20 epochs
(`bc`) → DAgger iterations 1–4 with the learn/README β schedule 0.5/0.25/0.125/0.0625 (150 rollouts each) → iterations 5–6
with β = 0 (200 pure-student rollouts each); every iteration relabels all visited states with the privileged expert,
aggregates, and warm-starts 8 epochs over the aggregate (capped at 8000 optimizer steps). Default model (2 views:
front + right wrist, 96×128), aux weight 0.1, n_exec 2.

Selection (val seeds only, rule pre-registered in NOTES.md): iteration 6 had the most val successes over
50000–50199 (nominal 199/200, real_perturb 189/200; iter5 383/400, iter7 383/400). n_exec = 1 was worse on val
(94/100, 79/100 vs 99/100, 93/100). hard_perturb was evaluated only after freezing.

Caveats: single training run for these two rows (seed replicates: results/exp_stack_seeds.json); iteration-wise training
budgets differed with GPU availability (iter0 on CPU, iter2 CPU fallback; all logged in exp/exp_stack/main/device_log.jsonl);
remaining failures on val are all "stuck" timeouts (hover at pre-grasp without closing, or holding the cube on top of green
without releasing), not placement-precision misses.
