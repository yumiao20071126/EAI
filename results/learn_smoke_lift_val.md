# learn_smoke_lift_val / learn_smoke_lift_exec_sweep (learning agent, 2026-12-01)

What: end-to-end smoke test of `learn/` on lift with the READY sim. VALIDATION seeds only (50000+), never test seeds.
- `learn_smoke_lift_val.json`: `python -m learn.dagger --task lift --n-demos 100 --iterations 1 --rollouts-per-iter 100
  --beta0 0.5 --val-episodes 20 --train.epochs 15 --epochs-per-iter 6` (DART σ=0.02, perturb mix).
  iter 0 (BC, 100 DART demos): nominal 18/20, real_perturb 11/20. iter 1 (DAgger β=0.5): nominal 19/20, real_perturb 17/20.
- `learn_smoke_lift_exec_sweep.json`: iter-1 checkpoint, 50 val seeds (50000-50049) per condition, execution modes
  n_exec 1/2/4/8 and temporal ensembling. n_exec=2: 45/50 nominal, 40/50 real; n_exec=8 and ACT ensembling clearly worse.
Caveats: 20-episode numbers have ~±10% standard error; small-data model (100 demos) — see learn_recipe_lift_val for the recipe.
