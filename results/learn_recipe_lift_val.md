# learn_recipe_lift_val / learn_recipe_lift_val100 (learning agent, 2026-12-01)

What: validation of the recommended `learn/` recipe on lift (READY sim), VALIDATION seeds only (50000-50099):
`python -m learn.dagger --task lift --out-dir exp/learn_smoke/lift_recipe --n-demos 300 --iterations 4 --rollouts-per-iter 150
 --train.epochs 20 --epochs-per-iter 8 --val-episodes 50` (DART σ=0.02 white noise, perturb mix, default model 0.99M params,
 2 cameras front+right_wrist at 96x128, chunk 10, n_exec 2; all trainings on GPU, ≈10 min wall in total).
- `learn_recipe_lift_val.json` (50 val seeds per condition per iteration): iter 0 (BC) 48/50 nominal, 48/50 real_perturb;
  iterations 1-4: 50/50 and 50/50 each.
- `learn_recipe_lift_val100.json` (all 100 val seeds): iter 1: 100/100 nominal, 99/100 real_perturb; iter 4: 100/100, 100/100.
Caveats: not evaluated on the test seeds (that is for the experiment agents after checkpoint selection); lift saturates, so
these numbers do not discriminate between DAgger iterations; stack/sort not run by the learning agent.
