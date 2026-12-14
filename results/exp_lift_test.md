# exp_lift_test — lift, RGB student (privileged-teacher distillation), test seeds 100000-100099

Agent exp_lift, 2026-12-01. Full log: `exp/exp_lift/NOTES.md`. Every number below was measured with `learn.evaluate`
(100 test episodes per cell, each checkpoint/condition evaluated once).

| method | checkpoint (exp/exp_lift/main/ckpt/...) | n_exec | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|---|
| bc | iter0/ckpt_last.pt | 2 | 95/100 (46.1 steps) | 89/100 (51.7) | 64/100 (80.4) |
| bc_dagger | iter6/ckpt_last.pt | 1 | 100/100 (42.4) | 100/100 (44.6) | 75/100 (84.3) |

(avg steps over successful episodes; 20 Hz.)

Recipe (`learn.dagger`, task lift, cameras front + right_wrist at 96x128, default 0.99M-param model, 10-step chunks,
aux privileged-state loss 0.1, EMA weights, `--perturb mix` = odd seeds `real()`, even seeds nominal, for all data):
- iteration 0 (= bc): 300 DART demos (seeds 0-299, sigma 0.02 rad x U(0.5,1.5) white noise on executed arm targets,
  labels = clean expert actions); 10 seeds lost to EGL renderer errors (infrastructure), 3 failed demos dropped
  -> 287 episodes / 20.1k frames; 20 epochs (6000 steps, batch 64, CPU).
- DAgger iterations 1-4: 150 rollouts each, beta 0.5 / 0.25 / 0.125 / 0.0625 (seeds 2000.., 3000.., 4000.., 5000.. +150);
  iterations 5-6: 300 pure-student rollouts each (beta 0; seeds 6000-6299, 7000-7299). Every visited state labelled by
  the privileged expert, data aggregated (final 73.5k frames, 1487 episodes), warm-start retraining capped at 2500
  optimizer steps per iteration (deviation from the README's 8 epochs/iteration because of CPU contention, load avg up
  to 170; iterations 5-6 trained on GPU).
- Selection on validation seeds 50000-50199 only (200 episodes/condition), pre-registered rule: most total successes,
  ties -> fewer avg steps. Iterations 4/5/6 tied at 399/400 (only failure seed 50067, real_perturb) -> iteration 6 by
  avg steps; n_exec 1 gave 400/400 vs 399/400 for n_exec 2 on the same val episodes -> n_exec 1 (one-episode margin).
- Val trajectory (200 val eps/condition, nominal + real_perturb): iter1 199+189, iter2 200+192, iter3 199+198,
  iter4 200+199, iter5 200+199, iter6 200+199; iter0 (bc, 100 val eps) 96+90.

hard_perturb (held out; evaluated once after freezing at 17:31 UTC). Post-hoc diagnosis on val seeds (not used for any
selection, numbers in `exp/exp_lift/diag/`): most student failures under hard are a deadlock caused by the 0.5 deg servo
deadband — near the cube the student's one-step joint deltas fall below 0.5 deg, the servo does not move, the
observation repeats and so does the command; the rest are "jaw resting on the cube" without backing off. With n_exec 2
the same frozen checkpoint got 44/50 on hard val seeds 50000-50049 vs 36/50 with n_exec 1, i.e. the val-selected
n_exec 1 is the worse choice under the stress test. The test numbers above were not changed.
Factor ablation of hard() on the same 50 val seeds (frozen iter 6, n_exec 1 unless noted; `exp/exp_lift/diag/
hard_factors_iter6.json`): hard 36/50 (92 steps) | without deadband 45/50 (80) | without latency 37/50 (49), with n_exec 2
46/50 | without deadband and latency 46/50 (47) | real()+deadband 43/50, with n_exec 2 50/50 | real()+1-step latency
50/50 but 75 steps | real()+wrist-camera mount error 49/50. => deadband causes most failures, latency mostly slows down.

Training-seed replicates of this recipe: `results/exp_lift_seeds.md` (3 seeds: nominal 300/300, real_perturb 298/300,
hard_perturb 75/75/89).

Context (other agents' files, same test seeds): rule_based 100/100, 100/100, 99/100 (109.9 / 112.7 / 119.4 steps);
rule_based_front 100/100, 90/100, 46/100; privileged teacher 100/100, 100/100, 100/100 (~43-44 steps).
