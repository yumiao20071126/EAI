# exp_sort — sort task, RGB student (privileged-teacher distillation), final TEST results

Agent exp_sort, 2026-12-01. Full log of commands/measurements: `proj/exp/exp_sort/NOTES.md`.
Test seeds 100000–100099, 100 episodes per cell, each final model evaluated once per condition; `n_exec=2`.

| method | ckpt | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc | exp/exp_sort/main/ckpt/iter0/ckpt_last.pt | 82/100 (171.1 steps) | 65/100 (173.4) | 31/100 (305.3) |
| bc_dagger | exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt | 86/100 (195.1) | 77/100 (203.0) | 25/100 (348.7) |

(steps = mean episode length of the successful episodes, 20 Hz; the privileged teacher needs ~150.)

* **bc** = learn.dagger iteration 0: BC on 200 DART demos (183 successful kept; σ=0.02 rad × U(0.5,1.5), perturb mix,
  seeds 20000–20199), 12 epochs, conv encoder (1.14 M params), cameras front+left_wrist+right_wrist at 96x128, chunk 10.
* **bc_dagger** = learn/README lighter sort recipe (bc + 3 DAgger iterations × 100 rollouts, β 0.5/0.25/0.125, 4000
  steps each) + 200 extra DART demos + 4 more DAgger iterations (150 rollouts each, β 0.0625…0.008, 4000 steps each,
  `exp/exp_sort/dagger_ext.py`). Selected on val seeds 50000–50199 (pre-registered rule, pooled 183/200 nominal,
  172/200 real_perturb) among 9 candidates; hard_perturb was run only after both models were frozen and their
  nominal/real test evaluations were written.
* Caveats: test success is lower than the val estimate of the selected checkpoint (selection among close candidates +
  seed-set variance); in the analysed VAL episodes (test episodes were not inspected) all failures are 600-step
  time-outs caused by a grasp deadlock (jaws resting on the cube top with a misaligned wrist roll; mostly the left arm
  for bc_dagger); the students are not robust to hard_perturb (DAgger was
  trained on none/real only). On these test seeds the student is ~1.8x faster than the rule-based controllers but less
  reliable than both of them on nominal (see `results/baseline_rule_based*_sort_*.json`).

Training-seed replicates of the bc_dagger recipe (results/exp_sort_seeds.json, results/exp_sort_seeds.md): seed1
92/91/40, seed2 90/81/31 (nominal/real/hard, k/100) vs 86/77/25 for the submitted run -> mean over 3 runs 89.3 / 83.0 /
32.0 %. Treat single-run differences of < ~7 points as within training-run noise.
