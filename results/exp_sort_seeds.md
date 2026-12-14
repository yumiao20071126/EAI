# exp_sort — training-seed replicates of the final sort recipe (bc_dagger)

Same recipe as `bc_dagger` (results/exp_sort_test.json): 200 DART demos → BC → DAgger iters 1–3 (learn.dagger) → +200
extra DART demos → DAgger iters 4–7 (exp/exp_sort/dagger_ext.py), but with disjoint training seeds and torch seed 1 / 2
(seed layout in proj/exp/exp_sort/NOTES.md §16). No val-based selection: the iteration-7 checkpoint (same index as the
submitted bc_dagger) was evaluated once per condition on the test seeds 100000–100099.

| method | ckpt | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc_dagger (main run, seed 0) | exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt | 86/100 (195.1) | 77/100 (203.0) | 25/100 (348.7) |
| bc_dagger_seed1 | exp/exp_sort/rep1/cont/ckpt/iter7/ckpt_last.pt | 92/100 (181.8) | 91/100 (189.1) | 40/100 (362.65) |
| bc_dagger_seed2 | exp/exp_sort/rep2/cont/ckpt/iter7/ckpt_last.pt | 90/100 (198.5) | 81/100 (207.5) | 31/100 (384.1) |
| mean over 3 runs | | 89.3 % | 83.0 % | 32.0 % |

(avg steps of successful episodes in parentheses.) The run-to-run spread (6 / 14 / 15 points) is large; the submitted
bc_dagger happens to be the weakest of the three runs on the test seeds.
