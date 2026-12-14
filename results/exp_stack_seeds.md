# exp_stack — training-seed replicates of the final stack recipe (test seeds 100000–100099, each cell run once)

| method | checkpoint | nominal | real_perturb | hard_perturb (held out) |
|---|---|---|---|---|
| `bc_dagger_seed1` | exp/exp_stack/seed1/ckpt/iter6/ckpt_last.pt | 99/100 (79.2 steps) | 97/100 (91.7) | 67/100 (160.8) |
| `bc_dagger_seed2` | exp/exp_stack/seed2/ckpt/iter6/ckpt_last.pt | 100/100 (80.2) | 93/100 (86.0) | 58/100 (147.7) |

Same pipeline as `bc_dagger` in results/exp_stack_test.json (main, train seed 0: 100/100, 90/100, 74/100), with train seed
1 / 2 and their own demo / rollout seeds (10300–10599 + 10300+1000·i+[0,n); 10600–10899 + 10600+1000·i+[0,n)).
The tested checkpoint is iteration 6 because that index was selected for the main run on val; it was not re-selected
per replicate. All replicate trainings ran on GPU (main iteration 0 and 2 ran on CPU). Details: exp/exp_stack/NOTES.md.
