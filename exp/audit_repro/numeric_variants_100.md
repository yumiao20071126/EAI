| task | condition | recorded CPU-1thread k/100 | re-run CPU-1thread | GPU k/100 (S->F, F->S vs recorded) | CPU-4threads k/100 (S->F, F->S) | seeds whose outcome differs across the 3 numeric configs | min-max |
|---|---|---|---|---|---|---|---|
| lift | nominal | 100 | 100 (0 differ) | 100 (0, 0) | 100 (0, 0) | 0  | 100-100 |
| lift | real_perturb | 100 | 100 (0 differ) | 100 (0, 0) | 100 (0, 0) | 0  | 100-100 |
| stack | nominal | 100 | 100 (0 differ) | 99 (1, 0) | 100 (0, 0) | 1 [100039] | 99-100 |
| stack | real_perturb | 90 | 90 (0 differ) | 91 (2, 3) | 93 (0, 3) | 5 [100001, 100018, 100028, 100087, 100095] | 90-93 |
| sort | nominal | 86 | 86 (0 differ) | 85 (2, 1) | 87 (0, 1) | 3 [100004, 100045, 100084] | 85-87 |
| sort | real_perturb | 77 | 77 (0 differ) | 78 (3, 4) | 79 (2, 4) | 11 [100006, 100029, 100033, 100039, 100040, 100046, 100056, 100057, 100062, 100064, 100078] | 77-79 |
