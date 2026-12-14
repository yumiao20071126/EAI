| student | task | cond | student k | rule_based k (p) | rule_based_front k (p) |
|---|---|---|---|---|---|
| bc_dagger | lift | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger | lift | real_perturb | 100 | 100 (p=1, n.s.) | 90 (p=0.002, student better) |
| bc_dagger | lift | hard_perturb | 75 | 99 (p=8e-07, student worse) | 46 (p=8.2e-05, student better) |
| bc_dagger | stack | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger | stack | real_perturb | 90 | 100 (p=0.002, student worse) | 73 (p=0.0033, student better) |
| bc_dagger | stack | hard_perturb | 74 | 90 (p=0.0025, student worse) | 19 (p=3.3e-14, student better) |
| bc_dagger | sort | nominal | 86 | 100 (p=0.00012, student worse) | 100 (p=0.00012, student worse) |
| bc_dagger | sort | real_perturb | 77 | 98 (p=1.9e-05, student worse) | 79 (p=0.87, n.s.) |
| bc_dagger | sort | hard_perturb | 25 | 75 (p=1e-11, student worse) | 27 (p=0.87, n.s.) |
| bc_dagger_seed1 | lift | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger_seed1 | lift | real_perturb | 99 | 100 (p=1, n.s.) | 90 (p=0.012, student better) |
| bc_dagger_seed1 | lift | hard_perturb | 75 | 99 (p=8e-07, student worse) | 46 (p=8.2e-05, student better) |
| bc_dagger_seed1 | stack | nominal | 99 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger_seed1 | stack | real_perturb | 97 | 100 (p=0.25, n.s.) | 73 (p=8.4e-06, student better) |
| bc_dagger_seed1 | stack | hard_perturb | 67 | 90 (p=1.5e-05, student worse) | 19 (p=3.5e-11, student better) |
| bc_dagger_seed1 | sort | nominal | 92 | 100 (p=0.0078, student worse) | 100 (p=0.0078, student worse) |
| bc_dagger_seed1 | sort | real_perturb | 91 | 98 (p=0.065, n.s.) | 79 (p=0.017, student better) |
| bc_dagger_seed1 | sort | hard_perturb | 40 | 75 (p=6.9e-07, student worse) | 27 (p=0.072, n.s.) |
| bc_dagger_seed2 | lift | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger_seed2 | lift | real_perturb | 99 | 100 (p=1, n.s.) | 90 (p=0.012, student better) |
| bc_dagger_seed2 | lift | hard_perturb | 89 | 99 (p=0.0063, student worse) | 46 (p=7.1e-10, student better) |
| bc_dagger_seed2 | stack | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger_seed2 | stack | real_perturb | 93 | 100 (p=0.016, student worse) | 73 (p=0.00082, student better) |
| bc_dagger_seed2 | stack | hard_perturb | 58 | 90 (p=9.4e-07, student worse) | 19 (p=2.7e-07, student better) |
| bc_dagger_seed2 | sort | nominal | 90 | 100 (p=0.002, student worse) | 100 (p=0.002, student worse) |
| bc_dagger_seed2 | sort | real_perturb | 81 | 98 (p=0.00022, student worse) | 79 (p=0.85, n.s.) |
| bc_dagger_seed2 | sort | hard_perturb | 31 | 75 (p=2.4e-09, student worse) | 27 (p=0.64, n.s.) |
| bc_dagger_explore | lift | nominal | 100 | 100 (p=1, n.s.) | 100 (p=1, n.s.) |
| bc_dagger_explore | lift | real_perturb | 97 | 100 (p=0.25, n.s.) | 90 (p=0.065, n.s.) |
| bc_dagger_explore | lift | hard_perturb | 91 | 99 (p=0.021, student worse) | 46 (p=7.1e-11, student better) |
| bc_dagger_explore | stack | nominal | 98 | 100 (p=0.5, n.s.) | 100 (p=0.5, n.s.) |
| bc_dagger_explore | stack | real_perturb | 95 | 100 (p=0.062, n.s.) | 73 (p=5.9e-05, student better) |
| bc_dagger_explore | stack | hard_perturb | 81 | 90 (p=0.093, n.s.) | 19 (p=6e-17, student better) |
| bc_dagger_explore | sort | nominal | 91 | 100 (p=0.0039, student worse) | 100 (p=0.0039, student worse) |
| bc_dagger_explore | sort | real_perturb | 88 | 98 (p=0.013, student worse) | 79 (p=0.16, n.s.) |
| bc_dagger_explore | sort | hard_perturb | 49 | 75 (p=0.00016, student worse) | 27 (p=0.0021, student better) |

('bc_dagger', 'rule_based') {'n.s.': 3, 'student worse': 6}
('bc_dagger', 'rule_based_front') {'n.s.': 4, 'student better': 4, 'student worse': 1}
('bc_dagger_seed1', 'rule_based') {'n.s.': 5, 'student worse': 4}
('bc_dagger_seed1', 'rule_based_front') {'n.s.': 3, 'student better': 5, 'student worse': 1}
('bc_dagger_seed2', 'rule_based') {'n.s.': 3, 'student worse': 6}
('bc_dagger_seed2', 'rule_based_front') {'n.s.': 4, 'student better': 4, 'student worse': 1}
('bc_dagger_explore', 'rule_based') {'n.s.': 5, 'student worse': 4}
('bc_dagger_explore', 'rule_based_front') {'n.s.': 4, 'student better': 4, 'student worse': 1}
