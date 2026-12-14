| task | condition | student | vs | success | student k/100 | baseline k/100 | student-only / baseline-only | exact McNemar p | verdict |
|---|---|---|---|---|---|---|---|---|---|
| lift | nominal | bc_dagger_v2 | rule_based | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | nominal | bc_dagger_v2 | rule_based_front | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | nominal | bc_dagger_v2_seed1 | rule_based | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | nominal | bc_dagger_v2_seed1 | rule_based_front | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | nominal | bc_v2 | rule_based | raw | 98 | 100 | 0 / 2 | 0.5 | n.s. |
| lift | nominal | bc_v2 | rule_based_front | raw | 98 | 100 | 0 / 2 | 0.5 | n.s. |
| lift | real_perturb | bc_dagger_v2 | rule_based | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | real_perturb | bc_dagger_v2 | rule_based_front | raw | 100 | 87 | 13 / 0 | 0.00024 | student better |
| lift | real_perturb | bc_dagger_v2_seed1 | rule_based | raw | 100 | 100 | 0 / 0 | 1 | tie |
| lift | real_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 100 | 87 | 13 / 0 | 0.00024 | student better |
| lift | real_perturb | bc_v2 | rule_based | raw | 94 | 100 | 0 / 6 | 0.031 | student worse |
| lift | real_perturb | bc_v2 | rule_based_front | raw | 94 | 87 | 13 / 6 | 0.17 | n.s. |
| lift | hard_perturb | bc_dagger_v2 | rule_based | raw | 92 | 99 | 1 / 8 | 0.039 | student worse |
| lift | hard_perturb | bc_dagger_v2 | rule_based_front | raw | 92 | 41 | 52 / 1 | 1.2e-14 | student better |
| lift | hard_perturb | bc_dagger_v2_seed1 | rule_based | raw | 96 | 99 | 1 / 4 | 0.38 | n.s. |
| lift | hard_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 96 | 41 | 58 / 3 | 3.3e-14 | student better |
| lift | hard_perturb | bc_v2 | rule_based | raw | 82 | 99 | 1 / 18 | 7.6e-05 | student worse |
| lift | hard_perturb | bc_v2 | rule_based_front | raw | 82 | 41 | 46 / 5 | 2.3e-09 | student better |
| stack | nominal | bc_dagger_v2 | rule_based | raw | 99 | 100 | 0 / 1 | 1 | n.s. |
| stack | nominal | bc_dagger_v2 | rule_based_front | raw | 99 | 100 | 0 / 1 | 1 | n.s. |
| stack | nominal | bc_dagger_v2_seed1 | rule_based | raw | 100 | 100 | 0 / 0 | 1 | tie |
| stack | nominal | bc_dagger_v2_seed1 | rule_based_front | raw | 100 | 100 | 0 / 0 | 1 | tie |
| stack | nominal | bc_v2 | rule_based | raw | 56 | 100 | 0 / 44 | 1.1e-13 | student worse |
| stack | nominal | bc_v2 | rule_based_front | raw | 56 | 100 | 0 / 44 | 1.1e-13 | student worse |
| stack | real_perturb | bc_dagger_v2 | rule_based | raw | 92 | 99 | 1 / 8 | 0.039 | student worse |
| stack | real_perturb | bc_dagger_v2 | rule_based_front | raw | 92 | 66 | 30 / 4 | 6.2e-06 | student better |
| stack | real_perturb | bc_dagger_v2_seed1 | rule_based | raw | 93 | 99 | 0 / 6 | 0.031 | student worse |
| stack | real_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 93 | 66 | 29 / 2 | 4.6e-07 | student better |
| stack | real_perturb | bc_v2 | rule_based | raw | 51 | 99 | 1 / 49 | 9.1e-14 | student worse |
| stack | real_perturb | bc_v2 | rule_based_front | raw | 51 | 66 | 14 / 29 | 0.032 | student worse |
| stack | hard_perturb | bc_dagger_v2 | rule_based | raw | 80 | 91 | 6 / 17 | 0.035 | student worse |
| stack | hard_perturb | bc_dagger_v2 | rule_based_front | raw | 80 | 17 | 66 / 3 | 1.9e-16 | student better |
| stack | hard_perturb | bc_dagger_v2_seed1 | rule_based | raw | 73 | 91 | 7 / 25 | 0.0021 | student worse |
| stack | hard_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 73 | 17 | 60 / 4 | 7.4e-14 | student better |
| stack | hard_perturb | bc_v2 | rule_based | raw | 29 | 91 | 0 / 62 | 4.3e-19 | student worse |
| stack | hard_perturb | bc_v2 | rule_based_front | raw | 29 | 17 | 25 / 13 | 0.073 | n.s. |
| sort | nominal | bc_dagger_v2 | rule_based | raw | 90 | 100 | 0 / 10 | 0.002 | student worse |
| sort | nominal | bc_dagger_v2 | rule_based | adj<1cm | 90 | 91 | 8 / 9 | 1 | n.s. |
| sort | nominal | bc_dagger_v2 | rule_based_front | raw | 90 | 100 | 0 / 10 | 0.002 | student worse |
| sort | nominal | bc_dagger_v2 | rule_based_front | adj<1cm | 90 | 89 | 9 / 8 | 1 | n.s. |
| sort | nominal | bc_dagger_v2_seed1 | rule_based | raw | 90 | 100 | 0 / 10 | 0.002 | student worse |
| sort | nominal | bc_dagger_v2_seed1 | rule_based | adj<1cm | 87 | 91 | 8 / 12 | 0.5 | n.s. |
| sort | nominal | bc_dagger_v2_seed1 | rule_based_front | raw | 90 | 100 | 0 / 10 | 0.002 | student worse |
| sort | nominal | bc_dagger_v2_seed1 | rule_based_front | adj<1cm | 87 | 89 | 8 / 10 | 0.81 | n.s. |
| sort | nominal | bc_v2 | rule_based | raw | 81 | 100 | 0 / 19 | 3.8e-06 | student worse |
| sort | nominal | bc_v2 | rule_based | adj<1cm | 81 | 91 | 7 / 17 | 0.064 | n.s. |
| sort | nominal | bc_v2 | rule_based_front | raw | 81 | 100 | 0 / 19 | 3.8e-06 | student worse |
| sort | nominal | bc_v2 | rule_based_front | adj<1cm | 81 | 89 | 9 / 17 | 0.17 | n.s. |
| sort | real_perturb | bc_dagger_v2 | rule_based | raw | 85 | 96 | 3 / 14 | 0.013 | student worse |
| sort | real_perturb | bc_dagger_v2 | rule_based | adj<1cm | 84 | 88 | 7 / 11 | 0.48 | n.s. |
| sort | real_perturb | bc_dagger_v2 | rule_based_front | raw | 85 | 80 | 17 / 12 | 0.46 | n.s. |
| sort | real_perturb | bc_dagger_v2 | rule_based_front | adj<1cm | 84 | 73 | 21 / 10 | 0.071 | n.s. |
| sort | real_perturb | bc_dagger_v2_seed1 | rule_based | raw | 93 | 96 | 3 / 6 | 0.51 | n.s. |
| sort | real_perturb | bc_dagger_v2_seed1 | rule_based | adj<1cm | 91 | 88 | 10 / 7 | 0.63 | n.s. |
| sort | real_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 93 | 80 | 18 / 5 | 0.011 | student better |
| sort | real_perturb | bc_dagger_v2_seed1 | rule_based_front | adj<1cm | 91 | 73 | 23 / 5 | 0.00091 | student better |
| sort | real_perturb | bc_v2 | rule_based | raw | 81 | 96 | 3 / 18 | 0.0015 | student worse |
| sort | real_perturb | bc_v2 | rule_based | adj<1cm | 81 | 88 | 8 / 15 | 0.21 | n.s. |
| sort | real_perturb | bc_v2 | rule_based_front | raw | 81 | 80 | 15 / 14 | 1 | n.s. |
| sort | real_perturb | bc_v2 | rule_based_front | adj<1cm | 81 | 73 | 20 / 12 | 0.22 | n.s. |
| sort | hard_perturb | bc_dagger_v2 | rule_based | raw | 45 | 77 | 10 / 42 | 9.1e-06 | student worse |
| sort | hard_perturb | bc_dagger_v2 | rule_based | adj<1cm | 44 | 70 | 10 / 36 | 0.00016 | student worse |
| sort | hard_perturb | bc_dagger_v2 | rule_based_front | raw | 45 | 21 | 36 / 12 | 0.00072 | student better |
| sort | hard_perturb | bc_dagger_v2 | rule_based_front | adj<1cm | 44 | 20 | 36 / 12 | 0.00072 | student better |
| sort | hard_perturb | bc_dagger_v2_seed1 | rule_based | raw | 49 | 77 | 6 / 34 | 8.4e-06 | student worse |
| sort | hard_perturb | bc_dagger_v2_seed1 | rule_based | adj<1cm | 49 | 70 | 10 / 31 | 0.0015 | student worse |
| sort | hard_perturb | bc_dagger_v2_seed1 | rule_based_front | raw | 49 | 21 | 40 / 12 | 0.00013 | student better |
| sort | hard_perturb | bc_dagger_v2_seed1 | rule_based_front | adj<1cm | 49 | 20 | 41 / 12 | 8.2e-05 | student better |
| sort | hard_perturb | bc_v2 | rule_based | raw | 40 | 77 | 10 / 47 | 7.5e-07 | student worse |
| sort | hard_perturb | bc_v2 | rule_based | adj<1cm | 38 | 70 | 12 / 44 | 2.1e-05 | student worse |
| sort | hard_perturb | bc_v2 | rule_based_front | raw | 40 | 21 | 31 / 12 | 0.0054 | student better |
| sort | hard_perturb | bc_v2 | rule_based_front | adj<1cm | 38 | 20 | 29 / 11 | 0.0064 | student better |

Final round-2 students (bc_dagger_v2, bc_dagger_v2_seed1), p < 0.05 uncorrected:
- vs rule_based (raw): {'student better': 0, 'student worse': 10, 'n.s.': 3, 'tie': 5}
- vs rule_based_front (raw): {'student better': 11, 'student worse': 2, 'n.s.': 2, 'tie': 3}
- vs rule_based (adj<1cm): {'student better': 0, 'student worse': 2, 'n.s.': 4, 'tie': 0}
- vs rule_based_front (adj<1cm): {'student better': 3, 'student worse': 0, 'n.s.': 3, 'tie': 0}
