# r2_stack_confirm — round-2 stack students on the confirmatory seeds 100100–100199

Agent r2_stack, 2026-12-01. Full log: `exp/r2_stack/NOTES.md`; pre-registered recipe: `exp/r2_stack/RECIPE.md`
(written 21:34:27 UTC, before any training; unchanged since).

**Teacher: v1, not v2.** The teacher_v2 agent did not recommend v2, so these students were trained with the round-1
teacher (`--expert-variant v1`) under the fixed round-2 recipe. The names `bc_v2` / `bc_dagger_v2` /
`bc_dagger_v2_seed1` are the pre-registered round-2 method names; every record's `notes` says "TEACHER v1".

**Recipe** (the same for both runs; no checkpoint selection):
- 300 DART demos (σ 0.02, perturb mix) → BC for 20 epochs. That is iteration 0 = `bc_v2`.
- Then 6 DAgger iterations with β = 0.5, 0.25, 0, 0, 0, 0 and 200 rollouts each.
- Each DAgger iteration warm-starts from the previous one: 8 epochs, capped at 6000 optimizer steps.
- Aux weight 0.1, n_exec 2, cameras front + right_wrist at 96×128.
- Final model = iteration 6.
- Runs: seed0 (train seed 0, data seeds 15000–16499) and seed1 (train seed 1, data seeds 17000–18499). All trainings ran on cuda:0.
- Evaluation: `learn.evaluate`, CPU, 1 torch thread per worker, 3 workers. Each model × condition was run once.

| method | checkpoint (exp/r2_stack/…) | nominal | real_perturb | hard_perturb |
|---|---|---|---|---|
| bc_v2 | seed0/ckpt/iter0/ckpt_last.pt (sha256 1dfa9dd9…) | 56/100 (98.6 steps) | 51/100 (104.8) | 29/100 (162.7) |
| bc_dagger_v2 | seed0/ckpt/iter6/ckpt_last.pt (80e9d04a…) | 99/100 (79.8) | 92/100 (81.4) | 80/100 (140.4) |
| bc_dagger_v2_seed1 | seed1/ckpt/iter6/ckpt_last.pt (b93148fb…) | 100/100 (77.5) | 93/100 (81.3) | 73/100 (153.6) |

**Caveats**
- No episodes errored, and every failure is a 400-step timeout.
- On validation seeds, the final models fail through grasp deadlocks: they hover over red without rolling the wrist or closing. A few fail through release deadlocks: they hold red 0.4–2.4 cm above green and never let go.
- hard_perturb was never used before the models were frozen.
- These numbers carry the inference-numerics sensitivity reported in AUDIT_repro: outcomes reproduce exactly only with CPU inference and 1 thread per worker.
- Two training seeds is a small sample. On the same seeds, they are significantly below rule_based on real_perturb and hard_perturb (exact McNemar p = 0.002–0.039, uncorrected). They do not differ significantly from round-1 `bc_dagger`. Details are in NOTES.md.
