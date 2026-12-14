# expert_privileged — notes

* What: `so101sim` scripted reactive expert (`make_expert(task)`), using privileged simulator state (true cube poses,
  contacts, true joint angles + calibration offset). No images. Upper bound / data source for BC & DAgger, not a competitor.
* Seeds: test seeds 100000–100099, 100 episodes per task × {nominal (`PerturbConfig.none()`), real_perturb (`PerturbConfig.real()`)}.
* Run: `MUJOCO_GL=egl python -m so101sim.tools.eval_expert --seeds 100000 100100 --out proj/results/expert_privileged.json`
  (render=False; rendering does not change the physics — verified identical outcomes).
* Result: 100/100 on every task and condition (lift ~43 steps, stack ~74, sort ~150 steps at 20 Hz).
  Also 200/200 on validation seeds 50000–50199 and 100/100 on dev seeds 0–99 for every task × condition.
* Caveat: sim world frame has y = -y_SPEC (see so101sim/README.md); robot-robot collisions are disabled in the sim.
* hard_perturb (`PerturbConfig.hard()`, pre-registered held-out stress test, evaluation only): 100/100 for lift (44.3 steps),
  stack (75.9), sort (154.9) on test seeds 100000–100099; appended to expert_privileged.json. Re-running nominal/real_perturb
  after adding hard() reproduced the stored records exactly.
