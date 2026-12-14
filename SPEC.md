# Track 1 SO-101 — shared project spec (all agents MUST follow this)

Goal: show that a **trained** RGB visuomotor policy beats a well-implemented **rule-based visual IK** controller
on Lift / Stack / Sort in simulation, under identical test seeds and conditions, for the mid-term report (due 2026-12-02).
Be honest: never report a number you did not measure; record every eval in `proj/results/*.json`.

## Environment / resources
- Python: `/home/qhhu/yushi/proj/.venv/bin/python` (torch 2.7.1+cu128 works on the RTX 5090s, mujoco 4.0.1, gymnasium, cv2, tyro, scipy).
  Install extra pip packages into this venv only if really needed (`proj/.venv/bin/pip install ...`).
- Rendering: always `export MUJOCO_GL=egl`.
- CPU: 48 cores shared by up to ~8 agents. **Each agent: at most 8 worker processes / `torch.set_num_threads(8)`** unless told otherwise.
- GPU: both RTX 5090s are ~95% occupied by OTHER users' jobs (only ~1–2 GB free each). Do not kill anything.
  Use GPU only after checking `nvidia-smi --query-gpu=memory.free --format=csv`, keep each process < 1.2 GB
  (`torch.cuda.set_per_process_memory_fraction`), and fall back to CPU on OOM. Prefer small CNNs that train fine on CPU.
- Disk: only ~44 GB free on the whole machine. **Each agent may use at most 4 GB** under `proj/`. Store images at reduced
  resolution (e.g. 96x128) as uint8, compressed (`np.savez_compressed` or JPEG). Delete scratch data you no longer need.
- Reference assets: `/home/qhhu/yushi/track1_details/track1_reference_scripts/` (URDF at `assets/SO101/so101.urdf`,
  camera scripts, `scripts/distort.py`, `scripts/dummy_eval.py`). Handout: `/home/qhhu/yushi/track1_details/track1_realworld_details.pdf`.
  Note `assets/SO101/assets/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl` is ASCII STL; MuJoCo needs binary (convert a copy, don't edit originals).

## Directory layout (`/home/qhhu/yushi/proj/`)
- `so101sim/`  — simulator package (env, scene, IK, privileged expert, perturbations). Owner: env agent.
- `baseline/`  — rule-based visual IK controller. Owner: baseline agent.
- `learn/`     — dataset, models, BC/DAgger training, policy wrapper, evaluation harness. Owner: learning agent.
- `exp/<name>/` — each experiment agent's scripts, logs, checkpoints (keep checkpoints small).
- `results/<name>.json` — final measured numbers (schema below). `results/<name>.md` — short notes (what was run, caveats).
- `report/` — LaTeX + final PDF.

## World frame and scene (from handout Fig. 2 and `scripts/front_camera.py`)
- Table top is z = 0. x = distance from the robot-side (front) table edge toward the camera/boxes, y = lateral, 0 at the board's left edge
  (left robot side), increasing to the right. Units: meters, radians.
- Black tape (1.8 cm wide, ~1 mm tall visual only) forms three boxes. Box inner regions:
  left box  x∈[0.168,0.332], y∈[0.038,0.204];  middle box x∈[0.168,0.332], y∈[0.222,0.378];  right box x∈[0.168,0.332], y∈[0.396,0.562].
  Also the two vertical tape strips below the middle box (x∈[0,0.15]) at y≈0.213 and y≈0.387, and the long tape at y≈0.6 as in the figure.
- Robots: two SO-101 arms, bases on the table at the front edge facing +x. Left base ≈ (x 0.0–0.03, y≈0.119), right base ≈ (y≈0.513).
  (Env agent: pick exact values that look like the figure and keep all box regions reachable; document them in `so101sim/README.md`.)
- Cubes: 3.0 cm, red (1,0,0)-ish and green (0,0.6,0.2)-ish, mass ~15 g, realistic friction.
- Front camera: optical center at (0.26, 0.316, 0.407), looking straight down; 480x640; real intrinsics
  K = [[570.2174,0,327.4598],[0,570.1797,260.8364],[0,0,1]], dist = [-0.735413911, 0.949258417, 0.000189059, -0.002003513, -0.864150312].
  Render a pinhole image then apply the real distortion exactly like `scripts/distort.py` (`get_distorted_image`). Orientation must
  match the real example `examples/front_camera.png` (robots at the image bottom or top as in that photo — check it).
- Wrist cameras: one per arm, attached at the URDF `camera_link`-like frame (see `scripts/robot.py`), 480x640, fovy 50°.

## Env API (`from so101sim import make_env, make_expert, PerturbConfig`)
```python
env = make_env(task="lift"|"stack"|"sort", image_size=(96,128) or None (=480x640),
               cameras=("front","left_wrist","right_wrist"), distort_front=True,
               perturb=PerturbConfig.none() | PerturbConfig.real(), max_steps=None)  # gymnasium.Env
obs, info = env.reset(seed=int)
obs = {"images": {"front": uint8[H,W,3], "left_wrist": ..., "right_wrist": ...},
       "state":  {"left_arm": float32[6], "right_arm": float32[6]},   # measured joint positions (rad), incl. calibration bias if perturbed
       "prompt": str}
obs, reward, terminated, truncated, info = env.step(action)  # action float32[12] = [left6, right6] ABSOLUTE joint position targets (rad)
info["success"]: bool   info["priv"]: dict with red/green cube pos+quat, ee poses, grasp flags   env.unwrapped.priv_state()
env.unwrapped.camera_params("front") -> dict(K, dist, T_world_cam (4x4, OpenCV convention x right / y down / z forward), width, height)
```
- Per-arm joint order: `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`.
- Control: 20 Hz joint-position targets (real robot only supports target joint position control). Physics substeps inside.
- Single-arm tasks (lift, stack) use the RIGHT arm; the left arm's target should stay at its home pose (policies output it anyway).
- `max_steps` defaults: lift 300, stack 400, sort 600 (15 / 20 / 30 s). Episode terminates on success.
- Success: **lift** red cube bottom ≥ 5 cm above table. **stack** red cube resting on green (xy offset < 1.5 cm, z gap consistent with
  contact), red released by the gripper, stable for 10 consecutive steps. **sort** red cube inside right box inner region, green inside left
  box inner region, both resting on the table and released.
- Initial states: lift — red cube uniformly in right box (2 cm margin), yaw U(−45°,45°). stack — red & green in right box, ≥ 5 cm apart.
  sort — red & green both in middle box, ≥ 4.5 cm apart.

## Perturbations (`PerturbConfig`)
`none()` = nominal. `real()` = "sim-to-real-like" errors sampled per episode from the seed:
front-camera extrinsic error (±1.5 cm translation, ±2° rotation) — controllers still assume the nominal calibration;
per-joint calibration offset in the *reported* state and the actual servo (±2°); actuator gain ±20%; cube size 2.8–3.2 cm;
friction 0.6–1.2×; lighting intensity/direction and RGB color jitter on cube/table colors; image noise.
Both baseline and learned policies are evaluated on exactly the same seeds/perturbations.

## Privileged expert (`make_expert(task)`)
Uses `priv` state (true cube poses). `expert.reset(env)`, `expert.act(env) -> float32[12]`. **Must be reactive**: it re-derives its phase
from the current state every call (e.g. "is cube grasped?", "is gripper above cube?"), so it gives sensible corrective labels on states
visited by a different policy (needed for DAgger), and retries a failed grasp. Target ≥ 95% success on all tasks under `none()` and `real()`.

## Seeds
Training / demo collection: seeds in [0, 50000). Validation: [50000, 50100). **Test: seeds 100000–100099 (100 episodes) per task per condition**.
Never tune on test seeds.

## Results schema (`proj/results/<name>.json`)
```json
{"method": "...", "task": "lift", "condition": "nominal|real_perturb", "seeds": [100000, 100099], "episodes": 100,
 "successes": 87, "success_rate": 0.87, "avg_steps_success": 123.4, "train_info": {...}, "notes": "..."}
```
A file may contain a list of such records.
Records must include `seeds` (test range 100000–100099) — records without it are ignored by the report builder.

**Canonical `method` strings** (the report builder matches on these):
`rule_based` (strong visual IK baseline: front camera + wrist-camera re-localization),
`rule_based_front` ("ordinary" visual IK as in the previous report: front camera only, open loop),
`bc` (BC on expert demos, no DAgger), `bc_dagger` (ours: BC+DAgger, full model),
`residual` (learned residual on top of rule-based), `teacher` (privileged expert, upper bound),
ablations: `abl_no_dart`, `abl_no_dr`, `abl_no_wrist`. Put any extra detail in `notes` / `train_info`, not in `method`.
`condition` must be `nominal`, `real_perturb` or `hard_perturb`; `task` must be `lift`, `stack` or `sort`.

## Coordinator updates (2026-12-01 16:00 UTC) — these override earlier text
- **World frame**: the sim uses `y_sim = -y_SPEC` (SPEC's frame was mirrored). Use `from so101sim import layout as L`; see `so101sim/README.md`.
- **`hard_perturb`** = `PerturbConfig.hard()` (added when `proj/so101sim/HARD_READY` exists): roughly doubled calibration/camera errors +
  wrist-camera mount error + servo deadband + 1-step observation latency. **Evaluation-only, held out**: no method trains, tunes, or
  selects checkpoints on it. Train/val only with `none`/`real` (`mix`). Freeze everything before looking at hard results.
- Checkpoint/recipe selection uses validation seeds 50000–50199 only. Test seeds 100000–100099 are used exactly once per final model.
- GPU memory is scarce: each env process uses 40–85 MB of GPU memory for EGL rendering; Mesa software EGL does NOT work here.
  Keep ≤ 6 env workers per agent; `learn/` already retries env creation on EGL errors.

## Status flags
When a component is usable by others, touch `proj/<component>/READY` and write usage into `proj/<component>/README.md`.
- **Baseline status (coordinator, 16:58 UTC)**: the baseline agent was stopped by the user at ~16:40 UTC, after its evaluation
  processes had finished. All 18 test cells (rule_based, rule_based_front × lift/stack/sort × nominal/real_perturb/hard_perturb,
  100 test seeds each) are complete in `results/baseline_rule_based*.json`; parameters were frozen before hard_perturb
  (`baseline/FROZEN_PARAMS.txt`). `baseline/README.md` (written 16:03) predates the hard_perturb runs. The coordinator touched
  `baseline/READY` to signal completeness; no baseline code was changed afterwards.

## Round 2 pre-registration (coordinator, 2026-12-01 20:45 UTC) — written BEFORE any round-2 run
Motivation (from round-1 audits, results/AUDIT_*.md): every student failure is a grasp deadlock. The teacher's
`_choose_yaw` ranks the 4 directed grasp yaws partly by |rotation from the CURRENT wrist roll|, so its label flips
when the wrist is between two options; the student averages the flips into no motion.
1. **Teacher v2**: `make_expert(task, variant="v2")` (default stays v1, bit-identical). Its grasp-yaw choice must not
   flip with small changes of the robot's own state (a function of the cube/scene, with at most a small, documented
   hysteresis). Developed on dev seeds < 50000 and val seeds 50000–50199 only.
2. **Fixed student recipe, no checkpoint selection**: final model = LAST DAgger iteration of the recipe written in
   `exp/r2_<task>/RECIPE.md` before training starts; n_exec 2. Two training seeds per task when resources allow.
   Methods: `bc_v2` (iteration 0), `bc_dagger_v2`, `bc_dagger_v2_seed1`.
3. **Confirmatory test set: seeds 100100–100199**, never used before. EVERY frozen method (rule_based, rule_based_front,
   teacher, round-1 students bc / bc_dagger / bc_dagger_seed1 / bc_dagger_seed2 / bc_dagger_explore, round-2 students)
   is evaluated exactly once on it × {nominal, real_perturb, hard_perturb}. Round-1 test seeds 100000–100099 are not
   used again. Report v2 uses the confirmatory set as its main table.
4. `hard_perturb` stays held out: no deadband/latency/wrist-mount randomization in training.
5. Sort: arm–arm proximity is logged per episode for every method (contacts stay disabled in the sim); report
   collision-adjusted success (interpenetration or < 1 cm = failure) next to raw success.
