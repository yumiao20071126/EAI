# so101sim — dual SO-101 tabletop simulator (MuJoCo)

Owner: env agent. **Status: READY, all three tasks verified** (expert 100/100 on the test seeds for lift/stack/sort ×
nominal/real_perturb, see "Verified"). Python: `/home/qhhu/yushi/proj/.venv/bin/python`; always `export MUJOCO_GL=egl`
(the package sets it if unset, but only if `so101sim` is imported before `mujoco`).

```python
import sys; sys.path.insert(0, "/home/qhhu/yushi/proj")
from so101sim import make_env, make_expert, PerturbConfig

env = make_env(task="lift",                 # "lift" | "stack" | "sort"
               image_size=(96, 128),        # (H, W) or None (= 480x640)
               cameras=("front", "left_wrist", "right_wrist"),
               distort_front=True,          # real lens distortion exactly like scripts/distort.py
               perturb=PerturbConfig.none(),# or PerturbConfig.real()
               max_steps=None,              # default lift 300 / stack 400 / sort 600 (20 Hz)
               render=True)                 # render=False -> all-black images, much faster, physics identical
obs, info = env.reset(seed=123)
expert = make_expert("lift"); expert.reset(env)
while True:
    action = expert.act(env)               # float32[12] = [left6, right6] absolute joint targets (rad), measured frame
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated: break
print(info["success"])
```

* `obs = {"images": {"front": uint8[H,W,3], "left_wrist": ..., "right_wrist": ...}, "state": {"left_arm": f32[6], "right_arm": f32[6]}, "prompt": str}`
  (RGB). `state` = measured joint positions (rad) = true + calibration offset (offset = 0 under `none()`).
* Per-arm joint order `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`; limits = URDF limits
  (`env.action_space.low/high`). Commanded targets are clipped to the limits.
* `reward` = 1.0 on the success step else 0. `terminated` on success; `truncated` at `max_steps`.
* `info = {"success": bool, "priv": dict, "task", "seed", "step"}`; `env.unwrapped.priv_state()` returns the same `priv` dict:
  `red_pos, red_quat (w,x,y,z), red_yaw, red_half, red_linvel, red_bottom_z, red_table_contact` (same for `green_*`),
  `left_ee_pos/right_ee_pos` (position of the `grasp` site = grasp aim point between the jaws, see below), `*_tcp_pos`
  (URDF gripper_frame_link, at the fixed-jaw fingertip), `*_ee_quat` (w,x,y,z of gripper_link), `*_ee_xmat` (3x3),
  `{left,right}_grasp_{red,green}` (both jaw pads touch that cube), `{left,right}_touch_{red,green}` (any robot collision geom
  touches it), `cubes_touch`, `q_true` (12 true joint angles), `joint_offset` (12 calibration offsets), `active_cubes`.
* `env.unwrapped.camera_params(name)` -> `dict(K, dist, T_world_cam, width, height, nominal)`; `T_world_cam` = 4x4 camera->world,
  OpenCV convention (x right, y down, z forward). `"front"`: real K/dist scaled to `image_size` (pixel-center-consistent:
  `K'[0,2] = (cx+0.5)*W/640-0.5`), pose = NOMINAL calibration (under `real()` the actual camera is perturbed, the returned
  params are not). `"left_wrist"/"right_wrist"`: pinhole K from fovy 50°, dist = 0, **true current pose (privileged under
  real())**; a fair controller should use `env.unwrapped.wrist_cam_pose_from_joints(side, obs["state"][side+"_arm"])`
  (FK of the measured joints; ~4 mm off under real()).
* Episode seeds fully determine the initial state AND the perturbations (independent RNG streams: the cube layout of seed s is
  identical under `none()` and `real()`). Rendering never changes the physics (tested).
* Single-arm tasks (lift, stack) use the RIGHT arm. The env applies whatever left-arm targets it is given (no override); the
  expert holds the left arm at `HOME`.

## !!! World frame (differs from SPEC.md by the sign of y) !!!

SPEC.md says x forward, y "0 at the board's left edge, increasing to the right", z up. That frame is **left-handed** (it is the
mirror image of the real table; the reference Sapien script `front_camera.py` silently uses that mirrored world). The sim uses the
physically correct right-handed frame:

* z up, table top z = 0; x = distance from the robot-side table edge toward the boxes (same as SPEC);
* **y points LEFT** (seen from behind the robots, looking along +x): **`y_sim = -y_SPEC`**. All SPEC lateral numbers are negated.

With this frame the simulated front image matches `examples/front_camera.png`: robots at the TOP of the image, the long tape strip
(y_SPEC = 0.6) at the image LEFT, middle box slightly right of the image center (`media/compare_front_sim_vs_real.png`; the real
camera seems ~2 cm further along +x than the nominal 0.26 — within the handout's "measured manually" caveat, we keep 0.26).
In the front image the RIGHT arm and right box appear on the image LEFT (camera looks down, image top = robot side).

Use the constants instead of hard-coding: `from so101sim import layout as L`; `L.BOXES`, `L.BOX_CENTERS`, `L.ROBOT_BASE`,
`L.in_box(p, "right")`, `L.to_sim(xy_spec)`.

| item | sim coordinates (m) |
|---|---|
| left box inner region | x∈[0.168,0.332], y∈[-0.204,-0.038] (center (0.25,-0.121)) |
| middle box inner region | x∈[0.168,0.332], y∈[-0.378,-0.222] (center (0.25,-0.30)) |
| right box inner region | x∈[0.168,0.332], y∈[-0.562,-0.396] (center (0.25,-0.479)) |
| tapes (1.8 cm, visual only) | box outlines; inner strips at y=-0.213/-0.387 from x=0 to 0.35; long strip y=-0.609, x∈[0,0.6] |
| left robot base_link origin | (0.022, -0.119, 0), facing +x (base footprint x∈[0,0.087], 11 cm wide, centered on the left box as in Fig. 2) |
| right robot base_link origin | (0.022, -0.481, 0), facing +x (Fig. 2: 6.4 cm + 11/2 cm left of the long tape; SPEC's 0.513 was a misread) |
| shoulder-pan axes | (0.061, -0.119) and (0.061, -0.481) |
| front camera optical center | (0.26, -0.316, 0.407), looking straight down; image right = +y_sim, image down = +x |
| cubes | 3.0 cm (real(): 2.8–3.2 cm), 15 g, red (0.85,0.05,0.05), green (0,0.6,0.2) |

`T_world_cam` (front, nominal) = `[[0,1,0,0.26],[1,0,0,-0.316],[0,0,-1,0.407],[0,0,0,1]]`.
Back-projection: `xn, yn = cv2.undistortPoints(px.reshape(1,1,2).astype(np.float32), K, dist).ravel()`,
`ray = T[:3,:3] @ [xn, yn, 1]`, `p = T[:3,3] + ray * (z_plane - T[2,3]) / ray[2]`. Tested: projecting the true cube top center
with `camera_params("front")` lands within 0.1–0.2 % of the image width of the rendered red blob centroid (nominal).

## Scene / physics / control

* Robots: built directly from `assets/SO101/so101.urdf` (kinematics, inertials, joint limits); meshes converted to binary,
  decimated copies in `so101sim/assets/meshes/`. Sort enables cross-arm convex mesh contacts by default.
  Use `arm_contacts=False` to isolate the effect of this setting. The fields `arm_contact` and `arm_contact_ever`
  report contact during the last control interval and the entire episode respectively. Cube and table contacts
  still use primitive pads and boxes. Historical numbers below used the earlier contact and reset settings.
* Gripper: positive = open. Jaw gap ≈ 1.8 cm at 0, 3.8 cm at 0.3, 5.6 cm at 0.6, 7.7 cm at 1.0 rad; a 3 cm cube is held at
  ≈0.18 rad. `so101sim.GRIPPER_OPEN = 0.7`, `GRIPPER_CLOSED = -0.1` (force-limited actuator ±0.45 N·m ≈ 7 N squeeze).
* Sites per arm (`<side>/grasp`, `<side>/tcp`, camera `<side>/wrist_cam`): `grasp` is at gripper_link (0.0125, 0, -0.088),
  i.e. the cube center when the open gripper is correctly placed for a grasp (5.5 mm clearance to the fixed jaw); a squeezed
  cube ends ~4 mm closer to the fixed jaw. Pads reach ~1.85 cm below the grasp site, so keep the site ≥ 2 cm above the table.
* Actuators: MuJoCo position servos on all 12 joints, kp = 40 N·m/rad, kv = 1.5, |τ| ≤ 3 N·m (STS3215-like), armature 0.01,
  gravity compensation on all arm links. Gripper kp 4, kv 0.15. Physics dt 2 ms, 25 substeps per 20 Hz control step.
  Measured (tests/test_physics.py): a 0.1 rad step on 5 joints is 70 % done after one control step, 95 % after two, error
  < 0.0003 rad after 5; holding error at HOME 0.00025 rad; resting cube drift 0.05 mm / 10 s; a grasped cube survives an
  aggressive ±0.5–0.8 rad sinusoidal swing in 10/10 trials (nominal and real) with ≤ 2.5 mm slip relative to the gripper.
* Each arm starts at `HOME = [0, -1.44, 0.6, 1.48, 0, 0]` plus U(±0.03) rad joint noise (gripper 0).
  The console harness passes measured joint positions via `reset(options={"start_state": {"right": q}})`
  before physics settling and observation buffering. Each value is a six-element vector in radians.
* Initial states: lift — red uniformly in the right box with 2 cm margin, yaw U(−45°,45°) (green parked off-camera at
  (0.55,-1.1)). stack — red & green in the right box (2 cm margin), center distance ≥ 5 cm. sort — red & green in the middle box
  (2 cm margin), ≥ 4.5 cm apart. All yaws U(−45°,45°). Sampling also checks the rotated footprint of
  each cube and a minimum separation of two circumscribed radii for a 17 mm half-width.
* Success: **lift** lowest cube corner ≥ 5 cm above the table. **stack** red–green xy offset < 1.5 cm, |z gap − (h_r+h_g)| < 4 mm,
  red touching green, red touching no robot geom, green resting on the table, red speed < 5 cm/s for 0.5 s.
  **sort** requires the full rotated footprints inside the corresponding boxes (red right, green left), both resting
  on the table (|z−h| < 4 mm, speed < 5 cm/s, table contact) and released for at least 0.15 s.
  At 20 Hz Stack and Sort require 10 and 3 consecutive frames respectively. At 30 Hz they require 15 and 5.
  The environment alternates 16 and 17 physics substeps at 30 Hz to avoid accumulating timing error.

## Cameras

* Front: rendered exactly like `scripts/distort.py`: for every pixel of the distorted output the same
  `cv2.undistortPoints(K, dist)` ray; we sample a square-pixel pinhole MuJoCo render covering |xn| ≤ 0.95, |yn| ≤ 0.70 (rays beyond
  come only from the non-invertible outer ring of this lens model, r > ~310 px at 640x480, where the 5-iteration solver does not
  converge; they are clamped, BORDER_REPLICATE as in the reference). The outer ring therefore shows the same "folded" artifacts as
  the reference script's output. Maps are cached per output size; at 96x128 the pinhole render is small too.
  `so101sim.cameras.get_distorted_image_reference` is the verbatim reference function.
* `distort_front=False`: undistorted pinhole front image, f = 0.6·570·(W/640), principal point at the center, dist = 0
  (`camera_params` reflects this).
* Wrist cameras: at the URDF `camera_link` (gripper_link offset (0,-0.0383,-0.068), rpy (-π, 1.1345, π/2)), Sapien camera axes
  (x forward, z up) converted to MuJoCo; fovy 50°, no distortion. The jaws are visible at the bottom of the image.

## Perturbations (`PerturbConfig.real()`, sampled per episode from the seed)

front-camera pose error (U(±1.5 cm) per axis, rotation U(−2°,2°) about a random axis; `camera_params` stays nominal → projected
cube positions are off by ~4.4 % of the image width on average); per-joint calibration offset U(±2°) on all 12 joints (reported
state = true + δ, servo target = action − δ); actuator kp/kv scale U(0.8,1.2) per joint; cube edge U(2.8,3.2) cm per cube; cube
friction scale U(0.6,1.2) per cube; light intensity ±30 % and key-light direction jitter; RGB jitter ±0.06 on red/green/table/tape
materials; Gaussian pixel noise σ = 4 (0–255) on all images. Individual fields: `PerturbConfig(cam_trans=..., cam_rot_deg=...,
joint_offset_deg=..., gain_frac=..., cube_size=(lo,hi), friction=(lo,hi), light=..., color=..., image_noise=...)`.

## Held-out stress test: `PerturbConfig.hard()` (EVALUATION ONLY — never train or tune on it)

Pre-registered robustness test, condition name in results: **`hard_perturb`**. `none()` and `real()` are unchanged bit-for-bit
(verified: identical images/states/actions/priv along 36 expert rollouts at 96x128 and 240x320, identical full-res images,
identical test-seed results). `hard()` = real() with ~2x magnitudes plus four new terms:

| term | real() | hard() |
|---|---|---|
| front camera pose error | ±1.5 cm/axis, ±2° | ±3 cm/axis, ±4° |
| joint calibration offset (state + servo) | ±2° | ±4° |
| actuator kp/kv scale | ±20 % | ±30 % |
| cube edge | 2.8–3.2 cm | 2.7–3.3 cm |
| cube friction scale | 0.6–1.2 | 0.5–1.2 |
| light intensity / direction jitter | ±30 % | ±50 % |
| material RGB jitter | 0.06 | 0.10 |
| pixel noise σ | 4 | 6 |
| `wrist_cam_trans`, `wrist_cam_rot_deg` (new) | 0 | ±4 mm/axis, ±3° about a random axis |
| `servo_deadband_deg` (new) | 0 | 0.5° |
| `obs_latency_steps` (new) | 0 | 1 |

* Same unit draws as real() for the shared terms (hard offsets are exactly 2x the real offsets of the same seed); cube layout
  identical across none/real/hard. The new terms use a 4th independent stream `SeedSequence(seed, spawn_key=(3,))`.
* Wrist-camera mount error: the wrist cameras are RENDERED from the displaced mount (`model.cam_pos/cam_quat` of
  `<side>/wrist_cam`). `wrist_cam_pose_from_joints()` always uses the NOMINAL mount (separate never-perturbed model), so
  controllers see the error. `camera_params("<side>_wrist")` still returns the true (displaced) pose — privileged.
* Servo deadband: once per 20 Hz control step, each joint (all 12) whose servo target (true frame) is within the deadband of its
  current true position holds its current position for that step (no reaction to the small command); otherwise it tracks the
  command normally. Steady-state errors up to the deadband (~2–3 mm at the gripper) result.
* Observation latency k: `obs` (images AND state) returned by `reset()`/`step()` is the observation from k control steps
  earlier; at reset the first observation is repeated. `info` (success, priv) is NOT delayed. Physics is unaffected.
* Fields can also be used individually, e.g. `dataclasses.replace(PerturbConfig.real(), obs_latency_steps=1)`.
* Expert under hard() (privileged true joints/offsets, as before): 100/100 per task on the test seeds (table below), so no
  magnitude needed adjusting. `tests/test_hard.py` checks the latency shift, deadband, mount and draw alignment.

## IK (`so101sim/ik.py`)

```python
from so101sim.ik import ArmIK, min_tilt
ik = ArmIK(env.unwrapped.model, "right", site="grasp")   # site: "grasp" (aim point between the jaws) or "tcp"
q5, pos_err = ik.solve(q_init, target_pos, yaw=0.3)                  # top-down; closing axis (fixed->moving jaw) yaw, mod pi
q5, pos_err = ik.solve(q_init, target_pos, yaw=0.3, directed=True)   # moving jaw on the +yaw side
q5, pos_err = ik.solve(q_init, target_pos, yaw=None, tilt=0.4)       # pointing down, tilted 0.4 rad radially outward
tilt = min_tilt(r, z)   # minimal feasible tilt at horizontal distance r from ik.pan_origin and grasp-site height z
p, R = ik.fk(q5)         # grasp-site position and gripper_link rotation
```
DLS on position + approach direction (+ closing axis), ~1 ms per solve (q_init: 5 or 6 joints, warm start). Returned angles are
TRUE joint angles; add `priv["joint_offset"]` (expert) — a non-privileged controller just uses the measured state.
The SO-101 wrist_flex limit (±1.658) makes a purely top-down gripper infeasible above ~6–8 cm (grasp site) or beyond r ≈ 0.28 m,
hence the precomputed `min_tilt` table (`assets/tilt_table.npz`): top-down at grasp height everywhere in the boxes except the far
corners of the middle box (tilt ≤ ~0.4), forward-tilted when high. All box regions are reachable by the respective arm(s).

## Privileged expert

`make_expert(task)`; `expert.reset(env)`; `expert.act(env) -> float32[12]` (absolute targets in the measured joint frame).
Reactive: the phase is re-derived from the state at every call (only memoized pure functions of the state, no phase memory):
approach (pre-grasp 5.5 cm back along the approach axis) → descend along the gripper axis → close when the cube is between the
jaws → lift / carry at 10 cm → lower until the lowest cube corner is ≤ 4 mm above the support or touches it → release → retreat →
HOME. Re-opens and retries if the jaws closed on nothing or the cube dropped; backs off if a jaw rests on the cube. Grasp yaw =
one of the 4 face-aligned directed closing directions, chosen by IK feasibility (grasp + pre-grasp), clearance of the open
moving jaw from the other cube, wrist-roll limits, then the smallest wrist rotation. Cartesian steps ≤ 1.25 cm/step (0.5 cm/step
near contact), joint step ≤ 0.1 rad/step. Sort: right arm red→right-box center, left arm green→left-box center; the left arm
works concurrently only if red is ≥ 8 cm to the right of green (no crossing), otherwise it waits at HOME until red has left the
middle box. Uses privileged TRUE joint angles, contacts and the calibration offset (teacher only). `expert.phase` holds the
current phase names (logging only).

DAgger-style check (`tests/test_reactive.py`): after a 20–60-step prefix of expert actions + N(0, 0.15 rad) noise with random
gripper toggles, the expert alone recovers in 20/20 seeds for every task × {nominal, real}. Determinism (same seed → identical
images/states) verified.

## Teacher v2 (round 2, added 2026-12-01 by agent teacher_v2): `make_expert(task, variant="v2")`

`make_expert(task)` == `make_expert(task, variant="v1")` = the expert above, **unchanged** (verified against a copy of the
original file: every action, true joint angle and cube pose identical along whole episodes, lift/stack/sort ×
nominal/real/hard, 3 × 36 episodes after each edit; `exp/teacher_v2/scripts/verify_v1_identical.py`). The new variants
are subclasses in `expert.py` (`ExpertV2`, `ExpertV2R`); everything not listed below (phases, thresholds, speeds, sort
coordination) is inherited from v1, and they stay reactive (phase re-derived from the state at every call; the only
cache is a memoized pure function of the quantized cube pose).

Problem addressed: round-1 students fail only by grasp deadlocks. v1's `_choose_yaw` ranks the 4 directed face-aligned
grasp yaws by |rotation from the CURRENT gripper yaw| (and checks roll limits on the current roll), so when the wrist is
~45° between two options the label flips between rolling one way or the other; the L1 student averages this into ~0
roll and hovers with the jaws on the cube (`exp/exp_sort/NOTES.md` §10).

**`variant="v2"` (the round-2 teacher):**
1. Grasp-yaw choice from the SCENE only. Each option k (closing yaw = cube yaw + k·90°, moving jaw on the +yaw side) is
   mapped to the wrist roll that realizes it at the grasp pose (closing yaw at the neutral roll 0 = HOME roll of the
   roll-0 IK grasp pose; sign of d yaw / d roll by FK). Rank = (infeasible: grasp or pre-grasp IK error ≥ 3 mm or target
   roll outside the joint limits − 0.05 rad; open-jaw clearance from the other cube < 3.8 cm; −clearance;
   |target roll − 0| + 3·tilt·|sin(yaw − radial)|), i.e. v1's terms minus the current-roll ones. The option table is
   memoized per cube-pose bin (3 mm / 0.02 rad) and evaluated at the bin centre (never depends on query history).
2. One small hysteresis (the only robot-state dependence of the choice): if the cube is already between the jaws and the
   gripper is within 0.15 rad (the descend gate) of a feasible, fully clear option whose cost is within 0.10 rad of the
   best, that option is kept (no 90° re-orientation in the middle of a close when a nudged cube sits at the tie).
3. Motion toward the chosen yaw seeds the IK with that option's TARGET roll (v1 seeds with the current roll and follows
   the shortest closing-yaw rotation; with a roll far from neutral — after a perturbed prefix or a student's motion —
   that could run into the roll limit and stall: found by the recovery test, sort seed 10, before this fix).

`variant="v2r"` (experimental, **not recommended**): v2 + rotation-free `backoff`/`reopen` (roll held, translation only).
It was motivated by the replayed deadlocks (there the v1/v2 backoff label is "roll 0.1 rad/step, translate ~0.5 mm/step"
because the joint step is scaled uniformly to ≤ 0.1 rad), but it did worse in the learnability A/B (below).

Measured (all commands and logs: `exp/teacher_v2/NOTES.md`):

| teacher, dev seeds 0–199, render=False | lift nominal / real | stack nominal / real | sort nominal / real |
|---|---|---|---|
| v2 final (`results/teacher_v2_dev.json`) | 200/200, 200/200 (43.5 / 43.8 steps) | 200/200, 200/200 (74.3 / 74.7) | 200/200, 200/200 (150.2 / 150.8) |
| v2r final (`exp/teacher_v2/teacher_v2r_dev_final.json`) | 200/200, 200/200 (45.7 / 46.1) | 200/200, 200/200 (76.8 / 77.3) | 200/200, 200/200 (153.2 / 153.8) |

Recovery check (procedure of `tests/test_reactive.py`, 20 seeds × 3 tasks × 2 conditions): v2 final 120/120 (v1: 120/120 as reported above; v2r: 118/120 before fix 3, sort-nominal 20/20 after it, other v2r cells not re-run).
hard_perturb (information only, design frozen, dev seeds 0–199, code before fix 3): v2 200/200 on lift, stack and sort.

Label-flip metric on states visited by round-1 students (val seeds; offline replay; a state counts if a ±1°/±2° change
of the robot's own wrist roll, or a random ±2° change of its other arm joints, changes the chosen grasp option, or
reverses a ≥ 0.05 rad wrist-roll command):

| student states (val seeds, offline replay) | n | grasp-option flip v1 → v2 | roll-direction flip v1 → v2 |
|---|---|---|---|
| stack student (exp_stack/main iter6), nominal + real, all grasp-seeking states | 3941 | 10.7 % → 0.2 % | 10.5 % → 0.0 % |
| … only deadlock states (failed episodes, last 200 steps) | 400 | 15.2 % → 0 % | 15.2 % → 0 % |
| sort student (exp_sort/cont iter7), real, all grasp-seeking states (both arms) | 4961 | 1.6 % → 0.0 % | 1.5 % → 0.0 % |
| … only deadlock states | 660 | 0 % → 0 % | 0 % → 0 % |

Caveat (measured, important): inside every replayed grasp deadlock (stack 4, sort 10 episodes) the teacher label is a
constant max-rate wrist roll (0.1 rad/step, same sign throughout) for v1 and for v2 — the student simply does not
execute it. v2 removes the robot-state-dependent flips, but the deadlocks are a perception/learning problem of the roll
direction, not (only) a label-flip problem; see the A/B in `learn/README.md` §8.

Usage: `make_expert("stack", variant="v2")`; `learn.dagger/learn.collect --expert-variant v2`,
`learn.evaluate --policy expert --expert-variant v2`, `python -m so101sim.tools.eval_expert --variant v2`.
Learnability A/B and recommendation: `learn/README.md` §8 — result: **no student improvement** at the tested budget
(stack, 2 replicates, iteration-2 val success v2 208/400 vs v1 216/400, Fisher p = 0.62).

## Verified (measured)

Expert success (render=False; rendering is physics-identical), final version 2026-12-01:

| task | condition | dev seeds 0–99 | val seeds 50000–50199 | **test 100000–100099** | avg steps (test, success) |
|---|---|---|---|---|---|
| lift | nominal | 100/100 | 200/200 | **100/100** | 43.1 |
| lift | real_perturb | 100/100 | 200/200 | **100/100** | 43.4 |
| stack | nominal | 100/100 | 200/200 | **100/100** | 74.1 |
| stack | real_perturb | 100/100 | 200/200 | **100/100** | 74.6 |
| sort | nominal | 100/100 | 200/200 | **100/100** | 150.2 |
| sort | real_perturb | 100/100 | 200/200 | **100/100** | 150.7 |
| lift | hard_perturb | 100/100 | – | **100/100** | 44.3 |
| stack | hard_perturb | 100/100 | – | **100/100** | 75.9 |
| sort | hard_perturb | 100/100 | – | **100/100** | 154.9 |

Recorded in `proj/results/expert_privileged.json` (SPEC schema, plus `failed_seeds`); hard_perturb records appended
(`python -m so101sim.tools.eval_expert --seeds 100000 100100 --conds hard_perturb --out ... --append`).

## Speed (single process, EGL on the shared GPU, 3 cameras, incl. 25 physics substeps; `tools/bench.py`, varies with load)

| setting | env.step | expert + env.step | reset |
|---|---|---|---|
| 96x128, 3 cams, nominal | ~800 steps/s | ~350 steps/s | 1.1 ms |
| 96x128, 3 cams, real() (pixel noise) | ~490 steps/s | ~290 steps/s | 2.0 ms |
| 480x640, 3 cams | ~460 steps/s | ~250 steps/s | 2.0 ms |
| render=False | ~1800 steps/s | ~450 steps/s | 0.4 ms |

## Files

`env.py` (env, PerturbConfig), `scene.py` (URDF→MJCF), `layout.py` (frame + constants), `cameras.py` (distortion), `ik.py`,
`expert.py`, `tools/eval_expert.py` (`python -m so101sim.tools.eval_expert --seeds 100000 100100 --out ...`), `tools/bench.py`,
`tools/make_videos.py`, `tests/test_physics.py`, `tests/test_camera.py`, `tests/test_reactive.py`, `media/` (sample images,
`compare_front_sim_vs_real.png`, `rollout_{lift,stack,sort}.gif`: front | left wrist | right wrist).

## Practical notes

* Multiprocessing: create envs INSIDE worker processes (EGL contexts must not cross a fork); ≤ 8 workers per agent.
  Env creation ~0.2 s (first EGL init in a process can take a few s).
* GPU memory: each env's GL offscreen buffers are now allocated only as large as its images need (rendered pixels verified
  identical). Measured per env at 96x128: 84 → 57 MiB for the first env in a process, ~78 → ~51 MiB for each additional one.
  The GPUs are nearly full; if `MjrContext` fails with "Offscreen framebuffer is not complete", GPU memory ran out — retry later
  or use fewer env processes. `env.model.vis.global_.offwidth/offheight` stay 1280x1024 for your own renderers.
* Changelog: READY was first touched at 15:37 (lift/stack verified). Until ~15:50 the expert/grasp site were being improved
  (grasp site x 0.0085 → 0.0125, axis-aligned approach, IK-checked yaw choice, lowest-corner release). Obs/action API, HOME,
  layout, cameras and success checks did not change; data collected with the earlier expert are still valid demonstrations.
* Changelog 2: added `PerturbConfig.hard()` + 4 new fields (default off), the `hard_perturb` eval condition, the nominal-mount
  FK model inside `wrist_cam_pose_from_joints` (bit-identical output for none/real), and right-sized GL buffers. none()/real()
  behaviour and all recorded results unchanged (bit-for-bit). Flag: `so101sim/HARD_READY`.

## Known limitations

* No robot-robot collision (the sort expert avoids crossings by sequencing; a learned policy could pass arms through each other).
* Front-camera outer ring follows the reference polynomial model (folded artifacts), not the real lens' true periphery.
* Visual fidelity: flat materials, no letters on the cubes, simple lighting; shadows are blocky.
* The expert is fast (lift in ~2 s); real teleoperated demos are slower.
