# Rule-based visual-IK baseline (`proj/baseline/`)

Owner: baseline agent. Status: see `READY`. Results: `proj/results/baseline_<method>_<task>_<condition>.json`.

The controller uses **only** `obs["images"]` (480x640 front + wrist cameras) and `obs["state"]` (reported joint
positions, which contain the unknown calibration bias under `real()`). It never reads `info["priv"]`, simulator
object state, or `camera_params()` of the wrist cameras (those return the *true* pose). Its calibration knowledge is
what a real engineer has: handout front-camera K/dist, the NOMINAL front-camera pose, the nominal robot-base
placement, the URDF (kinematics + wrist-camera mount), and the box layout (`calib.py`).
Parameters were tuned only on seeds < 50100 under `nominal` and `real_perturb`; `hard_perturb` was never used for tuning.

## Usage

```python
import sys; sys.path.insert(0, "/home/qhhu/yushi/proj/baseline"); sys.path.insert(0, "/home/qhhu/yushi/proj")
from calib import calibration_from_layout
from policy import VisualIKPolicy, Params
pol = VisualIKPolicy("stack", calibration_from_layout(), Params())           # method "rule_based"
# pol = VisualIKPolicy("stack", calibration_from_layout(),
#                      Params(use_wrist=False, wrist_place_refine=False))   # method "rule_based_front"
env = make_env("stack", image_size=None, cameras=("front", "right_wrist"))   # sort: + "left_wrist"
obs, info = env.reset(seed=s); pol.reset()
while True:
    for a in pol.get_action(obs):            # float32[h, 12] (h = 1), dummy_eval.py style
        obs, r, term, trunc, info = env.step(a)
```

Evaluation CLI (spawns `--workers` processes, max 6; writes the SPEC result schema + per-episode diagnostics):

```bash
export MUJOCO_GL=egl
python eval_baseline.py --method rule_based --task lift --condition nominal --seeds 100000:100100 --workers 6
#   --method rule_based | rule_based_front    --condition nominal | real_perturb | hard_perturb
#   --videos N  (save N failure videos + 1 success to media/)   --params '{"look_d1": [0.09]}'
```
Seeds < 100000 are written to `baseline/runs/`, test seeds to `proj/results/`.

## Method

**Front-camera perception** (`perception.py`)
1. HSV thresholds + channel-dominance test (red: H<12 or H>=165, S>=90, R-max(G,B)>=45; green: 38<=H<95,
   S>=80, G-max(R,B)>=25), 3x3 open/close, connected components.
2. Contour points -> `cv2.undistortPointsIter(K, dist)` -> rays with the nominal `T_world_cam` -> intersection with
   the plane of the cube top face (z = 3 cm).
3. Yaw = `minAreaRect` of that planar silhouette (all silhouette edges are parallel to the cube edges: the bottom
   square projects onto the top plane by a homothety about the camera nadir).
4. Centre = model fit: predicted silhouette (top square U bottom square projected about the nadir) vs measured
   extents along the cube axes, the edge farthest from the nadir (always a top-face edge) weighted 4x.
5. Plausibility: inside the board area (box layout + 6 cm), silhouette area 0.35-3 s^2; median of 2 frames.
Validation: `tests/test_perception_synthetic.py` (exact-model ray-cast renderer): median 0.7 mm / max 2.1 mm;
in the sim (`tests/check_sim_cameras.py`): median 0.84 mm / max 1.3 mm, yaw error <= 1.3 deg. Under `real()` the
front-camera extrinsic error alone gives median ~1.4 cm / max ~3 cm localisation error (nominal calibration assumed).

**Kinematics** (`kinematics.py`): FK parsed from the course URDF; damped-least-squares IK with an analytic
Jacobian on [gripper-point position, approach axis, jaw-closing axis]. The approach axis is a *soft* "vertical"
target, so the solution is the least-tilted reachable grasp (top-down in the right box, up to ~16 deg tilt for far
middle-box reaches); 4 face-aligned jaw orientations are scored (tilt, yaw mismatch, wrist roll, jaws swinging
toward the other cube).

**Grasp geometry** (from the jaw meshes / sim pads): gripper opened to 0.9 rad (~6 cm gap), cube centre aimed at
the middle of the open gap (gripper_link x = 1.9 cm, +-1.3 cm tolerance), 9.6 cm along the gripper axis (pad
bottoms 5-7 mm above the table); close to -0.15 rad (force-limited squeeze); held cube assumed against the fixed jaw
(x = -0.9 cm + s/2; measured 0.57 cm).

**Wrist-camera re-localisation** (method `rule_based` only): a *look-at* IK puts a point of the wrist camera's
optical axis on the estimated cube (camera distance 15/13/11 cm, then 10/9/8 cm, farthest reachable), keeping the
wrist roll of the planned grasp; the cube is re-estimated from the wrist image with the same estimator (camera
pose = FK(reported joints) x URDF mount), cut-off blobs trigger a re-centred look; the grasp is re-planned.
Being eye-in-hand, this cancels the front-camera extrinsic error and (to first order) the joint-calibration error.

**Staged control** (20 Hz absolute joint targets): min-jerk joint-space transfers (peak 1.5 rad/s); look poses;
pre-grasp 5 cm back along the approach axis; straight-line Cartesian descent (0.1 m/s); close; straight-line lift
(0.18 m/s) to 12 cm; settle detection from reported joint velocities.
* **Grasp check** (proprioception): gripper angle after closing+lifting > 0.08 rad -> holding (3 cm cube ~0.19 rad,
  empty ~-0.15 rad). Missed grasp -> open, retreat, home, front-camera re-detection, retry (max 3 attempts); the
  retry prefers the jaw axis rotated by 90 deg.
* **Lift**: pick red with the right arm, hold at 12 cm.
* **Stack**: (rule_based) first localise green with the wrist camera (unoccluded view), then pick red, carry over
  green with the jaw axis along green's faces, lower until red's bottom is 4 mm above green's top, open to 0.45 rad,
  retreat, go home, verify with the front camera (red re-estimated at the stacked height must be within 2 cm of
  green, or green hidden) -> otherwise re-grasp red and retry.
* **Sort**: right arm red -> right-box centre, left arm green -> left-box centre (release 8 mm above the table).
  The left arm starts once red is in the air (or immediately if red is >= 8 cm on the right arm's side of green:
  arms cannot cross); failed grasps are retried as above.

**`rule_based_front`** (previous-team style): identical except `use_wrist=False, wrist_place_refine=False`, i.e.
grasp and place targets come only from the front camera (nominal extrinsics), open loop; the proprioceptive grasp
check, front-camera re-detection, stack verification and retries remain ON.

## Results (test seeds 100000-100099, 100 episodes each)

RESULTS_TABLE_PLACEHOLDER

## Files
* `policy.py` (controller), `perception.py`, `kinematics.py`, `calib.py`, `eval_baseline.py`
* `tests/test_perception_synthetic.py`, `tests/check_sim_cameras.py`, `tests/look_strategy_study.py`
  (offline kinematic study of eye-in-hand error cancellation)
* `runs/` validation results (seeds 50000-50059), `media/` failure videos, `SIM_ISSUES.md`
