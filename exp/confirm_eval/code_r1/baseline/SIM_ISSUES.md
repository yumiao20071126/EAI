# Simulator notes from the baseline agent (no blocking bugs found)

Checked against `so101sim` (READY version of 2026-12-01). Nothing here prevented the baseline from working;
these are observations that may matter for other agents / the report.

1. **`camera_params("left_wrist"/"right_wrist")` returns the TRUE current wrist-camera pose** (it reads
   `data.cam_xpos/xmat`, i.e. it includes the joint-calibration offset under `real()`). A controller or policy that
   consumes it would get privileged information. The baseline never calls it at run time; it computes the wrist
   camera pose from FK of the *reported* joint state + the URDF `camera_link` mount (verified to match the sim
   exactly, 0.0 mm / 0.0 deg, under `none()`: `tests/check_sim_cameras.py`).
2. The front image is formed with `cv2.undistortPoints` (5 iterations, like the reference `distort.py`). In the
   box regions this agrees with the converged inverse (`cv2.undistortPointsIter`) to well below a pixel; the baseline
   uses the converged inverse. Measured front-camera cube localisation in the sim under `none()`:
   median 0.84 mm, max 1.3 mm, yaw error <= 1.3 deg (24 cubes, seeds 50000-50011).
3. `scene.GRASP_SITE_POS` = (0.0085, 0, -0.088) in gripper_link. With the baseline's grasp (depth 9.6 cm, cube
   pushed against the fixed jaw) the held 3 cm cube centre was measured at (0.0057, 0.0001, -0.0965) +- 0.3 mm
   (nominal); the expert's site convention is just a different reference point, not a bug.
4. Grasping with the cube centre at the grasp site (depth 8.8 cm) would put the pad bottoms (z = -0.104 /
   -0.106 in gripper_link) ~1-4 mm *into* the table; the expert compensates with GRASP_DZ = +3 mm. The baseline
   uses a 9.6 cm depth (pads 5-7 mm above the table nominally).
5. Robot-robot contacts are disabled (documented). The baseline's sort sequencing never relies on it (the left arm
   only starts when red has been lifted, or when red is >= 8 cm on the right arm's side of green).
6. Under `real()` the reported-joint calibration offsets (+-2 deg on every joint) dominate the remaining baseline
   failures: for far reaches into the middle box the believed wrist-camera pose can be off by 1-1.6 cm / 4-5 deg,
   and the eye-in-hand correction cancels this only to first order (residual grasp error up to ~1-2 cm, plus up
   to ~1.2 cm height error that the camera cannot observe). This is a property of the perturbation, not a bug.
