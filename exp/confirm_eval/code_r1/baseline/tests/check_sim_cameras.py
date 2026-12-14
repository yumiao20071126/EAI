"""Offline verification of the baseline's camera models against the simulator (uses priv ONLY for checking)."""
import os, sys, math
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/qhhu/yushi/proj")
import numpy as np, cv2
from so101sim import make_env, PerturbConfig
from calib import calibration_from_layout
from kinematics import SO101Kinematics
from perception import Camera, detect_cubes

np.set_printoptions(precision=4, suppress=True)
cal = calibration_from_layout()
kin = SO101Kinematics()
env = make_env("stack", image_size=None, perturb=PerturbConfig.none())
errs = []
for seed in range(50000, 50012):
    obs, info = env.reset(seed=seed)
    pr = info["priv"]
    cam = Camera(cal.front_K, cal.front_dist, cal.front_T)
    det = detect_cubes(obs["images"]["front"], cam, xy_bounds=((0.1, 0.4), (-0.65, 0.0)))
    for c in ("red", "green"):
        e = det[c]
        true = pr[f"{c}_pos"][:2]
        if e is None:
            print(seed, c, "MISS"); continue
        dyaw = (e.yaw - pr[f"{c}_yaw"] + math.pi/4) % (math.pi/2) - math.pi/4
        errs.append(np.linalg.norm(e.xy - true))
        print(seed, c, "true", true, "est", e.xy, "err mm %.2f" % (1000*errs[-1]), "yaw err deg %.2f" % math.degrees(dyaw))
    if seed == 50000:
        cv2.imwrite(os.path.join(os.path.dirname(__file__), "sim_front_50000.png"), obs["images"]["front"][..., ::-1])
        cv2.imwrite(os.path.join(os.path.dirname(__file__), "sim_rwrist_50000.png"), obs["images"]["right_wrist"][..., ::-1])
    # wrist camera pose check
    for arm in ("left", "right"):
        q = obs["state"][f"{arm}_arm"]
        T_mine = kin.fk_all(q[:5], cal.base_T[arm])["camera_link"] @ cal.wrist_T_link_cam
        T_sim = env.unwrapped.camera_params(f"{arm}_wrist")["T_world_cam"]
        if seed == 50000:
            print(arm, "wrist pos diff mm", 1000*(T_mine[:3,3]-T_sim[:3,3]), "rot diff deg",
                  math.degrees(np.arccos(np.clip((np.trace(T_mine[:3,:3].T@T_sim[:3,:3])-1)/2, -1, 1))))
print("front err mm: median %.2f max %.2f" % (1000*np.median(errs), 1000*np.max(errs)))
# grasp site vs my FK
q = obs["state"]["right_arm"]
_, Tg = kin.fk_tcp(q[:5], cal.base_T["right"])
print("grasp site sim", info["priv"]["right_ee_pos"], "mine", Tg[:3,:3]@np.array([0.006,0,-0.088])+Tg[:3,3])
