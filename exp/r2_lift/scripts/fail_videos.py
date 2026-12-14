"""Diagnose student episodes on VALIDATION seeds (50000-50199 only): roll out a checkpoint with exactly the learn.evaluate
semantics (get_action -> execute every returned action; CPU, 1 torch thread like the in-loop val), and save per seed an
mp4 (front | right wrist, 3x upscaled, expert phase overlay), a contact sheet png (every 10th step) and a text trace with
the expert phase label, cube / grasp-site positions, grasp flag, gripper, and the wrist-roll step commanded by the
student vs labelled by the (v1) expert (sign agreement diagnoses the grasp-yaw deadlock).

usage: python exp/r2_lift/scripts/fail_videos.py CKPT CONDITION(nominal|real_perturb) OUT_DIR SEEDS(comma list)
(adapted from exp/exp_lift/failure_videos.py; analysis only, writes nothing to results/)
"""
import os
import sys
from collections import Counter

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/qhhu/yushi/proj")
import cv2
import numpy as np

from learn.common import setup_env_vars

if __name__ == "__main__":
    setup_env_vars(1)
    from so101sim import PerturbConfig, make_env, make_expert
    from learn.policy import LearnedPolicy

    ckpt, cond, out = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",") if s]
    assert all(50000 <= s < 50200 for s in seeds), "validation seeds only"
    # hard_perturb is held out: only allowed for an explicit POST-HOC diagnosis of frozen, already-evaluated models
    assert cond in ("nominal", "real_perturb") or os.environ.get("POSTHOC_HARD") == "1", "hard_perturb is held out"
    os.makedirs(out, exist_ok=True)
    pol = LearnedPolicy(ckpt, device="cpu", num_threads=1, task="lift")
    pert = {"real_perturb": PerturbConfig.real(), "hard_perturb": PerturbConfig.hard()}.get(cond, PerturbConfig.none())
    env = make_env("lift", image_size=tuple(pol.image_size), cameras=pol.cameras, perturb=pert)
    ex = make_expert("lift")
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        pol.reset()
        ex.reset(env)
        frames, trace, sheet = [], [], []
        q_prev = None
        steps, done, success = 0, False, False
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for a in seq:
                ea = np.asarray(ex.act(env), np.float32)  # reactive expert: label only (never executed)
                pv = env.unwrapped.priv_state()
                s = np.asarray(obs["state"]["right_arm"], np.float32)
                ph = ex.phase.get("right")
                q_now = np.asarray(pv["q_true"], np.float64)[6:11]
                moved = float(np.degrees(np.abs(q_now - q_prev).max())) if steps > 0 else float("nan")
                q_prev = q_now
                trace.append((steps, ph, np.round(pv["red_pos"], 3).tolist(), round(float(pv["red_yaw"]), 3),
                              np.round(pv["right_ee_pos"], 3).tolist(), bool(pv["right_grasp_red"]),
                              round(float(s[5]), 2), round(float(a[11]), 2),
                              round(float(s[4]), 3), round(float(a[10] - s[4]), 4), round(float(ea[10] - s[4]), 4),
                              round(float(np.degrees(np.abs(a[6:11] - s[0:5]).max())), 2), round(moved, 3)))
                tile = np.concatenate([obs["images"][c] for c in pol.cameras], 1)
                tile = cv2.resize(tile, (tile.shape[1] * 3, tile.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
                cv2.putText(tile, f"t={steps} {ph} roll st {a[10]-s[4]:+.3f} ex {ea[10]-s[4]:+.3f}", (5, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
                frames.append(tile)
                if steps % 10 == 0:
                    sheet.append(np.concatenate([obs["images"][c] for c in pol.cameras], 0))
                obs, _, term, trunc, info = env.step(a)
                steps += 1
                success = success or bool(info.get("success", False))
                done = bool(term or trunc)
                if done:
                    break
        tag = f"{out}/seed{seed}_{cond}_{'ok' if success else 'fail'}"
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(tag + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
        for f in frames:
            vw.write(np.ascontiguousarray(f[..., ::-1]))
        vw.release()
        rows = [np.concatenate(sheet[i:i + 15], 1) for i in range(0, len(sheet), 15)]
        wmax = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
        cv2.imwrite(tag + ".png", np.concatenate(rows, 0)[..., ::-1])
        big = [(row[0], row[9], row[10]) for row in trace if abs(row[10]) >= 0.05]
        agree = float(np.mean([np.sign(st) == np.sign(exd) for _, st, exd in big])) if big else float("nan")
        small = float(np.mean([abs(st) < 0.01 for _, st, exd in big])) if big else float("nan")
        with open(tag + ".txt", "w") as f:
            f.write(f"seed {seed} cond {cond} success {success} steps {steps}\n")
            f.write(f"phase counts {dict(Counter(p for _, p, *_ in trace))}\n")
            f.write(f"steps with expert roll step >= 0.05 rad: {len(big)}; student sign agreement {agree:.2f}; "
                    f"student |roll step| < 0.01 on {small:.2f} of them\n")
            f.write("t phase red_pos red_yaw right_ee_pos grasp gripper_state gripper_cmd roll_state "
                    "student_roll_step expert_roll_step max_student_arm_cmd_minus_measured_deg max_true_arm_motion_deg\n")
            for row in trace:
                f.write(" ".join(map(str, row)) + "\n")
        print(seed, cond, "success", success, "steps", steps, "phases", dict(Counter(p for _, p, *_ in trace)),
              f"| expert-roll>=0.05 steps {len(big)} sign-agree {agree:.2f} student~0 {small:.2f}", flush=True)
