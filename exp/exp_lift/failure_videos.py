"""Roll out a learned checkpoint on given (validation) seeds with exactly the learn.evaluate execution semantics
(get_action -> execute every returned action), and save per seed: an mp4 (front | right wrist, upscaled), a contact
sheet png and a text trace (expert phase label for diagnosis, cube / grasp-site positions, grasp flag, gripper).

usage: python exp/exp_lift/failure_videos.py CKPT CONDITION(nominal|real_perturb|hard_perturb) OUT_DIR SEEDS(comma list) [N_EXEC]
Only for validation seeds (50000-50199). Single process (1 env).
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
    setup_env_vars(2)
    from so101sim import PerturbConfig, make_env, make_expert
    from learn.policy import LearnedPolicy

    ckpt, cond, out = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",") if s]
    n_exec = int(sys.argv[5]) if len(sys.argv) > 5 else None
    assert all(50000 <= s < 50200 for s in seeds), "validation seeds only"
    os.makedirs(out, exist_ok=True)
    pol = LearnedPolicy(ckpt, n_exec=n_exec, num_threads=2)
    pert = {"real": PerturbConfig.real(), "real_perturb": PerturbConfig.real(), "hard": PerturbConfig.hard(),
            "hard_perturb": PerturbConfig.hard()}.get(cond, PerturbConfig.none())
    env = make_env("lift", image_size=tuple(pol.image_size), cameras=pol.cameras, perturb=pert)
    ex = make_expert("lift")
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        pol.reset()
        ex.reset(env)
        frames, trace, sheet = [], [], []
        steps, done, success = 0, False, False
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for a in seq:
                ex.act(env)  # only to read the expert's phase label (reactive expert, no side effects on env)
                pv = env.unwrapped.priv_state()
                trace.append((steps, ex.phase.get("right"), np.round(pv["red_pos"], 3).tolist(),
                              np.round(pv["right_ee_pos"], 3).tolist(), bool(pv["right_grasp_red"]),
                              round(float(obs["state"]["right_arm"][5]), 2), round(float(a[11]), 2)))
                tile = np.concatenate([obs["images"][c] for c in pol.cameras], 1)
                tile = cv2.resize(tile, (tile.shape[1] * 3, tile.shape[0] * 3), interpolation=cv2.INTER_NEAREST)
                cv2.putText(tile, f"t={steps} {ex.phase.get('right')}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 0), 1)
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
        with open(tag + ".txt", "w") as f:
            f.write(f"seed {seed} cond {cond} success {success} steps {steps}\n")
            f.write(f"phase counts {dict(Counter(p for _, p, *_ in trace))}\n")
            f.write("t phase red_pos right_ee_pos grasp gripper_state gripper_cmd\n")
            for row in trace:
                f.write(" ".join(map(str, row)) + "\n")
        print(seed, cond, "success", success, "steps", steps, "phases", dict(Counter(p for _, p, *_ in trace)), flush=True)
