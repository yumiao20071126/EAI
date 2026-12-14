"""Roll out a checkpoint on given seeds, save a contact sheet (front + wrist every N steps) + phase/priv trace."""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, '/home/qhhu/yushi/proj')
import numpy as np, cv2
from so101sim import make_env, make_expert, PerturbConfig
from learn.policy import LearnedPolicy
if __name__ == "__main__":
    ckpt, cond, out = sys.argv[1], sys.argv[2], sys.argv[3]
    seeds = [int(s) for s in sys.argv[4].split(",")]
    os.makedirs(out, exist_ok=True)
    pol = LearnedPolicy(ckpt)
    env = make_env("lift", image_size=(96, 128), cameras=("front", "right_wrist"),
                   perturb=PerturbConfig.real() if cond == "real" else PerturbConfig.none())
    ex = make_expert("lift")
    for seed in seeds:
        obs, info = env.reset(seed=seed); pol.reset(); ex.reset(env)
        frames, trace = [], []
        for t in range(300):
            a = pol.step(obs)
            ex.act(env)  # just to read the expert's phase for logging
            pv = info["priv"]
            trace.append((t, ex.phase.get("right"), np.round(pv["red_pos"], 3).tolist(), np.round(pv["right_ee_pos"], 3).tolist(),
                          bool(pv["right_grasp_red"]), round(float(obs["state"]["right_arm"][5]), 2), round(float(a[11]), 2)))
            if t % 12 == 0:
                frames.append(np.concatenate([obs["images"]["front"], obs["images"]["right_wrist"]], 0))
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        sheet = np.concatenate(frames[:25], 1)
        cv2.imwrite(f"{out}/seed{seed}_{cond}.png", sheet[..., ::-1])
        phases = [p for _, p, *_ in trace]
        from collections import Counter
        print(seed, cond, "success", info["success"], "steps", t + 1, "phase counts", dict(Counter(phases)))
        for row in trace[::15]:
            print("   ", row)
