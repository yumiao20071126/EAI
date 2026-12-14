"""Render one expert rollout per task (front distorted | left wrist | right wrist) to media/rollout_<task>.{mp4|gif}."""
import os
import sys

import cv2
import imageio
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("MUJOCO_GL", "egl")
from so101sim import PerturbConfig, make_env, make_expert  # noqa: E402

MEDIA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media")


def main(seed=7, size=(240, 320), cond="nominal"):
    for task in ("lift", "stack", "sort"):
        pert = PerturbConfig.real() if cond == "real" else PerturbConfig.none()
        env = make_env(task, image_size=size, perturb=pert)
        ex = make_expert(task)
        obs, info = env.reset(seed=seed)
        ex.reset(env)
        frames = []
        for t in range(env.max_steps):
            im = obs["images"]
            frame = np.concatenate([im["front"], im["left_wrist"], im["right_wrist"]], 1).copy()
            txt = f"{task} seed {seed} t={t} {','.join(f'{k}:{v}' for k, v in ex.phase.items())}"
            cv2.putText(frame, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            frames.append(frame)
            obs, r, term, trunc, info = env.step(ex.act(env))
            if term or trunc:
                break
        for _ in range(10):
            frames.append(frames[-1])
        tag = "" if cond == "nominal" else "_real"
        path = os.path.join(MEDIA, f"rollout_{task}{tag}.mp4")
        try:
            imageio.mimwrite(path, frames, fps=20, quality=6)
        except Exception:
            path = path.replace(".mp4", ".gif")
            imageio.mimwrite(path, frames[::2], duration=0.1)
        print(task, "success", info["success"], "steps", t + 1, "->", path)
        env.close()


if __name__ == "__main__":
    main(cond=sys.argv[1] if len(sys.argv) > 1 else "nominal")
