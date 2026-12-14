#!/usr/bin/env python3
"""Render the camera views used in Figure 1 from the simulator (run once proj/so101sim is usable).

  MUJOCO_GL=egl /home/qhhu/yushi/proj/.venv/bin/python /home/qhhu/yushi/proj/report/capture_views.py

Writes into report/assets/ (paths referenced by content.json -> figure.images):
  sim_front.png            front camera (real intrinsics + distortion), nominal, task --front-task
  sim_front_perturbed.png  same view with PerturbConfig.real() sampled from --perturb-seed
  sim_wrist_right.png      right wrist camera after the privileged expert ran --approach-steps steps
Seeds come from the training range [0, 50000); test seeds 100000-100099 are refused.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def save_rgb(img, path: Path):
    from PIL import Image
    import numpy as np
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr[..., :3]).save(path)
    print(f"wrote {path} {arr.shape}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front-task", default="sort", help="task whose initial scene is shown (sort: both cubes)")
    ap.add_argument("--wrist-task", default="lift", help="task for the right-wrist view")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--perturb-seed", type=int, default=11)
    ap.add_argument("--approach-steps", type=int, default=10)
    ap.add_argument("--out-dir", default=str(HERE / "assets"))
    a = ap.parse_args(argv)
    for s in (a.seed, a.perturb_seed):
        if not 0 <= s < 50000:
            sys.exit(f"seed {s} is outside the training range [0, 50000); refusing (test seeds must stay unseen)")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    from so101sim import PerturbConfig, make_env, make_expert

    cams = ("front", "left_wrist", "right_wrist")
    env = make_env(task=a.front_task, image_size=None, cameras=cams, distort_front=True, perturb=PerturbConfig.none())
    obs, _ = env.reset(seed=a.seed)
    save_rgb(obs["images"]["front"], out / "sim_front.png")
    env.close()

    env = make_env(task=a.front_task, image_size=None, cameras=cams, distort_front=True, perturb=PerturbConfig.real())
    obs, _ = env.reset(seed=a.perturb_seed)
    save_rgb(obs["images"]["front"], out / "sim_front_perturbed.png")
    env.close()

    env = make_env(task=a.wrist_task, image_size=None, cameras=cams, distort_front=True, perturb=PerturbConfig.none())
    obs, _ = env.reset(seed=a.seed)
    expert = make_expert(a.wrist_task)
    expert.reset(env)
    for _ in range(a.approach_steps):
        obs, _, term, trunc, _ = env.step(expert.act(env))
        if term or trunc:
            break
    save_rgb(obs["images"]["right_wrist"], out / "sim_wrist_right.png")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
