"""Inspect collected data: per-dir stats and an image contact sheet of one episode.

  python -m learn.viz --data-dir exp/foo/data/iter0 [--episode 0] [--out preview.png]
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Optional

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learn.common import decode_jpeg


def load_episode_frames(path: str, cam: str) -> np.ndarray:
    with np.load(path) as z:
        if f"jpg_{cam}" in z:
            data, offs = z[f"jpg_{cam}"], z[f"jpg_{cam}_off"]
            return np.stack([decode_jpeg(data[offs[i]:offs[i + 1]]) for i in range(len(offs) - 1)])
        return z[f"img_{cam}"]


def contact_sheet(path: str, out_png: str, n_cols: int = 8):
    import cv2
    with np.load(path) as z:
        cams = [str(c) for c in z["cameras"]]
        T = int(z["steps"])
        info = {k: (z[k].item() if z[k].ndim == 0 else None) for k in ("success", "seed", "actor", "perturb", "steps")}
    ts = np.linspace(0, T - 1, n_cols).astype(int)
    rows = []
    for c in cams:
        fr = load_episode_frames(path, c)
        rows.append(np.concatenate([fr[t] for t in ts], 1))
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(out_png, sheet[..., ::-1])
    return info


@dataclasses.dataclass
class VizConfig:
    data_dir: str
    episode: int = 0
    out: Optional[str] = None


def main(cfg: VizConfig):
    eps = sorted(Path(cfg.data_dir).glob("ep_*.npz"))
    succ, steps, actors, perts, src = [], [], [], [], []
    for p in eps:
        with np.load(p) as z:
            succ.append(bool(z["success"]))
            steps.append(int(z["steps"]))
            actors.append(str(z["actor"]))
            perts.append(str(z["perturb"]))
            src.append(float(np.mean(z["src"])) if "src" in z else 0.0)
    print(f"{cfg.data_dir}: {len(eps)} episodes, success {np.mean(succ):.3f}, frames {np.sum(steps)}, "
          f"steps mean {np.mean(steps):.1f} min {np.min(steps)} max {np.max(steps)}, actors {set(actors)}, "
          f"perturb real frac {np.mean([p == 'real' for p in perts]):.2f}, student-acted frac {np.mean(src):.2f}")
    if eps:
        p = eps[min(cfg.episode, len(eps) - 1)]
        out = cfg.out or str(Path(cfg.data_dir) / f"preview_{p.stem}.png")
        info = contact_sheet(str(p), out)
        print(f"contact sheet of {p.name} {info} -> {out}")
        with np.load(p) as z:
            if "aux_keys" in z:
                print("aux keys:", list(z["aux_keys"]), "sizes:", list(z["aux_sizes"]) if "aux_sizes" in z else None)
            print("state[0]:", np.round(z["state"][0], 3))
            print("expert_action[0]:", np.round(z["expert_action"][0], 3))
            d = np.abs(z["expert_action"] - z["state"])
            print("mean |expert_action - state| per joint:", np.round(d.mean(0), 4))


if __name__ == "__main__":
    import tyro
    main(tyro.cli(VizConfig))
