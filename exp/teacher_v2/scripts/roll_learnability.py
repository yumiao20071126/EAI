"""Offline learnability of the wrist-roll DIRECTION: does a student checkpoint predict the sign of its teacher's
wrist-roll step on HELD-OUT student-visited frames (frames collected by that checkpoint's own rollouts in the next
DAgger iteration, labelled by the same teacher; the checkpoint was not trained on them)?

For every frame with |label roll step| >= 0.05 rad (label step = expert_action - measured state, first action) of
the active arm(s): sign agreement of the student's first predicted action; also the fraction of near-zero
predictions (|pred step| < 0.01 rad).

  $PY exp/teacher_v2/scripts/roll_learnability.py --ckpt exp/teacher_v2/ab_stack_v1/ckpt/iter1/ckpt_last.pt \
      --data exp/teacher_v2/ab_stack_v1/data/iter2 --task stack
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/qhhu/yushi/proj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", default="stack")
    ap.add_argument("--thr", type=float, default=0.05)
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    from learn.common import decode_jpeg
    from learn.policy import LearnedPolicy
    pol = LearnedPolicy(a.ckpt, device="cpu", num_threads=a.threads, task=a.task)
    cams = pol.cameras
    roll_idx = [10] if a.task in ("lift", "stack") else [4, 10]
    agree, zero, n, phases = 0, 0, 0, {}
    labs, preds = [], []
    for p in sorted(glob.glob(os.path.join(a.data, "ep_*.npz"))):
        z = np.load(p, allow_pickle=True)
        st, ea = z["state"], z["expert_action"]
        offs = {c: z[f"jpg_{c}_off"] for c in cams}
        for t in range(len(st)):
            lab = ea[t, roll_idx] - st[t, roll_idx]
            if not np.any(np.abs(lab) >= a.thr):
                continue
            obs = {"images": {c: decode_jpeg(z[f"jpg_{c}"][offs[c][t]:offs[c][t + 1]]) for c in cams},
                   "state": {"left_arm": st[t, :6], "right_arm": st[t, 6:]}, "prompt": str(z["prompt"])}
            pol.reset()
            pr = pol.get_action(obs)[0][roll_idx] - st[t, roll_idx]
            for li, pi in zip(lab, pr):
                if abs(li) < a.thr:
                    continue
                n += 1
                agree += int(np.sign(li) == np.sign(pi))
                zero += int(abs(pi) < 0.01)
                labs.append(float(li))
                preds.append(float(pi))
            if n >= a.max_frames:
                break
        if n >= a.max_frames:
            break
    res = {"ckpt": a.ckpt, "data": a.data, "n_frames": n, "sign_agreement": agree / max(1, n),
           "near_zero_pred_frac": zero / max(1, n), "median_abs_pred": float(np.median(np.abs(preds))) if preds else None,
           "label_pos_frac": float(np.mean(np.array(labs) > 0)) if labs else None}
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
