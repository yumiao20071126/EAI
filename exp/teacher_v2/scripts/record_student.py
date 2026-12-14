"""Roll out a frozen round-1 student on VALIDATION seeds and record the executed actions (for offline replay with
render=False, where the expert labels / flip metrics are computed). Same episode semantics as learn.evaluate.

  $PY exp/teacher_v2/scripts/record_student.py --ckpt exp/exp_stack/main/ckpt/iter6/ckpt_last.pt --task stack \
      --condition real_perturb --seeds 50000 50060 --workers 4 --out exp/teacher_v2/rollouts/stack_iter6_real
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJ = Path("/home/qhhu/yushi/proj")
sys.path.insert(0, str(PROJ))

_W = {}


def _init(args):
    from learn.common import setup_env_vars
    setup_env_vars(1)
    _W["args"] = args


def _run(seed):
    try:
        from learn.common import get_sim, make_env_retry, make_perturb
        a = _W["args"]
        if "env" not in _W:
            from learn.policy import LearnedPolicy
            from learn.train import load_checkpoint
            mc = load_checkpoint(a["ckpt"])["model_cfg"]
            sim = get_sim("so101sim")
            _W["env"] = make_env_retry(sim, task=a["task"], image_size=tuple(mc["image_size"]),
                                       cameras=tuple(mc["cameras"]), perturb=make_perturb(sim, a["condition"]),
                                       max_steps=None)
            _W["pol"] = LearnedPolicy(a["ckpt"], device="cpu", num_threads=1, task=a["task"])
        env, pol = _W["env"], _W["pol"]
        obs, info = env.reset(seed=seed)
        pol.reset()
        acts, done, success = [], False, False
        while not done:
            seq = np.asarray(pol.get_action(obs), np.float32).reshape(-1, 12)
            for act in seq:
                obs, _, term, trunc, info = env.step(act)
                acts.append(act)
                success = success or bool(info.get("success", False))
                done = bool(term or trunc)
                if done:
                    break
        np.savez_compressed(Path(a["out"]) / f"ep_{seed}.npz", actions=np.stack(acts), success=success,
                            seed=seed, task=a["task"], condition=a["condition"], ckpt=a["ckpt"])
        return seed, success, len(acts)
    except Exception:
        return seed, None, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default="stack")
    ap.add_argument("--condition", default="real_perturb")
    ap.add_argument("--seeds", type=int, nargs=2, default=[50000, 50060])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert 50000 <= a.seeds[0] and a.seeds[1] <= 50200, "validation seeds only"
    Path(a.out).mkdir(parents=True, exist_ok=True)
    args = dict(ckpt=a.ckpt, task=a.task, condition=a.condition, out=a.out)
    t0 = time.time()
    seeds = list(range(*a.seeds))
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(args,)) as pool:
        res = list(pool.imap_unordered(_run, seeds))
    res.sort()
    ok = [r for r in res if r[1]]
    fail = [r for r in res if r[1] is False]
    err = [r for r in res if r[1] is None]
    print(f"{a.task} {a.condition} {len(ok)}/{len(res)} success; failed seeds {[r[0] for r in fail]}; "
          f"errors {len(err)}; {time.time() - t0:.0f}s")
    for r in err[:2]:
        print(r[2])


if __name__ == "__main__":
    main()
