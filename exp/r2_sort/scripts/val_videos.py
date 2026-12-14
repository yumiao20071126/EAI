"""Failure analysis on VALIDATION seeds (50000-50099 only; information only, no decisions).
Re-runs the failed val episodes of a frozen checkpoint with learn.evaluate's own episode function (same env/policy
setup, CPU, 1 torch thread per worker), checks that success/steps reproduce the recorded val record, records per-step
privileged cube state on the evaluator side (env.step wrapped on the instance; the policy never sees it), classifies
each failure, saves videos + contact sheets for the first --n-videos episodes.
  python exp/r2_sort/scripts/val_videos.py --ckpt exp/r2_sort/seed0/ckpt/iter6/ckpt_last.pt --method dagger_iter6:seed0 \
      --cond real_perturb --n-videos 3 --out exp/r2_sort/videos/seed0_iter6
"""
import argparse
import dataclasses
import glob
import json
import multiprocessing as mp
import os
import sys

PROJ = "/home/qhhu/yushi/proj"
sys.path.insert(0, PROJ)


def sheet(mp4, out_jpg, n_cols=3, n_rows=6):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(mp4)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return
    T = len(frames)
    k = n_cols * n_rows  # half of the tiles over the first 60 % of the episode, half over the last 40 %
    idx = list(np.linspace(0, int(0.6 * T), k // 2, endpoint=False).astype(int)) + \
        list(np.linspace(int(0.6 * T), T - 1, k - k // 2).astype(int))
    tiles = []
    for i in idx:
        f = frames[i].copy()
        cv2.putText(f, f"t={i}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(f)
    rows = [np.concatenate(tiles[r * n_cols:(r + 1) * n_cols], 1) for r in range(n_rows)]
    img = np.concatenate(rows, 0)
    s = min(1.0, 1800 / img.shape[1])
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    cv2.imwrite(out_jpg, img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def run_job(job):
    import numpy as np
    import learn.evaluate as LE
    from so101sim import layout as L
    LE._lazy_setup()
    env = LE._W["env"]
    tr = []
    if not hasattr(env, "_r2_orig_step"):
        env._r2_orig_step = env.step

        def step(a):
            out = env._r2_orig_step(a)
            p = out[4]["priv"]
            env._r2_trace.append((np.asarray(p["red_pos"], float), np.asarray(p["green_pos"], float),
                                  float(p["red_bottom_z"]), float(p["green_bottom_z"]),
                                  bool(p["right_grasp_red"]), bool(p["left_grasp_green"])))
            return out
        env.step = step
    env._r2_trace = tr
    r = LE.run_eval_episode(job)
    if not tr:
        return r

    def cube(i_pos, i_z, i_g, box):
        zs = np.array([t[i_z] for t in tr])
        g = np.array([t[i_g] for t in tr])
        fin = tr[-1][i_pos]
        lifted = bool(zs.max() > 0.02)
        if not lifted:
            st = "never_lifted"
        elif g[-20:].any() or zs[-1] > 0.01:
            st = "held_or_in_air_at_end"
        elif L.in_box(fin, box):
            st = "placed_in_box"
        else:
            st = "dropped_outside_box"
        return {"status": st, "max_bottom_z": float(zs.max()), "first_grasp_step": int(np.argmax(g)) if g.any() else None,
                "final_xy": [float(fin[0]), float(fin[1])]}
    r["red"] = cube(0, 2, 4, "right")
    r["green"] = cube(1, 3, 5, "left")
    return r


def main():
    from learn.evaluate import EvalConfig, _env_kwargs, _init
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--method", required=True)          # val record method name in results/r2_sort_val.json
    ap.add_argument("--cond", default="real_perturb")
    ap.add_argument("--n-videos", type=int, default=3)
    ap.add_argument("--max-eps", type=int, default=40)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)  # subset of the failed val seeds
    a = ap.parse_args()
    recs = [r for r in json.load(open(f"{PROJ}/results/r2_sort_val.json"))
            if r["method"] == a.method and r["condition"] == a.cond]
    rec = recs[-1]
    per = {e["seed"]: e for e in rec["per_episode"]}
    seeds = [s for s in sorted(per) if not per[s]["success"]][: a.max_eps]
    if a.seeds:
        seeds = [s for s in seeds if s in a.seeds]
    assert all(50000 <= s < 50100 for s in seeds), seeds
    os.makedirs(a.out, exist_ok=True)
    cfg = EvalConfig(policy="learned", ckpt=a.ckpt, task="sort", condition=a.cond, num_workers=a.workers)
    env_kw = _env_kwargs(cfg)
    jobs = [{"seed": s, **({"video": f"{a.out}/sort_{a.cond}_{s}"} if i < a.n_videos else {})}
            for i, s in enumerate(seeds)]
    res = []
    if jobs:
        with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), initializer=_init,
                                          initargs=(dataclasses.asdict(cfg), env_kw)) as pool:
            res = pool.map(run_job, jobs)
    n_same = 0
    for r in res:
        e = per[r["seed"]]
        same = (r["success"] == e["success"] and r["steps"] == e["steps"])
        n_same += same
        print(f"seed {r['seed']}: success {r['success']} steps {r['steps']} (val record {e['success']} {e['steps']}: "
              f"{'reproduced' if same else 'DIFFERENT'}) red={r.get('red', {}).get('status')} "
              f"green={r.get('green', {}).get('status')}", flush=True)
        for mp4 in glob.glob(f"{a.out}/sort_{a.cond}_{r['seed']}.*.mp4"):
            sheet(mp4, mp4.replace(".mp4", "_sheet.jpg"))
    from collections import Counter
    cnt = Counter((r.get("red", {}).get("status"), r.get("green", {}).get("status")) for r in res)
    summ = {"ckpt": a.ckpt, "method": a.method, "condition": a.cond, "val_record_successes": rec["successes"],
            "failed_seeds": seeds, "reproduced": n_same, "rerun": len(res),
            "taxonomy (red, green)": {f"{k[0]}|{k[1]}": v for k, v in cnt.most_common()}, "episodes": res}
    json.dump(summ, open(f"{a.out}/failures_{a.cond}{'_subset' if a.seeds else ''}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
