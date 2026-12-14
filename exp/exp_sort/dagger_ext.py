"""Continue DAgger from an existing checkpoint with an explicit list of aggregate data dirs (wrapper around learn/).

Same mechanics as learn.dagger (mixture rollouts with beta, expert relabelling of every visited state, aggregate,
warm-start retrain, closed-loop val on seeds 50000..), but:
  * the aggregate can include extra data dirs (e.g. additional DART demos) and the previous run's data dirs,
  * per-iteration rollout count / beta / step cap / jpeg quality / train threads are explicit,
  * iterations are numbered globally (iteration i uses training seeds seed_base + 1000*i + [0, n)).
Layout under out_dir: data/iter<i>, ckpt/iter<i>/ckpt_last.pt, dagger_log.json. Resumable like learn.dagger.

Example:
  python exp/exp_sort/dagger_ext.py --out-dir exp/exp_sort/cont --init-ckpt exp/exp_sort/main/ckpt/iter3/ckpt_last.pt \
     --base-dirs exp/exp_sort/main/data/iter0 ... --start-iter 4 --iterations 6
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/qhhu/yushi/proj")
from learn.collect import CollectConfig, collect  # noqa: E402
from learn.common import dir_size_mb, write_json  # noqa: E402
from learn.evaluate import EvalConfig, evaluate  # noqa: E402
from learn.train import TrainConfig, train_subprocess  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpt", required=True, help="student for the first new iteration / warm start")
    ap.add_argument("--base-dirs", nargs="+", required=True, help="existing aggregate data dirs")
    ap.add_argument("--start-iter", type=int, required=True)
    ap.add_argument("--iterations", type=int, required=True, help="last iteration (inclusive)")
    ap.add_argument("--rollouts", type=int, default=100)
    ap.add_argument("--beta0", type=float, default=0.5)
    ap.add_argument("--beta-decay", type=float, default=0.5)
    ap.add_argument("--beta-min", type=float, default=0.0)
    ap.add_argument("--seed-base", type=int, default=20000)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--val-frac", type=float, default=0.05, help="held-out episodes for the val-loss pass (0 = none)")
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--train-threads", type=int, default=8, help="torch threads when training on CPU")
    ap.add_argument("--train-threads-gpu", type=int, default=2, help="torch threads when a GPU will be used")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--val-episodes", type=int, default=100)
    ap.add_argument("--val-seed-start", type=int, default=50000)
    ap.add_argument("--results-name", default="exp_sort_val")
    ap.add_argument("--tag", default=None, help="method tag prefix in val records (default: out-dir name)")
    ap.add_argument("--train-seed", type=int, default=0)
    ap.add_argument("--analyze-episodes", type=int, default=0,
                    help="after val: run exp/exp_sort/analyze.py (privileged diagnostics) on this many val seeds")
    a = ap.parse_args()
    assert a.val_seed_start < 100000, "never validate on test seeds"
    assert a.seed_base + 1000 * a.iterations + a.rollouts <= 30000 and a.seed_base >= 20000, "own seed range only"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "dagger_log.json"
    log = json.load(open(log_path)) if log_path.exists() else []
    write_json(out / f"dagger_ext_config_{a.start_iter}_{a.iterations}.json", vars(a))
    tag = a.tag or out.name
    prev = a.init_ckpt
    own_prev = out / "ckpt" / f"iter{a.start_iter - 1}" / "ckpt_last.pt"
    if (own_prev.parent / "DONE").exists():   # resuming inside this out_dir: continue from its last finished iteration
        prev = str(own_prev)
    print(f"[dagger_ext] start iter {a.start_iter}, student/warm start = {prev}", flush=True)
    for i in range(a.start_iter, a.iterations + 1):
        rec = {"iter": i, "task": "sort", "student_ckpt": prev}
        t_it = time.time()
        beta = max(a.beta_min, a.beta0 * a.beta_decay ** (i - 1))
        ddir = out / "data" / f"iter{i}"
        t0 = time.time()
        summ = collect(CollectConfig(task="sort", out_dir=str(ddir), seed_start=a.seed_base + 1000 * i,
                                     num_episodes=a.rollouts, actor="mixture" if beta > 0 else "student", beta=beta,
                                     student_ckpt=prev, perturb="mix", image_size=(96, 128),
                                     num_workers=a.num_workers, jpeg_quality=a.jpeg_quality))
        rec["beta"] = beta
        rec["collect"] = {k: summ[k] for k in ("episodes", "successes", "success_rate", "frames", "mean_steps", "disk_mb")}
        rec["collect_time_s"] = time.time() - t0
        dirs = list(a.base_dirs) + [str(out / "data" / f"iter{j}") for j in range(0, i + 1)
                                    if (out / "data" / f"iter{j}").exists()]
        cdir = out / "ckpt" / f"iter{i}"
        t0 = time.time()
        if (cdir / "ckpt_last.pt").exists() and (cdir / "DONE").exists():
            rec["train"] = {"skipped": True}
        else:
            from learn.common import gpu_free_mb
            free = gpu_free_mb()
            gpu_ok = a.device != "cpu" and bool(free) and max(free.values()) >= 1700
            threads = a.train_threads_gpu if gpu_ok else a.train_threads
            print(f"[dagger_ext] iter {i}: GPU free {free} -> expect {'GPU' if gpu_ok else 'CPU'}, "
                  f"torch threads {threads}", flush=True)
            tcfg = TrainConfig(data_dirs=tuple(dirs), out_dir=str(cdir), epochs=1000, max_steps=a.max_steps,
                               init_ckpt=prev, lr=a.lr, warmup_steps=a.warmup_steps, num_threads=threads,
                               batch_size=a.batch_size, val_frac=a.val_frac,
                               device=a.device if gpu_ok else "cpu", seed=a.train_seed)
            tr = train_subprocess(tcfg)
            (cdir / "DONE").touch()
            rec["train"] = {"steps": tr["steps"], "final_val": tr["final_val"], "frames": tr["meta"]["frames"],
                            "episodes": tr["meta"]["episodes"], "device": tr["meta"].get("device"),
                            "data_dirs": dirs}
        rec["train_time_s"] = time.time() - t0
        prev = str(cdir / "ckpt_last.pt")
        t0 = time.time()
        rec["val"] = {}
        for cond in ("nominal", "real_perturb"):
            er = evaluate(EvalConfig(policy="learned", ckpt=prev, task="sort", condition=cond,
                                     seed_start=a.val_seed_start, num_episodes=a.val_episodes,
                                     num_workers=a.num_workers,
                                     name=None if a.results_name.lower() in ("", "none") else a.results_name,
                                     method=f"dagger_iter{i}:{tag}", notes=f"{tag} DAgger iter {i} validation (val seeds)"))
            rec["val"][cond] = {"success_rate": er["success_rate"], "successes": er["successes"],
                                "episodes": er["episodes"], "avg_steps_success": er["avg_steps_success"]}
        rec["eval_time_s"] = time.time() - t0
        if a.analyze_episodes > 0:
            import subprocess
            for cond in ("nominal", "real_perturb"):
                subprocess.run([sys.executable, "/home/qhhu/yushi/proj/exp/exp_sort/analyze.py", "online", "--ckpt", prev,
                                "--condition", cond, "--seed-start", str(a.val_seed_start),
                                "--num-episodes", str(a.analyze_episodes), "--workers", str(a.num_workers),
                                "--out", str(out / "analysis" / f"iter{i}")], check=False,
                               cwd="/home/qhhu/yushi/proj")
        rec["iter_time_s"] = time.time() - t_it
        rec["disk_mb"] = dir_size_mb(out)
        log = [r for r in log if r.get("iter") != i] + [rec]
        write_json(log_path, log)
        print(f"[dagger_ext] ===== iter {i} beta={beta:.3f} collect_succ={rec['collect']['success_rate']:.2f} "
              f"val={ {c: v['success_rate'] for c, v in rec['val'].items()} } time={rec['iter_time_s'] / 60:.1f}min "
              f"disk={rec['disk_mb']:.0f}MB", flush=True)


if __name__ == "__main__":
    main()
