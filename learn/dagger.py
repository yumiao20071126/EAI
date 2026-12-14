"""DAgger with a privileged reactive expert and an RGB student.

iter 0: collect n_demos expert(+DART) demos -> train student from scratch -> val eval
iter i: roll out student with beta_i mixing (beta_i = beta0 * beta_decay**(i-1)), label every visited state with the
        expert action, aggregate all data, retrain (warm start from previous iteration) -> val eval
Layout under out_dir:  data/iter<i>/ep_*.npz, ckpt/iter<i>/ckpt_last.pt, dagger_log.json
Resumable: re-running skips existing episodes / finished trainings (if ckpt exists).

Example:
  python -m learn.dagger --task lift --out-dir proj/exp/dagger_lift --n-demos 100 --iterations 4 --rollouts-per-iter 50
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learn.collect import CollectConfig, collect
from learn.common import dir_size_mb, write_json
from learn.evaluate import EvalConfig, evaluate
from learn.provenance import cached_training, collection_key, finish_training, guard
from learn.train import TrainConfig, train, train_subprocess


@dataclasses.dataclass
class DaggerConfig:
    task: str = "lift"
    out_dir: str = "dagger_run"
    backend: str = "so101sim"
    num_workers: int = 8
    # ---- iteration-0 demonstrations
    n_demos: int = 100
    demo_actor: Literal["expert", "dart"] = "dart"
    expert_variant: str = "v1"                             # teacher for demos AND relabeling: v1 (default) | v2
    demo_seed_start: int = 0
    noise_std: float = 0.02
    noise_corr: float = 0.0
    noise_scale_range: Tuple[float, float] = (0.5, 1.5)
    perturb: Literal["none", "real", "mix"] = "mix"       # domain randomization for all collected data
    image_size: Tuple[int, int] = (96, 128)
    render_full_res: bool = False                          # collect: render 480x640 then INTER_AREA to image_size
    jpeg_quality: int = 90                                 # storage quality (lower -> less disk, e.g. 80 for sort)
    eval_full_res: bool = False                            # val: feed 480x640 obs (policy resizes internally)
    cameras: Optional[Tuple[str, ...]] = None
    # ---- DAgger iterations
    iterations: int = 4                                    # number of DAgger iterations after iteration 0
    rollouts_per_iter: int = 50
    beta0: float = 0.5
    beta_decay: float = 0.5
    noise_in_mixture: bool = False
    dagger_seed_base: int = 10000                          # iter i uses seeds dagger_seed_base + 1000*i + [0, n)
    student_n_exec: Optional[int] = None
    student_temporal_ensemble: Optional[bool] = None
    # ---- training
    train: TrainConfig = dataclasses.field(default_factory=lambda: TrainConfig(epochs=20))
    epochs_per_iter: int = 8                               # epochs over the aggregate for iterations >= 1
    iter_max_steps: Optional[int] = None                   # cap optimizer steps per iteration >= 1 (bounded cost)
    warm_start: bool = True
    train_in_subprocess: bool = True                       # release GPU memory after each training
    # ---- validation (seeds 50000+; never the test seeds)
    val_seed_start: int = 50000
    val_episodes: int = 20
    val_conditions: Tuple[str, ...] = ("nominal", "real_perturb")
    results_name: Optional[str] = None                     # also append val records to proj/results/<name>.json
    start_iter: int = 0
    stop_iter: Optional[int] = None                        # run iterations start_iter..stop_iter (inclusive)


def _ckpt_dir(cfg, i):
    return Path(cfg.out_dir) / "ckpt" / f"iter{i}"


def _data_dir(cfg, i):
    return Path(cfg.out_dir) / "data" / f"iter{i}"


def run_dagger(cfg: DaggerConfig) -> List[Dict]:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "dagger_log.json"
    import json
    log: List[Dict] = json.load(open(log_path)) if log_path.exists() else []
    last = cfg.iterations if cfg.stop_iter is None else min(cfg.iterations, cfg.stop_iter)
    for i in range(cfg.start_iter, last + 1):
        rec: Dict = {"iter": i, "task": cfg.task}
        if cfg.expert_variant != "v1":
            rec["expert_variant"] = cfg.expert_variant
        t_it = time.time()
        # ---------------------------------------------------------------- collect
        t0 = time.time()
        if i == 0:
            ccfg = CollectConfig(task=cfg.task, out_dir=str(_data_dir(cfg, 0)), seed_start=cfg.demo_seed_start,
                                 num_episodes=cfg.n_demos, actor=cfg.demo_actor, noise_std=cfg.noise_std,
                                 noise_corr=cfg.noise_corr, noise_scale_range=cfg.noise_scale_range, perturb=cfg.perturb,
                                 image_size=cfg.image_size, cameras=cfg.cameras, backend=cfg.backend,
                                 num_workers=cfg.num_workers, render_full_res=cfg.render_full_res, jpeg_quality=cfg.jpeg_quality,
                                 expert_variant=cfg.expert_variant)
            rec["beta"] = 1.0
        else:
            beta = cfg.beta0 * cfg.beta_decay ** (i - 1)
            prev = _ckpt_dir(cfg, i - 1) / "ckpt_last.pt"
            ccfg = CollectConfig(task=cfg.task, out_dir=str(_data_dir(cfg, i)),
                                 seed_start=cfg.dagger_seed_base + 1000 * i, num_episodes=cfg.rollouts_per_iter,
                                 actor="mixture" if beta > 0 else "student", beta=beta, student_ckpt=str(prev),
                                 noise_std=cfg.noise_std, noise_corr=cfg.noise_corr, noise_scale_range=cfg.noise_scale_range,
                                 noise_in_mixture=cfg.noise_in_mixture, perturb=cfg.perturb, image_size=cfg.image_size,
                                 cameras=cfg.cameras, backend=cfg.backend, num_workers=cfg.num_workers,
                                 render_full_res=cfg.render_full_res, jpeg_quality=cfg.jpeg_quality, student_n_exec=cfg.student_n_exec, student_temporal_ensemble=cfg.student_temporal_ensemble,
                                 expert_variant=cfg.expert_variant)
            rec["beta"] = beta
        guard(_data_dir(cfg, i), collection_key(ccfg))
        summ = collect(ccfg)
        if summ["errors"] or summ["episodes"] != ccfg.num_episodes:
            raise RuntimeError(f"Incomplete collection at iteration {i}")
        rec["collect"] = {k: summ[k] for k in ("episodes", "successes", "success_rate", "frames", "mean_steps", "disk_mb")}
        rec["collect_time_s"] = time.time() - t0
        # ---------------------------------------------------------------- train
        t0 = time.time()
        dirs = tuple(str(_data_dir(cfg, j)) for j in range(i + 1) if _data_dir(cfg, j).exists())
        cdir = _ckpt_dir(cfg, i)
        tcfg = dataclasses.replace(cfg.train, data_dirs=dirs, out_dir=str(cdir))
        if i > 0:
            tcfg = dataclasses.replace(tcfg, epochs=cfg.epochs_per_iter, max_steps=cfg.iter_max_steps,
                                      init_ckpt=str(_ckpt_dir(cfg, i - 1) / "ckpt_last.pt") if cfg.warm_start else None)
        tr = cached_training(tcfg)
        if tr is None:
            tr = train_subprocess(tcfg) if cfg.train_in_subprocess else train(tcfg)
            finish_training(tcfg, tr)
            (cdir / "DONE").touch()
        rec["train"] = {"steps": tr["steps"], "final_val": tr["final_val"], "frames": tr["meta"]["frames"],
                        "episodes": tr["meta"]["episodes"]}
        write_json(out / "dagger_config.json", dataclasses.asdict(cfg))
        rec["train_time_s"] = time.time() - t0
        # ---------------------------------------------------------------- validate
        t0 = time.time()
        rec["val"] = {}
        for cond in cfg.val_conditions:
            er = evaluate(EvalConfig(policy="learned", ckpt=str(cdir / "ckpt_last.pt"), task=cfg.task, condition=cond,
                                     seed_start=cfg.val_seed_start, num_episodes=cfg.val_episodes,
                                     num_workers=cfg.num_workers, backend=cfg.backend, name=cfg.results_name,
                                     full_res=cfg.eval_full_res,
                                     n_exec=cfg.student_n_exec, temporal_ensemble=cfg.student_temporal_ensemble,
                                     method=f"dagger_iter{i}:{Path(cfg.out_dir).name}",
                                     notes=f"DAgger iter {i} validation (val seeds)"))
            rec["val"][cond] = {"success_rate": er["success_rate"], "successes": er["successes"],
                                "episodes": er["episodes"], "avg_steps_success": er["avg_steps_success"]}
        rec["eval_time_s"] = time.time() - t0
        rec["iter_time_s"] = time.time() - t_it
        rec["disk_mb"] = dir_size_mb(out)
        log = [r for r in log if r.get("iter") != i] + [rec]
        write_json(log_path, log)
        print(f"[dagger] ===== iter {i} beta={rec['beta']:.3f} collect_succ={rec['collect']['success_rate']:.2f} "
              f"val={ {c: v['success_rate'] for c, v in rec['val'].items()} } time={rec['iter_time_s'] / 60:.1f}min "
              f"disk={rec['disk_mb']:.0f}MB", flush=True)
    return log


if __name__ == "__main__":
    import tyro
    run_dagger(tyro.cli(DaggerConfig))
