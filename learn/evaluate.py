"""Closed-loop evaluation of any policy with the course dummy_eval semantics (policy.get_action(obs) -> [h,12],
all h actions are executed, episode ends on terminated/truncated).

Policies:
  --policy learned --ckpt path/to/ckpt.pt            (learn.policy.LearnedPolicy)
  --policy expert                                     (privileged expert; upper bound)
  --policy some.module:factory --policy-kwargs '{"a": 1}'
        factory(**kwargs, task=task) -> object with reset() and get_action(obs); optional bind_env(env)
        (called with the env before every reset, for controllers that need e.g. camera_params).

Writes a SPEC-schema record to proj/results/<name>.json (appends to a list if the file exists), optional mp4s.
Example:
  python -m learn.evaluate --policy learned --ckpt exp/foo/ckpt/bc0/ckpt_last.pt --task lift \
      --condition nominal --seed-start 50000 --num-episodes 20 --name foo_lift_val
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learn.common import (ALL_CAMERAS, CONDITIONS, RESULTS_DIR, get_sim, make_env_retry, make_perturb, setup_env_vars,
                          write_json)


@dataclasses.dataclass
class EvalConfig:
    policy: str = "learned"                 # learned | expert | module.path:factory
    ckpt: Optional[str] = None
    policy_kwargs: str = "{}"               # JSON kwargs for a factory policy
    expert_variant: str = "v1"              # --policy expert only: v1 (default, round-1 teacher) | v2
    task: str = "lift"
    condition: Literal["nominal", "real_perturb", "hard_perturb", "hard"] = "nominal"   # hard = eval-only stress test
    seed_start: int = 50000
    num_episodes: int = 20
    num_workers: int = 8
    # env observation config: by default a learned policy gets images at its training resolution (fast).
    env_image_size: Optional[Tuple[int, int]] = None
    full_res: bool = False                  # force 480x640 env images (policy resizes internally)
    cameras: Optional[Tuple[str, ...]] = None
    max_steps: Optional[int] = None
    # learned-policy execution
    n_exec: Optional[int] = None
    temporal_ensemble: Optional[bool] = None
    te_m: float = 0.1
    te_window: Optional[int] = None
    device: str = "cpu"
    # outputs
    name: Optional[str] = None              # -> proj/results/<name>.json
    out_json: Optional[str] = None          # alternative explicit output path
    method: Optional[str] = None
    notes: str = ""
    append: bool = True
    video_dir: Optional[str] = None
    num_videos: int = 0
    backend: str = "so101sim"
    verbose: bool = True


class ExpertPolicy:
    """Privileged expert behind the course policy interface (needs bind_env)."""

    def __init__(self, task: str, backend: str = "so101sim", variant: str = "v1"):
        sim = get_sim(backend)
        self.expert = sim.make_expert(task) if variant == "v1" else sim.make_expert(task, variant=variant)
        self.env = None

    def bind_env(self, env):
        self.env = env

    def reset(self, **kw):
        self.expert.reset(self.env)

    def get_action(self, obs):
        return np.asarray(self.expert.act(self.env), np.float32)[None]


def make_policy(cfg: EvalConfig, num_threads: int = 1):
    if cfg.policy == "learned":
        from learn.policy import LearnedPolicy
        return LearnedPolicy(cfg.ckpt, device=cfg.device, n_exec=cfg.n_exec, temporal_ensemble=cfg.temporal_ensemble,
                             te_m=cfg.te_m, te_window=cfg.te_window, num_threads=num_threads, task=cfg.task)
    if cfg.policy == "expert":
        return ExpertPolicy(cfg.task, cfg.backend, cfg.expert_variant)
    mod, _, attr = cfg.policy.partition(":")
    from learn.common import PROJ
    if str(PROJ) not in sys.path:
        sys.path.insert(0, str(PROJ))
    fn = getattr(importlib.import_module(mod), attr or "make_policy")
    kw = json.loads(cfg.policy_kwargs or "{}")
    try:
        return fn(task=cfg.task, **kw)
    except TypeError:
        return fn(**kw)


def _env_kwargs(cfg: EvalConfig) -> Dict:
    image_size = cfg.env_image_size
    cams = cfg.cameras
    if cfg.policy == "learned" and cfg.ckpt:
        from learn.train import load_checkpoint
        mc = load_checkpoint(cfg.ckpt)["model_cfg"]
        if image_size is None and not cfg.full_res:
            image_size = tuple(mc["image_size"])
        if cams is None:
            cams = tuple(mc["cameras"])
    if cfg.full_res:
        image_size = None
    return dict(task=cfg.task, image_size=image_size, cameras=tuple(cams) if cams else ALL_CAMERAS,
                max_steps=cfg.max_steps)


_W: Dict = {}


def _init(cfg_dict: Dict, env_kw: Dict, worker: bool = True):
    """Pool initializer: must never raise (a failing initializer makes Pool respawn workers forever)."""
    if worker:
        setup_env_vars(1)
    _W.clear()
    _W["cfg"] = EvalConfig(**cfg_dict)
    _W["env_kw"] = env_kw


def _lazy_setup():
    """Create env + policy on first use inside a job (errors become per-episode error results)."""
    cfg = _W["cfg"]
    if "env" not in _W:
        sim = get_sim(cfg.backend)
        kw = _W["env_kw"]
        _W["env"] = make_env_retry(sim, task=kw["task"], image_size=kw["image_size"], cameras=kw["cameras"],
                                   perturb=make_perturb(sim, cfg.condition), max_steps=kw["max_steps"])
    if "policy" not in _W:
        _W["policy"] = make_policy(cfg, 1)


def _tile(obs) -> np.ndarray:
    import cv2
    ims = [obs["images"][k] for k in sorted(obs["images"].keys())]
    h = max(i.shape[0] for i in ims)
    ims = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) if i.shape[0] != h else i for i in ims]
    t = np.concatenate(ims, 1)
    if t.shape[0] < 240:
        s = int(np.ceil(240 / t.shape[0]))
        t = cv2.resize(t, (t.shape[1] * s, t.shape[0] * s), interpolation=cv2.INTER_NEAREST)
    return t


def _write_video(frames: List[np.ndarray], path: str, fps: int = 20):
    import cv2
    if not frames:
        return
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(np.ascontiguousarray(f[..., ::-1]))
    vw.release()


def run_eval_episode(job: Dict) -> Dict:
    seed = job["seed"]
    t0 = time.time()
    try:
        _lazy_setup()
    except Exception:
        return {"seed": seed, "success": False, "steps": -1, "infra_error": True, "error": traceback.format_exc(),
                "time": time.time() - t0}
    env, policy, cfg = _W["env"], _W["policy"], _W["cfg"]
    try:
        obs, info = env.reset(seed=seed)
        if hasattr(policy, "bind_env"):
            policy.bind_env(env)
        policy.reset()
        prompt = obs.get("prompt", cfg.task)
        frames = [_tile(obs)] if job.get("video") else None
        steps, success, done, n_queries = 0, False, False, 0
        while not done:
            obs["prompt"] = obs.get("prompt", prompt)
            seq = np.asarray(policy.get_action(obs), np.float32).reshape(-1, 12)
            n_queries += 1
            for a in seq:
                obs, _, term, trunc, info = env.step(a)
                steps += 1
                success = success or bool(info.get("success", False))
                if frames is not None:
                    frames.append(_tile(obs))
                done = bool(term or trunc)
                if done:
                    break
        if frames is not None:
            _write_video(frames, str(Path(job["video"]).with_suffix(f".{'ok' if success else 'fail'}.mp4")))
        return {"seed": seed, "success": success, "steps": steps, "queries": n_queries, "time": time.time() - t0}
    except Exception:
        return {"seed": seed, "success": False, "steps": -1, "error": traceback.format_exc(), "time": time.time() - t0}


def evaluate(cfg: EvalConfig) -> Dict:
    t0 = time.time()
    make_perturb(get_sim(cfg.backend), cfg.condition)  # fail fast (e.g. hard_perturb before HARD_READY), no results written
    env_kw = _env_kwargs(cfg)
    seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.num_episodes))
    jobs = []
    for i, s in enumerate(seeds):
        j = {"seed": s}
        if cfg.video_dir and i < cfg.num_videos:
            Path(cfg.video_dir).mkdir(parents=True, exist_ok=True)
            j["video"] = str(Path(cfg.video_dir) / f"{cfg.task}_{cfg.condition}_{s}")
        jobs.append(j)
    cfg_dict = dataclasses.asdict(cfg)
    nw = max(1, min(cfg.num_workers, len(jobs), 8))
    if cfg.verbose:
        print(f"[eval] {cfg.policy} {cfg.ckpt or ''} task={cfg.task} cond={cfg.condition} seeds {seeds[0]}..{seeds[-1]} "
              f"workers={nw} env={env_kw}", flush=True)
    res: List[Dict] = []
    if nw == 1:
        _init(cfg_dict, env_kw, worker=False)
        it = map(run_eval_episode, jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(nw, initializer=_init, initargs=(cfg_dict, env_kw))
        it = pool.imap_unordered(run_eval_episode, jobs)
    try:
        for r in it:
            res.append(r)
            if "error" in r:
                print(f"[eval] seed {r['seed']} ERROR:\n{r['error']}", flush=True)
            if cfg.verbose and (len(res) % max(1, len(jobs) // 5) == 0 or len(res) == len(jobs)):
                print(f"[eval] {len(res)}/{len(jobs)} success so far {np.mean([x['success'] for x in res]):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    for rnd in range(2):  # re-run episodes that failed for infrastructure reasons (env/GL creation)
        redo = [r["seed"] for r in res if r.get("infra_error")]
        if not redo:
            break
        print(f"[eval] re-running {len(redo)} episodes with infrastructure errors (round {rnd + 1})", flush=True)
        _init(cfg_dict, env_kw, worker=False)
        res = [r for r in res if not r.get("infra_error")] + [run_eval_episode(j) for j in jobs if j["seed"] in redo]
    res.sort(key=lambda r: r["seed"])
    n_err = sum("error" in r for r in res)
    succ = [r for r in res if r["success"]]
    method = cfg.method or (f"learned:{Path(cfg.ckpt).parent.name}" if cfg.policy == "learned" else cfg.policy)
    train_info = {}
    if cfg.policy == "learned":
        from learn.train import load_checkpoint
        ck = load_checkpoint(cfg.ckpt)
        train_info = {"ckpt": str(cfg.ckpt), "meta": ck.get("meta", {}), "epoch": ck.get("epoch"),
                      "n_exec": cfg.n_exec, "temporal_ensemble": cfg.temporal_ensemble}
    rec = {"method": method, "task": cfg.task, "condition": CONDITIONS[cfg.condition],
           "seeds": [seeds[0], seeds[-1]], "episodes": len(res), "successes": len(succ),
           "success_rate": len(succ) / max(1, len(res)),
           "avg_steps_success": float(np.mean([r["steps"] for r in succ])) if succ else None,
           "train_info": train_info, "notes": cfg.notes + (f" [{n_err} episodes errored]" if n_err else ""),
           "eval_config": {k: v for k, v in cfg_dict.items() if k not in ("verbose",)}, "env": env_kw,
           "wall_time_s": time.time() - t0,
           "per_episode": [{"seed": r["seed"], "success": r["success"], "steps": r["steps"]} for r in res]}
    out_path = Path(cfg.out_json) if cfg.out_json else (RESULTS_DIR / f"{cfg.name}.json" if cfg.name else None)
    if out_path is not None:
        recs = []
        if cfg.append and out_path.exists():
            try:
                old = json.load(open(out_path))
                recs = old if isinstance(old, list) else [old]
            except Exception:
                recs = []
        write_json(out_path, recs + [rec] if recs else rec)
    if cfg.verbose:
        print(f"[eval] {method} {cfg.task}/{rec['condition']}: {len(succ)}/{len(res)} = {rec['success_rate']:.3f} "
              f"avg_steps_success={rec['avg_steps_success']} wall={time.time() - t0:.0f}s"
              + (f" -> {out_path}" if out_path else ""), flush=True)
    return rec


if __name__ == "__main__":
    import tyro
    evaluate(tyro.cli(EvalConfig))
