"""Parallel, expert-labelled rollout collection.

Actors (every step is labelled with the CLEAN privileged-expert action):
  expert   - execute the expert action
  dart     - execute expert action + temporally-correlated Gaussian noise (DART); label = clean expert action
  student  - execute the learned policy (checkpoint) action
  mixture  - per step: with prob beta execute the expert action (+ optional DART noise), else the student's

One compressed npz per episode: <out_dir>/ep_<seed>.npz with
  jpg_<cam>, jpg_<cam>_off : JPEG bytes + offsets (or img_<cam> uint8[T,H,W,3] if img_format=raw)
  state float32[T,12], expert_action float32[T,12], action float32[T,12] (executed), src uint8[T] (1 = student acted)
  aux float32[T,A] + aux_keys (flattened info['priv']), success, success_step, steps, seed, task, prompt, perturb, actor...

Example:
  python -m learn.collect --task lift --out-dir proj/exp/foo/data/demo --actor dart --num-episodes 100 --perturb mix
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learn.common import (ARM_MASK, DEFAULT_CAMERAS, dir_size_mb, flatten_priv, get_sim, make_env_retry, make_perturb, obs_state,
                          pack_jpegs, perturb_name_for_seed, resize_image, setup_env_vars, write_json)


@dataclasses.dataclass
class CollectConfig:
    task: str = "lift"
    out_dir: str = "data"
    seed_start: int = 0
    num_episodes: int = 100
    actor: Literal["expert", "dart", "student", "mixture"] = "dart"
    expert_variant: str = "v1"            # privileged teacher: v1 (round-1, default) | v2 (so101sim ExpertV2)
    # DART noise (applied to executed ARM joint targets; label stays clean)
    noise_std: float = 0.02               # rad, stationary std (0.02 keeps ~98% expert success on lift;
                                          # 0.04 drops it to ~25%: this expert integrates executed noise)
    noise_corr: float = 0.0               # AR(1) coefficient per 20 Hz step (0 = white noise)
    noise_scale_range: Tuple[float, float] = (0.5, 1.5)  # per-episode multiplier ~ U(range)
    noise_gripper_std: float = 0.0        # rad, white noise on gripper targets
    noise_in_mixture: bool = False        # add DART noise to expert steps in 'mixture'
    # student / mixture
    student_ckpt: Optional[str] = None
    beta: float = 0.5                     # P(execute expert action) per step for 'mixture'
    student_n_exec: Optional[int] = None  # None -> ckpt default
    student_temporal_ensemble: Optional[bool] = None
    # env
    perturb: Literal["none", "real", "mix"] = "mix"
    image_size: Tuple[int, int] = (96, 128)     # stored image size
    render_full_res: bool = False               # env renders 480x640, stored via cv2.INTER_AREA (matches the
                                                # LearnedPolicy full-res input path exactly; slower)
    cameras: Optional[Tuple[str, ...]] = None   # None -> task default (lift/stack: front+right_wrist; sort: all)
    max_steps: Optional[int] = None
    backend: str = "so101sim"             # or "mock"
    reset_bank: Optional[str] = None      # explicit opt-in for cluster.calibrated
    # storage
    img_format: Literal["jpg", "raw"] = "jpg"
    jpeg_quality: int = 90
    store_aux: bool = True
    overwrite: bool = False
    num_workers: int = 8
    stop_after_success_steps: int = 0     # keep recording N extra steps after success (if env does not terminate)
    verbose: bool = True


# ----------------------------------------------------------------------------- worker side
_W: Dict = {}


def _init_worker(backend: str, task: str, image_size, cameras, max_steps, worker: bool = True,
                 expert_variant: str = "v1", reset_bank=None):
    if worker:
        setup_env_vars(1)
    _W.clear()
    _W.update(backend=backend, task=task, image_size=tuple(image_size) if image_size else None,
              cameras=tuple(cameras), max_steps=max_steps, envs={}, students={}, expert=None,
              expert_variant=expert_variant, reset_bank=reset_bank)


def _get_env(perturb_name: str):
    envs = _W["envs"]
    if perturb_name not in envs:
        sim = get_sim(_W["backend"])
        options = {"reset_bank": _W["reset_bank"]} if _W["reset_bank"] else {}
        envs[perturb_name] = make_env_retry(sim, task=_W["task"], image_size=_W["image_size"], cameras=_W["cameras"],
                                            perturb=make_perturb(sim, perturb_name), max_steps=_W["max_steps"], **options)
    return envs[perturb_name]


def _get_expert():
    if _W["expert"] is None:
        variant = _W.get("expert_variant", "v1")
        sim = get_sim(_W["backend"])
        _W["expert"] = sim.make_expert(_W["task"]) if variant == "v1" else sim.make_expert(_W["task"], variant=variant)
    return _W["expert"]


def _get_student(ckpt: str, n_exec, temporal_ensemble):
    key = (ckpt, n_exec, temporal_ensemble)
    if key not in _W["students"]:
        from learn.policy import LearnedPolicy
        _W["students"][key] = LearnedPolicy(ckpt, device="cpu", n_exec=n_exec, temporal_ensemble=temporal_ensemble,
                                            num_threads=1)
    return _W["students"][key]


def run_episode(job: Dict) -> Dict:
    """Roll out one episode in this process (env/expert/student cached in _W). Returns summary; writes npz."""
    seed = int(job["seed"])
    actor = job["actor"]
    pert = perturb_name_for_seed(job["perturb"], seed)
    env = _get_env(pert)
    expert = _get_expert()
    student = None
    if actor in ("student", "mixture"):
        student = _get_student(job["student_ckpt"], job.get("student_n_exec"), job.get("student_temporal_ensemble"))
    rng = np.random.default_rng(seed * 7919 + 17)
    store_hw = tuple(job["store_size"]) if job.get("store_size") else None
    cams = _W["cameras"]

    t0 = time.time()
    obs, info = env.reset(seed=seed)
    expert.reset(env)
    if student is not None:
        student.reset()
    scale = rng.uniform(*job["noise_scale_range"]) if actor in ("dart", "mixture") else 0.0
    sigma = job["noise_std"] * scale
    rho = job["noise_corr"]
    noise = rng.normal(0.0, 1.0, 12) * sigma
    frames: Dict[str, List[np.ndarray]] = {c: [] for c in cams}
    states, exp_acts, exec_acts, auxs, srcs = [], [], [], [], []
    aux_keys: Optional[List[str]] = None
    aux_sizes: List[int] = []
    success, success_step, extra = False, -1, 0
    prompt = obs.get("prompt", "")
    priv = info.get("priv") if isinstance(info, dict) else None
    while True:
        a_exp = np.asarray(expert.act(env), np.float32).reshape(12)
        for c in cams:
            img = obs["images"][c]
            frames[c].append(resize_image(img, store_hw) if store_hw and tuple(img.shape[:2]) != store_hw
                             else np.array(img, dtype=np.uint8, copy=True))  # copy: envs may reuse render buffers
        states.append(obs_state(obs))
        exp_acts.append(a_exp)
        if job["store_aux"]:
            if priv is None and hasattr(env.unwrapped, "priv_state"):
                priv = env.unwrapped.priv_state()
            flat = flatten_priv(priv) if priv is not None else {}
            if aux_keys is None:
                aux_keys = list(flat.keys())
                aux_sizes = [int(flat[k].size) for k in aux_keys]
            auxs.append(np.concatenate([flat[k] for k in aux_keys]) if aux_keys else np.zeros(0, np.float32))
        # --- choose executed action
        noise = rho * noise + np.sqrt(max(0.0, 1 - rho ** 2)) * rng.normal(0.0, 1.0, 12) * sigma
        noisy = a_exp + np.where(ARM_MASK, noise, 0.0).astype(np.float32)
        if job["noise_gripper_std"] > 0 and actor in ("dart",):
            noisy = noisy + np.where(ARM_MASK, 0.0, rng.normal(0, job["noise_gripper_std"], 12) * scale).astype(np.float32)
        src = 0
        if actor == "expert":
            a = a_exp
        elif actor == "dart":
            a = noisy
        elif actor == "student":
            a, src = student.step(obs), 1
        elif actor == "mixture":
            if rng.uniform() < job["beta"]:
                a = noisy if job["noise_in_mixture"] else a_exp
                # The checkpoint defines the command envelope, regardless of
                # which sampler supplied the reset (including round-one Sort).
                if student.corrected:
                    from learn.joint_space import bounded_chunk
                    a = bounded_chunk(a[None], states[-1], student.right_only,
                                      previous=exec_acts[-1] if exec_acts else None,
                                      bounds=student.bounds)[0]
                # Do not resume an old student chunk after teacher intervention.
                student.record_override(a)
            else:
                a, src = student.step(obs), 1
        else:
            raise ValueError(actor)
        a = np.asarray(a, np.float32).reshape(12)
        exec_acts.append(a)
        srcs.append(src)
        obs, _, term, trunc, info = env.step(a)
        priv = info.get("priv") if isinstance(info, dict) else None
        if info.get("success", False) and not success:
            success, success_step = True, len(states)
        if success:
            extra += 1
        if term or trunc or (success and extra > job.get("stop_after_success_steps", 0)):
            break
    T = len(states)
    out = {
        "state": np.stack(states).astype(np.float32),
        "expert_action": np.stack(exp_acts).astype(np.float32),
        "action": np.stack(exec_acts).astype(np.float32),
        "src": np.asarray(srcs, np.uint8),
        "success": np.bool_(success), "success_step": np.int64(success_step), "steps": np.int64(T),
        "arm_contact": np.bool_(info.get("arm_contact_ever", False)),
        "seed": np.int64(seed), "task": np.str_(_W["task"]), "prompt": np.str_(prompt), "perturb": np.str_(pert),
        "actor": np.str_(actor), "beta": np.float32(job.get("beta", 1.0)), "noise_std": np.float32(sigma),
        "cameras": np.array(list(cams)),
    }
    if hasattr(env, "episode_metadata"):
        # Audit information only. ChunkDataset does not put this into model inputs.
        out["domain_json"] = np.str_(json.dumps(env.episode_metadata(), allow_nan=False))
    if job["store_aux"] and aux_keys is not None:
        out["aux"] = np.stack(auxs).astype(np.float32)
        out["aux_keys"] = np.array(aux_keys)
        out["aux_sizes"] = np.asarray(aux_sizes, np.int64)
    for c in cams:
        if job["img_format"] == "jpg":
            data, offs = pack_jpegs(frames[c], job["jpeg_quality"])
            out[f"jpg_{c}"], out[f"jpg_{c}_off"] = data, offs
        else:
            out[f"img_{c}"] = np.stack(frames[c]).astype(np.uint8)
    path = Path(job["out_path"])
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **out)
    os.replace(tmp, path)
    return {"seed": seed, "success": bool(success), "steps": T, "success_step": success_step, "perturb": pert,
            "time": time.time() - t0, "student_frac": float(np.mean(srcs)) if srcs else 0.0}


def _safe_run(job):
    try:
        return run_episode(job)
    except Exception:
        return {"seed": job["seed"], "error": traceback.format_exc()}


# ----------------------------------------------------------------------------- driver
def _jobs(cfg: CollectConfig, out: Path) -> List[Dict]:
    jobs = []
    for seed in range(cfg.seed_start, cfg.seed_start + cfg.num_episodes):
        p = out / f"ep_{seed:06d}.npz"
        if p.exists() and not cfg.overwrite:
            continue
        jobs.append(dict(seed=seed, actor=cfg.actor, perturb=cfg.perturb, noise_std=cfg.noise_std,
                         noise_corr=cfg.noise_corr, noise_scale_range=tuple(cfg.noise_scale_range),
                         noise_gripper_std=cfg.noise_gripper_std, noise_in_mixture=cfg.noise_in_mixture,
                         student_ckpt=cfg.student_ckpt, beta=cfg.beta, student_n_exec=cfg.student_n_exec,
                         student_temporal_ensemble=cfg.student_temporal_ensemble, store_size=cfg.image_size,
                         img_format=cfg.img_format, jpeg_quality=cfg.jpeg_quality, store_aux=cfg.store_aux,
                         out_path=str(p), stop_after_success_steps=cfg.stop_after_success_steps))
    return jobs


def summarize_dir(out: Path) -> Dict:
    eps = sorted(out.glob("ep_*.npz"))
    succ, steps, pert, contacts = [], [], [], []
    for p in eps:
        try:
            with np.load(p) as z:
                success, length, condition = bool(z["success"]), int(z["steps"]), str(z["perturb"])
                contact = bool(z.get("arm_contact", False))
                succ.append(success)
                steps.append(length)
                pert.append(condition)
                contacts.append(contact)
        except Exception as exc:
            raise ValueError(f"Invalid saved episode {p}") from exc
    n = len(succ)
    return {"episodes": n, "successes": int(np.sum(succ)), "success_rate": float(np.mean(succ)) if n else 0.0,
            "frames": int(np.sum(steps)) if n else 0, "mean_steps": float(np.mean(steps)) if n else 0.0,
            "arm_contact_episodes": sum(contacts),
            "successes_without_arm_contact": sum(s and not c for s, c in zip(succ, contacts)),
            "n_real": int(sum(p == "real" for p in pert)), "disk_mb": dir_size_mb(out)}


def collect(cfg: CollectConfig) -> Dict:
    if (cfg.backend == "cluster.calibrated") != bool(cfg.reset_bank):
        raise ValueError("cluster.calibrated requires a task-specific reset bank")
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.actor in ("student", "mixture") and not cfg.student_ckpt:
        raise ValueError("student/mixture actor needs --student-ckpt")
    cams = tuple(cfg.cameras) if cfg.cameras else DEFAULT_CAMERAS[cfg.task]
    jobs = _jobs(cfg, out)
    t0 = time.time()
    results, errors = [], []
    initargs = (cfg.backend, cfg.task, None if cfg.render_full_res else cfg.image_size, cams, cfg.max_steps, True,
                cfg.expert_variant, cfg.reset_bank)
    if cfg.verbose:
        print(f"[collect] {cfg.task} actor={cfg.actor} expert={cfg.expert_variant} perturb={cfg.perturb} episodes={len(jobs)} "
              f"(skipped {cfg.num_episodes - len(jobs)} existing) workers={cfg.num_workers} -> {out}", flush=True)
    if jobs:
        nw = max(1, min(cfg.num_workers, len(jobs), 8))
        if nw == 1:
            _init_worker(*initargs[:5], worker=False, expert_variant=cfg.expert_variant, reset_bank=cfg.reset_bank)
            it = map(_safe_run, jobs)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(nw, initializer=_init_worker, initargs=initargs)
            it = pool.imap_unordered(_safe_run, jobs)
        try:
            for i, r in enumerate(it):
                if "error" in r:
                    errors.append(r)
                    print(f"[collect] seed {r['seed']} FAILED:\n{r['error']}", flush=True)
                    continue
                results.append(r)
                if cfg.verbose and ((i + 1) % max(1, len(jobs) // 10) == 0 or i + 1 == len(jobs)):
                    sr = np.mean([x["success"] for x in results])
                    print(f"[collect] {i + 1}/{len(jobs)} succ={sr:.2f} mean_steps={np.mean([x['steps'] for x in results]):.0f} "
                          f"elapsed={time.time() - t0:.0f}s", flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
            else:
                # Release single-worker EGL contexts before starting CUDA training.
                for env in _W["envs"].values():
                    if hasattr(env, "close"):
                        env.close()
                _W.clear()
    summ = summarize_dir(out)
    summ.update(config=dataclasses.asdict(cfg), new_episodes=len(results), errors=len(errors),
                wall_time_s=time.time() - t0, cameras=list(cams))
    write_json(out / "collect_summary.json", summ)
    if cfg.verbose:
        print(f"[collect] done: {summ['episodes']} eps in dir, success {summ['success_rate']:.3f}, frames {summ['frames']}, "
              f"{summ['disk_mb']:.1f} MB, new-episode wall time {time.time() - t0:.0f}s", flush=True)
    if errors and not results:
        raise RuntimeError(f"all {len(errors)} episodes failed; first error:\n{errors[0]['error']}")
    return summ


if __name__ == "__main__":
    import tyro
    collect(tyro.cli(CollectConfig))
