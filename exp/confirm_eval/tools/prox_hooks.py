"""Worker-side hooks that add evaluator-side arm proximity logging to the three round-1 evaluators WITHOUT changing them:
  * learn.evaluate.run_eval_episode      -> run_eval_episode_prox   (students)
  * baseline eval_baseline._run_seed     -> run_seed_prox           (rule_based / rule_based_front)
  * so101sim.tools.eval_expert._run      -> run_expert_prox         (privileged teacher v1)
Each hook attaches an armprox.ProxTracker to the env instance the evaluator itself created (wrapping env.reset/env.step
on the instance), calls the ORIGINAL function unchanged, and writes one side file per episode to $PROX_DIR.
The original functions are captured at import time, i.e. before any patching (patching happens only in the parent's
__main__ block of the driver scripts), so a worker always runs the unmodified evaluator code.
"""
from __future__ import annotations

import os

from armprox import ProxTracker, write_side

_T: dict = {}


def _side_dir(sub=None):
    d = os.environ.get("PROX_DIR")
    if d and sub:
        d = os.path.join(d, sub)
    return d


# ------------------------------------------------------------------ learn.evaluate (students)
def run_eval_episode_prox(job):
    import learn.evaluate as LE
    orig = _T.setdefault("le_orig", LE.__dict__.get("_orig_run_eval_episode", LE.run_eval_episode))
    out_dir = _side_dir()
    tr = None
    if out_dir:
        try:
            LE._lazy_setup()
        except Exception:
            return orig(job)  # the original produces the infra-error result
        env = LE._W["env"]
        tr = _T.get("le_tr")
        if tr is None or tr.env is not env:
            tr = ProxTracker(env)
            _T["le_tr"] = tr
    r = orig(job)
    if tr is not None:
        rec = tr.finish()
        if rec is not None:
            rec.update(eval_seed=r.get("seed"), eval_success=bool(r.get("success")), eval_steps=r.get("steps"))
            write_side(out_dir, rec)
    return r


# ------------------------------------------------------------------ baseline/eval_baseline.py
def run_seed_prox(args):
    import eval_baseline as EB
    orig = _T.setdefault("eb_orig", EB.__dict__.get("_orig_run_seed", EB._run_seed))
    out_dir = _side_dir()
    tr = None
    if out_dir and EB._ENV is not None:
        env = EB._ENV
        tr = _T.get("eb_tr")
        if tr is None or tr.env is not env:
            tr = ProxTracker(env)
            _T["eb_tr"] = tr
    ep = orig(args)
    if tr is not None:
        rec = tr.finish()
        if rec is not None:
            rec.update(eval_seed=ep["seed"], eval_success=bool(ep["success"]), eval_steps=ep["steps"])
            write_side(out_dir, rec)
            ep["arm_proximity"] = rec
    return ep


# ------------------------------------------------------------------ so101sim.tools.eval_expert
def run_expert_prox(args):
    import so101sim
    import so101sim.env as SE
    import so101sim.tools.eval_expert as EE
    orig = _T.setdefault("ee_orig", EE.__dict__.get("_orig_run", EE._run))
    task, cond, seeds = args
    out_dir = _side_dir(cond)
    if not (out_dir and task == "sort"):
        return orig(args)
    made = []
    orig_make_env = SE.make_env

    def make_env_prox(*a, **kw):
        env = orig_make_env(*a, **kw)
        made.append(ProxTracker(env))
        return env

    so101sim.make_env = make_env_prox  # picked up by `from so101sim import make_env` inside the original _run
    try:
        res = orig(args)
    finally:
        so101sim.make_env = orig_make_env
    assert len(made) == 1, len(made)
    tr = made[0]
    recs = list(tr.done_eps) + [tr.finish()]
    by_seed = {int(s): (bool(ok), int(n)) for s, ok, n in res[2]}
    for rec in recs:
        if rec is None:
            continue
        ok, n = by_seed[rec["seed"]]
        rec.update(eval_seed=rec["seed"], eval_success=ok, eval_steps=n)
        write_side(out_dir, rec)
    return res
