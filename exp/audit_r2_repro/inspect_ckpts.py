"""Auditor (round 2, reproduction focus): checkpoint existence, hashes, mtimes and training lineage of the round-2
students. Read-only on other agents' files; prints JSON to stdout (redirected by the caller)."""
import datetime as dt
import hashlib
import json
import os
import sys

import torch

PROJ = "/home/qhhu/yushi/proj"
RUNS = {
    "lift": {"s0": "exp/r2_lift/s0", "s1": "exp/r2_lift/s1"},
    "stack": {"s0": "exp/r2_stack/seed0", "s1": "exp/r2_stack/seed1"},
    "sort": {"s0": "exp/r2_sort/seed0", "s1": "exp/r2_sort/seed1"},
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mtime(p):
    return dt.datetime.utcfromtimestamp(os.path.getmtime(p)).strftime("%H:%M:%S")


out = {}
for task, runs in RUNS.items():
    for run, d in runs.items():
        cdir = os.path.join(PROJ, d, "ckpt")
        iters = sorted(x for x in os.listdir(cdir) if x.startswith("iter")) if os.path.isdir(cdir) else []
        for it in iters:
            p = os.path.join(cdir, it, "ckpt_last.pt")
            rec = {"task": task, "run": run, "iter": it, "path": os.path.relpath(p, PROJ), "exists": os.path.exists(p)}
            if rec["exists"]:
                ck = torch.load(p, map_location="cpu", weights_only=False)
                tc = ck.get("train_cfg", {})
                dcfg = tc.get("data", {}) if isinstance(tc, dict) else {}
                rec.update(sha256=sha(p), mtime_utc=mtime(p), size=os.path.getsize(p),
                           policy_defaults=ck.get("policy_defaults"), epoch=ck.get("epoch"), step=ck.get("step"),
                           image_size=ck["model_cfg"].get("image_size"), cameras=ck["model_cfg"].get("cameras"),
                           chunk=ck["model_cfg"].get("chunk"),
                           train_seed=tc.get("seed"), aux_weight=tc.get("aux_weight"), epochs=tc.get("epochs"),
                           max_steps=tc.get("max_steps"), init_ckpt=tc.get("init_ckpt") or tc.get("init_from"),
                           device=tc.get("device"),
                           data_dirs=dcfg.get("dirs") or dcfg.get("data_dirs") or dcfg.get("roots"),
                           meta=ck.get("meta"))
                tr = os.path.join(cdir, it, "train_result.json")
                if os.path.exists(tr):
                    rec["train_result"] = json.load(open(tr))
                cf = os.path.join(cdir, it, "config.json")
                if os.path.exists(cf):
                    rec["config_train_keys"] = sorted(json.load(open(cf)).get("train", {}).keys())
            out[f"{task}/{run}/{it}"] = rec
json.dump(out, sys.stdout, indent=1, default=str)
