"""Scan every JSON under results/ and exp/ for records / episodes that touch test seeds (>= 100000).
Reports per file: mtime, number of records with seeds field in each test range, episode-seed ranges found."""
import json, os, sys, re, glob, time
from collections import defaultdict
ROOT = "/home/qhhu/yushi/proj"
R1 = (100000, 100099); CF = (100100, 100199)

def walk(o, acc, path=""):
    if isinstance(o, dict):
        s = o.get("seeds")
        if isinstance(s, list) and len(s) == 2 and all(isinstance(x, int) for x in s):
            acc["recs"].append((s[0], s[1], o.get("method"), o.get("task"), o.get("condition"), o.get("episodes")))
        if "seed" in o and isinstance(o["seed"], int):
            acc["eps"].append(o["seed"])
        for k, v in o.items():
            walk(v, acc, path + "/" + str(k))
    elif isinstance(o, list):
        for v in o:
            walk(v, acc, path)

hits = []
for dirpath, dirnames, files in os.walk(ROOT):
    if "/.venv" in dirpath or "__pycache__" in dirpath:
        continue
    for f in files:
        if not f.endswith(".json"):
            continue
        p = os.path.join(dirpath, f)
        try:
            o = json.load(open(p))
        except Exception:
            continue
        acc = {"recs": [], "eps": []}
        walk(o, acc)
        r_hit = [r for r in acc["recs"] if r[1] >= 100000]
        e_hit = [s for s in acc["eps"] if s >= 100000]
        # per-episode side files named <seed>.json
        m = re.match(r"^(\d{6})\.json$", f)
        if m and int(m.group(1)) >= 100000:
            e_hit.append(int(m.group(1)))
        if r_hit or e_hit:
            hits.append((p, os.path.getmtime(p), r_hit, e_hit))

# group side files per directory to keep output short
bydir = defaultdict(list)
for p, mt, r, e in hits:
    if re.match(r"^\d{6}\.json$", os.path.basename(p)):
        bydir[os.path.dirname(p)].append((mt, e))
    else:
        rng = (min(e), max(e)) if e else None
        recs = sorted(set((a, b) for a, b, *_ in r))
        print(f"{time.strftime('%H:%M:%S', time.gmtime(mt))} {os.path.relpath(p, ROOT)} recs={len(r)} ranges={recs} ep_seed_range={rng} n_eps={len(e)}")
print("--- per-episode side-file directories ---")
for d, l in sorted(bydir.items()):
    mts = [x[0] for x in l]; seeds = sorted(s for _, e in l for s in e)
    print(f"{time.strftime('%H:%M:%S', time.gmtime(min(mts)))}-{time.strftime('%H:%M:%S', time.gmtime(max(mts)))} {os.path.relpath(d, ROOT)} n={len(l)} seeds {seeds[0]}..{seeds[-1]}")
