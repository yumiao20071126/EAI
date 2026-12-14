"""Independent re-check: default make_expert(task) (and variant='v1') of the CURRENT shared tree vs the round-1 code
snapshot exp/confirm_eval/code_r1 (sha256-identical to the round-1 tree at 20:43, made by a different agent than
teacher_v2's own backup). Compares every action, true joint state, cube pose, observation state, success and length.
Also runs v2 to show it shares the initial state (env reset) and differs only in actions."""
import itertools, subprocess, sys, json
from multiprocessing.pool import ThreadPool
import numpy as np
PY = "/home/qhhu/yushi/proj/.venv/bin/python"
A = "/home/qhhu/yushi/proj/exp/audit_r2_protocol"
SNAP = "/home/qhhu/yushi/proj/exp/confirm_eval/code_r1"
SHARED = "/home/qhhu/yushi/proj"
seeds = [int(s) for s in sys.argv[1].split(",")]
render_seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else []
jobs = []
for task, cond, seed in itertools.product(["lift", "stack", "sort"], ["nominal", "real_perturb", "hard_perturb"], seeds):
    rflag = ["--render"] if seed in render_seeds else []
    for tag, root, var in (("snap_v1", SNAP, "default"), ("shared_default", SHARED, "default"),
                           ("shared_v1", SHARED, "v1"), ("shared_v2", SHARED, "v2")):
        jobs.append((task, cond, seed, tag, [PY, f"{A}/trace_one.py", root, task, cond, str(seed), var,
                                             f"{A}/v1check/{task}_{cond}_{seed}_{tag}.npz"] + rflag))
def run(j):
    r = subprocess.run(j[4], capture_output=True, text=True, env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin",
                                                                  "OMP_NUM_THREADS": "1", "HOME": "/home/qhhu"})
    if r.returncode != 0:
        print("FAIL", j[:4], r.stderr[-2000:])
    return r.returncode
with ThreadPool(6) as pool:
    rcs = pool.map(run, jobs)
res = []
n_id = 0
for task, cond, seed in itertools.product(["lift", "stack", "sort"], ["nominal", "real_perturb", "hard_perturb"], seeds):
    L = {tag: np.load(f"{A}/v1check/{task}_{cond}_{seed}_{tag}.npz") for tag in ("snap_v1", "shared_default", "shared_v1", "shared_v2")}
    ref = L["snap_v1"]
    same = {}
    for tag in ("shared_default", "shared_v1"):
        x = L[tag]
        same[tag] = all(np.array_equal(ref[k], x[k]) for k in ("acts", "qs", "cubes", "states", "init", "ihash")) and \
            bool(ref["success"]) == bool(x["success"]) and int(ref["steps"]) == int(x["steps"])
    v2 = L["shared_v2"]
    v2_init_same = np.array_equal(ref["init"], v2["init"]) and np.array_equal(ref["states"][0], v2["states"][0]) and \
        ref["ihash"][0] == v2["ihash"][0]
    n = min(len(ref["acts"]), len(v2["acts"]))
    v2_first_diff = next((t for t in range(n) if not np.array_equal(ref["acts"][t], v2["acts"][t])), None)
    row = dict(task=task, cond=cond, seed=seed, steps=int(ref["steps"]), success=bool(ref["success"]),
               identical_default=same["shared_default"], identical_v1=same["shared_v1"], rendered=bool(ref["ihash"][0]),
               v2_same_initial_state=bool(v2_init_same), v2_success=bool(v2["success"]), v2_steps=int(v2["steps"]),
               v2_first_action_diff_step=v2_first_diff)
    res.append(row)
    n_id += row["identical_default"] and row["identical_v1"]
    print(row)
print(f"v1 bit-identical (default and variant='v1' vs round-1 snapshot): {n_id}/{len(res)}")
print(f"v2 same initial state as v1: {sum(r['v2_same_initial_state'] for r in res)}/{len(res)}")
json.dump(res, open(f"{A}/v1_identity_results.json", "w"), indent=1)
