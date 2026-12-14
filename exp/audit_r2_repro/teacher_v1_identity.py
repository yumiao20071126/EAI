"""Spot check: is make_expert(task) (variant v1, the default) of the shared tree's edited so101sim/expert.py
bit-identical to the original round-1 file (snapshot exp/confirm_eval/code_r1/so101sim/expert.py)?
Usage: python teacher_v1_identity.py <code_root> <out.json>   (run once per root, compare the two outputs)."""
import hashlib
import json
import os
import sys

root, out = sys.argv[1], sys.argv[2]
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, root)
import numpy as np  # noqa: E402
import so101sim  # noqa: E402

assert os.path.realpath(so101sim.__file__).startswith(os.path.realpath(root)), so101sim.__file__
res = {"so101sim": so101sim.__file__}
for task, seeds in (("lift", (5000, 5001, 15000, 25001)), ("stack", (15000, 15001, 17002, 5003)),
                    ("sort", (25000, 25001, 29002))):
    for cond in ("nominal", "real_perturb"):
        pert = so101sim.PerturbConfig.none() if cond == "nominal" else so101sim.PerturbConfig.real()
        env = so101sim.make_env(task, perturb=pert, render=False)
        ex = so101sim.make_expert(task)
        for s in seeds:
            obs, info = env.reset(seed=s)
            ex.reset(env)
            h = hashlib.sha1()
            n, done, succ = 0, False, False
            while not done:
                a = np.asarray(ex.act(env), np.float32)
                h.update(a.tobytes())
                obs, r, term, trunc, info = env.step(a)
                h.update(np.asarray(info["priv"]["q_true"], np.float64).tobytes())
                h.update(np.asarray(info["priv"]["red_pos"], np.float64).tobytes())
                n += 1
                succ = succ or info["success"]
                done = term or trunc
            res[f"{task}/{cond}/{s}"] = [h.hexdigest()[:16], n, bool(succ)]
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
