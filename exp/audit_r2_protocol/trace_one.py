"""Run ONE privileged-expert episode from a given code root and dump the full trace (independent v1 bit-identity audit).
usage: trace_one.py ROOT TASK COND SEED VARIANT OUT.npz [--render]
ROOT = code tree that provides the `so101sim` package (round-1 snapshot or shared tree). VARIANT = default | v1 | v2.
With --render the env renders 96x128 images and the trace also stores a hash of every observation image + obs state."""
import sys, os, hashlib
root, task, cond, seed, variant, out = sys.argv[1:7]
render = "--render" in sys.argv
sys.path.insert(0, root)
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import so101sim
assert os.path.realpath(so101sim.__file__).startswith(os.path.realpath(root)), so101sim.__file__
from so101sim import PerturbConfig, make_env, make_expert
pert = {"nominal": PerturbConfig.none(), "real_perturb": PerturbConfig.real(), "hard_perturb": PerturbConfig.hard()}[cond]
env = make_env(task, render=render, perturb=pert) if render else make_env(task, render=False, perturb=pert)
ex = make_expert(task) if variant == "default" else make_expert(task, variant=variant)
obs, info = env.reset(seed=int(seed))
p0 = env.unwrapped.priv_state()
init = np.r_[p0["q_true"], p0["red_pos"], p0["red_quat"], p0["green_pos"], p0["green_quat"], p0["joint_offset"]]
ex.reset(env)
acts, qs, cubes, states, ihash = [], [], [], [], []
def h(o):
    if not render:
        return ""
    m = hashlib.sha256()
    for k in sorted(o["images"]):
        m.update(np.ascontiguousarray(o["images"][k]).tobytes())
    return m.hexdigest()[:16]
ihash.append(h(obs))
states.append(np.r_[obs["state"]["left_arm"], obs["state"]["right_arm"]])
succ, T = False, 0
for t in range(env.unwrapped.max_steps):
    a = ex.act(env)
    p = env.unwrapped.priv_state()
    acts.append(np.asarray(a).copy()); qs.append(np.asarray(p["q_true"]).copy())
    cubes.append(np.r_[p["red_pos"], p["red_quat"], p["green_pos"], p["green_quat"]])
    obs, r, term, trunc, info = env.step(a)
    states.append(np.r_[obs["state"]["left_arm"], obs["state"]["right_arm"]]); ihash.append(h(obs))
    succ = succ or bool(info["success"]); T = t + 1
    if term or trunc:
        break
np.savez(out, acts=np.array(acts), qs=np.array(qs), cubes=np.array(cubes), states=np.array(states), init=init,
         ihash=np.array(ihash), success=succ, steps=T, prompt=obs["prompt"])
print(out, task, cond, seed, variant, "success", succ, "steps", T)
