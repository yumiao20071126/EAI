"""DART noise sweep: expert success / episode length under different noise settings (lift)."""
import sys, time, shutil
sys.path.insert(0, '/home/qhhu/yushi/proj')
from learn.collect import CollectConfig, collect
if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "lift"
    base = f'/home/qhhu/yushi/proj/exp/learn_smoke/noise_sweep_{task}'
    for actor, std, corr, rng in [("expert", 0, 0, (1, 1)), ("dart", 0.02, 0.0, (1, 1)), ("dart", 0.04, 0.0, (1, 1)),
                                  ("dart", 0.02, 0.9, (1, 1)), ("dart", 0.04, 0.9, (1, 1)), ("dart", 0.08, 0.0, (1, 1))]:
        for pert in ["none", "real"]:
            d = f"{base}/{actor}_{std}_{corr}_{pert}"
            t = time.time()
            s = collect(CollectConfig(task=task, out_dir=d, seed_start=0, num_episodes=48, actor=actor, noise_std=std,
                                      noise_corr=corr, noise_scale_range=rng, perturb=pert, num_workers=8, verbose=False))
            print(f"{task} {actor:6s} std={std:.2f} corr={corr:.1f} pert={pert:4s}: succ={s['success_rate']:.3f} "
                  f"mean_steps={s['mean_steps']:.1f} frames={s['frames']} disk={s['disk_mb']:.1f}MB time={time.time()-t:.1f}s", flush=True)
    shutil.rmtree(base)
