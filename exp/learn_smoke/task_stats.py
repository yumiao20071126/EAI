"""Expert / DART success, episode length and disk per 100 episodes for stack and sort (mix perturbation)."""
import sys, time, shutil
sys.path.insert(0, '/home/qhhu/yushi/proj')
from learn.collect import CollectConfig, collect
if __name__ == "__main__":
    base = '/home/qhhu/yushi/proj/exp/learn_smoke/task_stats'
    for task in ["stack", "sort"]:
        for actor, std in [("expert", 0.0), ("dart", 0.02), ("dart", 0.01)]:
            d = f"{base}/{task}_{actor}_{std}"
            t = time.time()
            s = collect(CollectConfig(task=task, out_dir=d, seed_start=0, num_episodes=48, actor=actor, noise_std=std,
                                      perturb="mix", num_workers=8, verbose=False))
            print(f"{task:5s} {actor:6s} std={std:.2f}: succ={s['success_rate']:.3f} mean_steps={s['mean_steps']:.1f} "
                  f"frames={s['frames']} disk/100eps={s['disk_mb'] / s['episodes'] * 100:.0f}MB "
                  f"KB/frame={s['disk_mb'] * 1024 / s['frames']:.1f} time={time.time() - t:.1f}s", flush=True)
    shutil.rmtree(base)
