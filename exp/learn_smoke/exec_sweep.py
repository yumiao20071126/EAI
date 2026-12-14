"""Execution-mode sweep for a learned checkpoint on validation seeds (50000+)."""
import sys
sys.path.insert(0, '/home/qhhu/yushi/proj')
from learn.evaluate import EvalConfig, evaluate
if __name__ == "__main__":
    ckpt, task, n_ep, name = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    modes = [dict(n_exec=1), dict(n_exec=2), dict(n_exec=4), dict(n_exec=8),
             dict(temporal_ensemble=True, te_m=0.1), dict(temporal_ensemble=True, te_m=-0.3, te_window=4)]
    for cond in ["nominal", "real_perturb"]:
        for kw in modes:
            tag = ",".join(f"{k}={v}" for k, v in kw.items())
            r = evaluate(EvalConfig(policy="learned", ckpt=ckpt, task=task, condition=cond, seed_start=50000,
                                    num_episodes=n_ep, num_workers=8, name=name, method=f"exec_sweep[{tag}]",
                                    notes=f"execution-mode sweep on val seeds; ckpt {ckpt}", verbose=False, **kw))
            print(f"{cond:13s} {tag:45s} {r['successes']}/{r['episodes']} = {r['success_rate']:.2f}  "
                  f"avg_steps_success={r['avg_steps_success']}", flush=True)
