"""Auditor (round 2, reproduction focus): does every round-2 checkpoint chain match its pre-registered RECIPE.md?
Checks per run and iteration: beta, collection actor/variant/perturb/seed block/episode count, warm start chain,
aggregated data dirs, training epochs / step cap / steps, train seed, aux weight, n_exec default, device.
Read-only on other agents' files. Writes exp/audit_r2_repro/lineage.json and prints a table."""
import json
import os

import torch

PROJ = "/home/qhhu/yushi/proj"
os.chdir(PROJ)

# expected recipe parameters, transcribed by the auditor from each RECIPE.md
EXP = {
    "lift": dict(runs={"s0": ("exp/r2_lift/s0", 0, [5000, 6000, 7000, 5400, 6400, 7400, 8400]),
                       "s1": ("exp/r2_lift/s1", 1, [5600, 6200, 7200, 6600, 7600, 8600, 9600])},
                 n_demos=300, rollouts=200, bc_epochs=20, iter_epochs=8, cap=6000, jpeg=90,
                 summ=lambda d, i: f"{d}/data_summaries/iter{i}_collect_summary.json"),
    "stack": dict(runs={"s0": ("exp/r2_stack/seed0", 0, [15000, 15300, 15500, 15700, 15900, 16100, 16300]),
                        "s1": ("exp/r2_stack/seed1", 1, [17000, 17300, 17500, 17700, 17900, 18100, 18300])},
                  n_demos=300, rollouts=200, bc_epochs=20, iter_epochs=8, cap=6000, jpeg=90,
                  summ=lambda d, i: f"{d}/data/iter{i}/collect_summary.json"),
    "sort": dict(runs={"s0": ("exp/r2_sort/seed0", 0, [25000, 26000, 27000, 25500, 26500, 27500, 28500]),
                       "s1": ("exp/r2_sort/seed1", 1, [29000, 26200, 27200, 25750, 26750, 27750, 28750])},
                 n_demos=400, rollouts=150, bc_epochs=12, iter_epochs=8, cap=4000, jpeg=80,
                 summ=lambda d, i: f"{d}/collect_summaries/iter{i}.json"),
}
BETAS = [1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0]

out, problems = {}, []
for task, E in EXP.items():
    for run, (d, tseed, starts) in E["runs"].items():
        log = {r["iter"]: r for r in json.load(open(f"{d}/dagger_log.json"))}
        rows = []
        kept_total = 0
        for i in range(7):
            p = []
            s = json.load(open(E["summ"](d, i)))
            c = s["config"]
            n_exp = E["n_demos"] if i == 0 else E["rollouts"]
            actor_exp = "dart" if i == 0 else ("mixture" if BETAS[i] > 0 else "student")
            if c["seed_start"] != starts[i]:
                p.append(f"seed_start {c['seed_start']} != {starts[i]}")
            if c["num_episodes"] != n_exp or s["episodes"] != n_exp:
                p.append(f"episodes {s['episodes']}/{c['num_episodes']} != {n_exp}")
            if c["actor"] != actor_exp:
                p.append(f"actor {c['actor']} != {actor_exp}")
            if i > 0 and abs(float(c["beta"]) - BETAS[i]) > 1e-9:
                p.append(f"beta {c['beta']} != {BETAS[i]}")
            if abs(float(log[i]["beta"]) - BETAS[i]) > 1e-9:
                p.append(f"log beta {log[i]['beta']} != {BETAS[i]}")
            if c.get("expert_variant", "v1") != "v1":
                p.append(f"expert_variant {c.get('expert_variant')}")
            if c["perturb"] != "mix":
                p.append(f"perturb {c['perturb']}")
            if c.get("jpeg_quality") != E["jpeg"]:
                p.append(f"jpeg {c.get('jpeg_quality')} != {E['jpeg']}")
            if i > 0 and c.get("student_ckpt") != f"{d}/ckpt/iter{i - 1}/ckpt_last.pt":
                p.append(f"student_ckpt {c.get('student_ckpt')}")
            if s.get("errors", 0):
                p.append(f"collect errors {s['errors']}")
            if i == 0:
                if c["noise_std"] != 0.02 or list(c["noise_scale_range"]) != [0.5, 1.5]:
                    p.append("DART noise mismatch")
            ck = torch.load(f"{d}/ckpt/iter{i}/ckpt_last.pt", map_location="cpu", weights_only=False)
            tc = ck["train_cfg"]
            meta = ck["meta"]
            dirs_exp = [f"{d}/data/iter{j}" for j in range(i + 1)]
            if list(meta["data_dirs"]) != dirs_exp:
                p.append(f"data_dirs {meta['data_dirs']}")
            ep_exp_epochs = E["bc_epochs"] if i == 0 else E["iter_epochs"]
            if tc["epochs"] != ep_exp_epochs:
                p.append(f"epochs {tc['epochs']} != {ep_exp_epochs}")
            cap = None if i == 0 else E["cap"]
            if tc["max_steps"] != cap:
                p.append(f"max_steps {tc['max_steps']} != {cap}")
            init_exp = None if i == 0 else f"{d}/ckpt/iter{i - 1}/ckpt_last.pt"
            if tc["init_ckpt"] != init_exp:
                p.append(f"init_ckpt {tc['init_ckpt']} != {init_exp}")
            if tc["seed"] != tseed:
                p.append(f"train seed {tc['seed']} != {tseed}")
            if abs(tc["aux_weight"] - 0.1) > 1e-12:
                p.append(f"aux {tc['aux_weight']}")
            if ck["policy_defaults"] != {"n_exec": 2, "temporal_ensemble": False}:
                p.append(f"policy_defaults {ck['policy_defaults']}")
            kept = s["successes"] if i == 0 else s["episodes"]
            kept_total += kept
            if meta["episodes"] != kept_total:
                p.append(f"aggregate episodes {meta['episodes']} != expected {kept_total}")
            # steps: min(epochs * steps_per_epoch, cap)
            spe = meta["steps_per_epoch"]
            st_exp = ep_exp_epochs * spe if cap is None else min(ep_exp_epochs * spe, cap)
            if ck["step"] != st_exp:
                p.append(f"steps {ck['step']} != {st_exp}")
            rows.append(dict(iter=i, beta=log[i]["beta"], actor=c["actor"], seeds=[c["seed_start"], c["seed_start"] + s["episodes"] - 1],
                             collected=s["episodes"], collect_succ=s["successes"], agg_episodes=meta["episodes"],
                             frames=meta["frames"], epochs=tc["epochs"], cap=tc["max_steps"], steps=ck["step"],
                             init=tc["init_ckpt"], device=meta.get("device"), problems=p))
            problems += [f"{task}/{run}/iter{i}: {x}" for x in p]
        out[f"{task}/{run}"] = rows

json.dump(dict(runs=out, problems=problems), open("exp/audit_r2_repro/lineage.json", "w"), indent=1)
for k, rows in out.items():
    print(f"== {k}")
    for r in rows:
        print(f"  iter{r['iter']} beta={r['beta']:.2f} {r['actor']:8s} seeds {r['seeds'][0]}-{r['seeds'][1]} "
              f"collected {r['collected']} (succ {r['collect_succ']}) agg_eps {r['agg_episodes']} frames {r['frames']} "
              f"epochs {r['epochs']} cap {r['cap']} steps {r['steps']} dev {r['device']} "
              f"{'OK' if not r['problems'] else r['problems']}")
print("PROBLEMS:", problems if problems else "none")
