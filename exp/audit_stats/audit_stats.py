"""Statistics / seed-hygiene audit (read-only over results/ and exp/; writes only exp/audit_stats/audit_stats.json).

Run: cd /home/qhhu/yushi/proj && .venv/bin/python exp/audit_stats/audit_stats.py
"""
import glob
import json
import math
import os
import statistics as st
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact, wilcoxon

ROOT = Path('/home/qhhu/yushi/proj')
os.chdir(ROOT)
OUT = ROOT / 'exp/audit_stats/audit_stats.json'
TEST = list(range(100000, 100100))
TASKS = ('lift', 'stack', 'sort')
CONDS = ('nominal', 'real_perturb', 'hard_perturb')
MAXSTEPS = {'lift': 300, 'stack': 400, 'sort': 600}


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def records(include_summary=False):
    out = []
    for f in sorted(glob.glob('results/*.json')):
        b = os.path.basename(f)
        if b == 'baseline_summary.json' and not include_summary:
            continue
        d = json.load(open(f))
        for i, r in enumerate(d if isinstance(d, list) else [d]):
            pe = r.get('per_episode')
            if pe is None and 'episodes_detail' in r:
                pe = [{'seed': e['seed'], 'success': bool(e['success']), 'steps': e['steps']} for e in r['episodes_detail']]
            m = 'teacher' if r['method'] == 'privileged_expert' else r['method']
            out.append(dict(file=b, idx=i, method=m, task=r['task'], cond=r['condition'], seeds=r.get('seeds'),
                            n=r['episodes'], k=r['successes'], rate=r.get('success_rate'), avg=r.get('avg_steps_success'),
                            pe=pe, ec=r.get('eval_config') or {}))
    return out


# ----------------------------------------------------------------------------- 1. seed hygiene
def ckpt_closure(ck, dirs, chain):
    cfgp = Path(ck).parent / 'config.json'
    if not cfgp.exists():
        chain.append((ck, 'NO CONFIG'))
        return
    c = json.load(open(cfgp))
    for d in c['meta'].get('data_dirs') or c['train'].get('data_dirs'):
        dirs.add(os.path.normpath(d))
    chain.append(ck)
    if c['train'].get('init_ckpt'):
        ckpt_closure(c['train']['init_ckpt'], dirs, chain)


def seed_hygiene(recs):
    tested = sorted({r['ec']['ckpt'] for r in recs if r['seeds'] and r['seeds'][0] >= 100000 and r['ec'].get('ckpt')})
    res = {'tested_ckpts': {}, 'dirs': {}}
    alldirs = set()
    for ck in tested:
        dirs, chain = set(), []
        ckpt_closure(ck, dirs, chain)
        res['tested_ckpts'][ck] = {'chain': chain, 'data_dirs': sorted(dirs)}
        alldirs |= dirs
    for d in sorted(alldirs):
        p = Path(d)
        rec = {'exists': p.exists()}
        npz = sorted(p.glob('ep_*.npz')) if p.exists() else []
        if npz:
            seeds = []
            for f in npz:
                with np.load(f) as z:
                    s = int(z['seed'])
                    assert s == int(f.stem.split('_')[1]), f
                    seeds.append(s)
            rec.update(source='npz seed field', n=len(seeds), min=min(seeds), max=max(seeds))
        elif (p / 'collect_summary.json').exists():
            c = json.load(open(p / 'collect_summary.json'))['config']
            rec.update(source='collect_summary.json config', min=c['seed_start'], max=c['seed_start'] + c['num_episodes'] - 1)
        else:
            rec.update(source='deleted: see run configs / push dagger_log')
        res['dirs'][d] = rec
    # run-level configs (cover the deleted dirs)
    cfg = {}
    for p in sorted(glob.glob('exp/**/dagger_config.json', recursive=True) + glob.glob('exp/**/push_config.json', recursive=True)
                    + glob.glob('exp/**/dagger_ext_config*.json', recursive=True)):
        d = json.load(open(p))
        d = d.get('dagger', d)
        keys = ('demo_seed_start', 'n_demos', 'dagger_seed_base', 'iterations', 'rollouts_per_iter', 'seed_base', 'rollouts', 'perturb')
        cfg[p] = {k: d[k] for k in keys if k in d}
    res['run_configs'] = cfg
    res['push_logged_seeds'] = {p: [(r.get('iter'), r.get('seeds')) for r in json.load(open(p))]
                                for p in sorted(glob.glob('exp/exp_push/*/dagger_log.json'))}
    known = [v['max'] for v in res['dirs'].values() if 'max' in v]
    known += [s[1] for L in res['push_logged_seeds'].values() for _, s in L if s]
    res['max_training_seed_with_direct_evidence'] = max(known)
    return res


# ----------------------------------------------------------------------------- 2. record consistency
def consistency(recs):
    probs = []
    for r in recs:
        tag = f"{r['file']}#{r['idx']} {r['method']}/{r['task']}/{r['cond']}"
        pe = r['pe']
        if pe is None:
            probs.append((tag, 'no per-episode data'))
            continue
        lo, hi = r['seeds'][0], r['seeds'][-1]
        if sorted(e['seed'] for e in pe) != list(range(lo, hi + 1)):
            probs.append((tag, 'per-episode seeds != seeds field range'))
        if sum(bool(e['success']) for e in pe) != r['k'] or len(pe) != r['n']:
            probs.append((tag, 'successes/episodes != per-episode'))
        st_ = [e['steps'] for e in pe if e['success']]
        if st_ and (r['avg'] is None or abs(sum(st_) / len(st_) - r['avg']) > 1e-6):
            probs.append((tag, 'avg_steps_success mismatch'))
        nerr = sum(1 for e in pe if e.get('steps', 0) < 0)
        if nerr:
            probs.append((tag, f'{nerr} errored episodes (steps<0) counted as failures'))
    return probs


# ----------------------------------------------------------------------------- 3. statistics
def main():
    allrecs = records()
    test = [r for r in allrecs if r['seeds'][0] >= 100000]
    R = {(r['method'], r['task'], r['cond']): r for r in test}
    out = {'seed_hygiene': seed_hygiene(allrecs), 'consistency_problems': consistency(allrecs)}
    dup = {}
    for r in test:
        dup.setdefault((r['method'], r['task'], r['cond']), []).append(f"{r['file']}#{r['idx']}")
    out['test_cells_evaluated_more_than_once'] = {str(k): v for k, v in dup.items() if len(v) > 1}

    table = {}
    for t in TASKS:
        for c in CONDS:
            rows = []
            for (m, tt, cc), r in sorted(R.items()):
                if (tt, cc) == (t, c):
                    lo, hi = wilson(r['k'], r['n'])
                    rows.append(dict(method=m, k=r['k'], n=r['n'], ci95=[lo, hi], avg_steps_success=r['avg'], file=r['file']))
            table[f'{t}/{c}'] = rows
    out['table'] = table

    def smap(r):
        return {e['seed']: (bool(e['success']), e['steps']) for e in r['pe']}

    pairs = [('bc_dagger', 'rule_based_front'), ('bc_dagger', 'rule_based'), ('bc_dagger_explore', 'rule_based_front'),
             ('bc_dagger_explore', 'rule_based'), ('bc_dagger', 'bc'), ('bc_dagger_explore', 'bc_dagger')]
    pairs += [(f'bc_dagger_seed{s}', b) for s in (1, 2) for b in ('rule_based_front', 'rule_based')]
    pairs += [(f'abl_full_ref{s}', f'abl_bc_equal_data{s}') for s in ('', '_rep2')]
    pairs += [(f'{a}{s}', f'abl_full_ref{s}') for a in ('abl_no_dart', 'abl_no_dr', 'abl_no_wrist') for s in ('', '_rep2')]
    pairs += [('bc_dagger', f'abl_full_ref{s}') for s in ('', '_rep2')]
    tests = []
    for t in TASKS:
        for c in CONDS:
            for a, b in pairs:
                if (a, t, c) not in R or (b, t, c) not in R:
                    continue
                A, B = R[(a, t, c)], R[(b, t, c)]
                pf = fisher_exact([[A['k'], A['n'] - A['k']], [B['k'], B['n'] - B['k']]])[1]
                SA, SB = smap(A), smap(B)
                a_only = sum(1 for s in SA if SA[s][0] and not SB[s][0])
                b_only = sum(1 for s in SA if SB[s][0] and not SA[s][0])
                pm = binomtest(a_only, a_only + b_only).pvalue if a_only + b_only else 1.0
                tests.append(dict(task=t, cond=c, a=a, b=b, ka=A['k'], kb=B['k'], p_fisher=pf, a_only=a_only, b_only=b_only,
                                  p_mcnemar=pm))
    fams = {'bc_dagger_vs_baselines': lambda x: x['a'] == 'bc_dagger' and x['b'] in ('rule_based', 'rule_based_front'),
            'explore_vs_baselines': lambda x: x['a'] == 'bc_dagger_explore' and x['b'] in ('rule_based', 'rule_based_front'),
            'bc_dagger_vs_bc': lambda x: x['a'] == 'bc_dagger' and x['b'] == 'bc'}
    for name, f in fams.items():
        L = [x for x in tests if f(x)]
        for x, h in zip(L, holm([x['p_fisher'] for x in L])):
            x.setdefault('p_holm', {})[name] = h
    out['tests'] = tests

    seedvar = {}
    for t in TASKS:
        for c in CONDS:
            ks = [R[(m, t, c)]['k'] for m in ('bc_dagger', 'bc_dagger_seed1', 'bc_dagger_seed2')]
            seedvar[f'{t}/{c}'] = dict(ks=ks, mean=st.mean(ks), sd=st.stdev(ks), min=min(ks), max=max(ks))
    out['training_seed_spread'] = seedvar

    steps = []
    for t in TASKS:
        for c in CONDS:
            for a in ('bc_dagger', 'bc_dagger_explore'):
                for b in ('rule_based', 'rule_based_front'):
                    SA, SB = smap(R[(a, t, c)]), smap(R[(b, t, c)])
                    com = [s for s in SA if SA[s][0] and SB[s][0]]
                    sa, sb = [SA[s][1] for s in com], [SB[s][1] for s in com]
                    alla = [SA[s][1] if SA[s][0] else MAXSTEPS[t] for s in SA]
                    allb = [SB[s][1] if SB[s][0] else MAXSTEPS[t] for s in SB]
                    steps.append(dict(task=t, cond=c, a=a, b=b, n_common=len(com),
                                      mean_a=st.mean(sa) if sa else None, mean_b=st.mean(sb) if sb else None,
                                      p_wilcoxon=wilcoxon(sa, sb).pvalue if len(com) >= 5 else None,
                                      mean_all_eps_fail_as_max_a=st.mean(alla), mean_all_eps_fail_as_max_b=st.mean(allb)))
    out['steps_paired_common_successes'] = steps
    json.dump(out, open(OUT, 'w'), indent=1, default=float)

    sh = out['seed_hygiene']
    print('max training seed with direct evidence (npz / collect_summary / push dagger_log):', sh['max_training_seed_with_direct_evidence'])
    print('consistency problems:', out['consistency_problems'])
    print('test cells evaluated more than once:', out['test_cells_evaluated_more_than_once'])
    for x in tests:
        if x['a'] in ('bc_dagger', 'bc_dagger_explore') and x['b'] in ('rule_based', 'rule_based_front', 'bc'):
            print(f"{x['task']:5s} {x['cond']:12s} {x['a']:17s} vs {x['b']:16s} {x['ka']:3d} vs {x['kb']:3d} "
                  f"Fisher p={x['p_fisher']:.3g} McNemar p={x['p_mcnemar']:.3g} Holm={x.get('p_holm')}")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
