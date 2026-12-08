#!/usr/bin/env python3
"""
exp89_noise_budget_paired.py - noise budget of the paired difference of two models (refit)
==========================================================================================
Not in the deposited plan; added after the results (reviewer question: the estimand is a difference, and pairing
cancels test-sampling error but not seed variation). From archived predictions only (no refit). For each contrast of
the three declared families and each co-primary metric:

  one run per model   all 15 x 15 seed pairings (seed i = i only if the models share a fitted network per seed).
                      s2_seed_1 = variance over pairings of the single-run difference; v_test_1 = mean over pairings of
                      the squared CR2 standard error of that difference. Seed share = s2_seed_1 / (s2_seed_1 + v_test_1).
  15-seed means       v_test_15 = squared CR2 standard error of the difference of 15-seed means (as in exp68);
                      s2_seed_15 = s_A^2/15 + s_B^2/15 (as in exp75), or the variance of the paired seed differences / 15
                      for shared seeds. Seed share = s2_seed_15 / (s2_seed_15 + v_test_15).

Check: with the same t quantile, the 15-seed share equals 1 - (width CR2 / width CR2+seeds)^2 of exp75 (Table S23).

  python code/local_experiments/exp89_noise_budget_paired.py
Output: results/local_exp89_noise_budget_paired.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_delta, cluster_robust_within_delta, rank_auc, within_auc  # noqa: E402

RUN = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp89_noise_budget_paired.json')
EXP75 = os.path.join(ROOT, 'results', 'local_exp75_cr2_plus_seeds.json')
SHARED = {'PureLSTM', 'QTL_FIXED', 'QTL_CLASSICAL', 'QTL_TENSOR1'}     # as in exp68


def load():
    with open(os.path.join(RUN, 'test_rows.csv'), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r['y_te']) for r in rows])
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    t = np.load(os.path.join(RUN, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(t['y_te'].astype(int), y)
    return y, years, stations, {'RF': t['train_only_RF_probs'], 'XGB': t['train_only_XGB_probs']}


def probs(name, cache):
    if name not in cache:
        z = np.load(os.path.join(RUN, f'final_{name}_probs.npz'))
        cache[name] = next(z[k] for k in z.files if z[k].ndim == 2 and z[k].shape[1] == 533)
    return cache[name]


def seed_aucs(y, p, stations, metric):
    return np.array([rank_auc(y, s) for s in p]) if metric == 'pooled' else within_auc(y, p, stations)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; use a fresh path with --out')
    y, years, stations, cache = load()
    with open(os.path.join(RUN, 'analysis.json'), encoding='utf-8') as fh:
        A = json.load(fh)
    with open(EXP75, encoding='utf-8') as fh:
        e75 = json.load(fh)['contrasts']
    res, seen = {'S': 15, 'contrasts': {}}, set()
    for fam, rows in A['families'].items():
        for key, arch in rows.items():
            if key in seen:
                continue
            seen.add(key)
            na, nb = key.split('-')
            a, b = probs(na, cache), probs(nb, cache)
            S = a.shape[0]
            shared = na in SHARED and nb in SHARED
            pairs = [(i, i) for i in range(S)] if shared else [(i, j) for i in range(S) for j in range(S)]
            out = {'family': fam, 'shared_seeds': shared, 'n_pairings': len(pairs)}
            for m in ('pooled', 'within'):
                fn = (lambda p, q: cluster_robust_delta(y, p, q, years)) if m == 'pooled' else \
                     (lambda p, q: cluster_robust_within_delta(y, p, q, stations, years))
                d1, v1 = [], []
                for i, j in pairs:
                    r = fn(a[i:i + 1], b[j:j + 1])
                    d1.append(r.delta); v1.append(r.se_cr2 ** 2)
                s2_1, vt_1 = float(np.var(d1, ddof=1)), float(np.mean(v1))
                ua, ub = seed_aucs(y, a, stations, m), seed_aucs(y, b, stations, m)
                s2_15 = float(np.var(ua - ub, ddof=1) / S) if shared else \
                    float(np.var(ua, ddof=1) / S + np.var(ub, ddof=1) / S)
                r15 = fn(a, b)
                assert abs(r15.delta - arch[m]['delta']) < 1e-9 and abs(r15.se_cr2 - arch[m]['se_cr2']) < 1e-9, key
                vt_15 = r15.se_cr2 ** 2
                row = dict(delta=r15.delta, se_cr2_1=float(np.sqrt(vt_1)), sd_seed_1=float(np.sqrt(s2_1)),
                           share_1=s2_1 / (s2_1 + vt_1), se_cr2_15=float(r15.se_cr2), sd_seed_15=float(np.sqrt(s2_15)),
                           share_15=s2_15 / (s2_15 + vt_15))
                if key in e75:
                    lo, hi = e75[key][m]['ci_cr2']; lo2, hi2 = e75[key][m]['ci_cr2_seeds']
                    row['share_15_from_exp75'] = 1 - ((hi - lo) / (hi2 - lo2)) ** 2
                    assert abs(row['share_15_from_exp75'] - row['share_15']) < 0.01, (key, m, row)
                out[m] = row
            res['contrasts'][key] = out
            print(key, {m: (round(out[m]['share_1'], 3), round(out[m]['share_15'], 3)) for m in ('pooled', 'within')},
                  flush=True)
    for m in ('pooled', 'within'):
        for k in ('share_1', 'share_15'):
            v = [c[m][k] for c in res['contrasts'].values()]
            res[f'range_{m}_{k}'] = [min(v), max(v)]
    with open(args.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(res, fh, indent=1)
    print({k: v for k, v in res.items() if k.startswith('range')})


if __name__ == '__main__':
    main()
