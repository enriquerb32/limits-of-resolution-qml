#!/usr/bin/env python3
"""
exp84_cancellation_refit.py - within/cross-station decomposition of the year-cluster variance on the refit
========================================================================================================
Not in the plan; added after the results, in review. The construction of exp37_cancellation.py (archived pipeline,
pooled AUC only; Table A5) applied to the refit predictions (results/refit_v3/, 533 test rows) and also to the
within-station AUC. No retraining: it reads the stored test probabilities and results/refit_v3/test_rows.csv.

For each contrast A - B and metric, d is the difference of the seed-averaged influence values (pooled DeLong, or the
within-station influence values of benchres). With S[u, s] the sum of d over year u and station s,
    sum_u (sum_s S[u, s])^2 = sum_{u,s} S[u, s]^2 + sum_u sum_{s != s'} S[u, s] S[u, s']
                              (within-station term)   (cross-station term)
A negative cross-station term means that the station contributions of a year partly cancel. The permutation null
permutes the year labels independently within each station (2,000 permutations, seed 0); perm_p_lower is the share
of permuted ratios at or below the observed one. Ratios here omit the small-sample factors of CR1 and DeLong.

  python code/local_experiments/exp84_cancellation_refit.py
Output: results/local_exp84_cancellation_refit.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres.auc import delong_components  # noqa: E402
from benchres.resampling import _within_components  # noqa: E402

R = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp84_cancellation_refit.json')
PAIRS = [('RF', 'XGB'), ('RF', 'PureLSTM'), ('RF', 'LSTM_QNN')]


def load():
    meta = pd.read_csv(os.path.join(R, 'test_rows.csv'))
    t = np.load(os.path.join(R, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    P = {'RF': t['train_only_RF_probs'], 'XGB': t['train_only_XGB_probs']}
    for m in ('PureLSTM', 'LSTM_QNN'):
        z = np.load(os.path.join(R, f'final_{m}_probs.npz'))
        assert (z['y_te'].astype(int) == meta.y_te.values).all(), m
        P[m] = z['test']
    assert (t['y_te'].astype(int) == meta.y_te.values).all()
    return meta, P


def decompose(d, yr, st, rng):
    stations = sorted(set(st))
    S = np.array([[d[(yr == k) & (st == s)].sum() for s in stations] for k in np.unique(yr)])
    within = float((S ** 2).sum())
    cross = float((S.sum(1) ** 2).sum() - within)
    vi = float((d ** 2).sum())

    def vcl(g):
        return float(sum(d[g == k].sum() ** 2 for k in np.unique(g)))

    ratio = (vcl(yr) / vi) ** 0.5
    rr = []
    for _ in range(2000):
        g = yr.copy()
        for s in stations:
            ix = np.where(st == s)[0]
            u = np.unique(yr[ix])
            mp = dict(zip(u, rng.permutation(u)))
            g[ix] = [mp[v] for v in yr[ix]]
        rr.append((vcl(g) / vi) ** 0.5)
    rr = np.array(rr)
    return dict(ratio_uncorrected=ratio, within_station_term=within, cross_station_term=cross,
                cross_over_within=cross / within, perm_p_lower=float((rr <= ratio).mean()),
                perm_median=float(np.median(rr)), perm_q05_q95=np.quantile(rr, [0.05, 0.95]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: refusing to overwrite')
    meta, P = load()
    y = meta.y_te.values.astype(bool)
    yr, st = meta.year.values, meta.ciudad.values

    def pooled(p):
        c = delong_components(y, p).seed_mean()
        out = np.empty(y.size)
        out[y] = (c.v10[0] - c.auc[0]) / y.sum()
        out[~y] = (c.v01[0] - c.auc[0]) / (~y).sum()
        return out

    def within(p):
        return _within_components(y, p, st)[1]

    res = dict(script='exp84_cancellation_refit.py', n_test=int(y.size), permutations=2000, perm_seed=0)
    for A, B in PAIRS:
        for metric, f in (('pooled', pooled), ('within', within)):
            r = decompose(f(P[A]) - f(P[B]), yr, st, np.random.default_rng(0))
            res[f'{A}-{B}/{metric}'] = r
            print(f'{A}-{B} {metric}: cross/within {r["cross_over_within"]:+.3f}, perm p {r["perm_p_lower"]:.3f}, '
                  f'ratio {r["ratio_uncorrected"]:.3f} (perm median {r["perm_median"]:.3f})', flush=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=1)


if __name__ == '__main__':
    main()
