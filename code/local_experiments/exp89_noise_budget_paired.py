#!/usr/bin/env python3
"""
exp89_noise_budget_paired.py - noise budget of one model's AUC and of the paired difference of two models (refit)
==================================================================================================================
Not in the deposited plan; added after the results (reviewer question: the estimand is a difference, and pairing
cancels test-sampling error but not seed variation). From archived predictions only (no refit).

Decomposition. A seed's own errors on individual cases appear twice: in the variance across seeds on the fixed test
set (s2) and in the CR2 (or DeLong, or block) standard error of a single run (SE1^2). Adding s2 + SE1^2 counts them
twice (first version of this script, commit b554649). With S seeds, SE1^2 the mean squared standard error of a single
run and SES^2 the squared standard error of the S-seed mean,
    V_int    = S/(S-1) (SE1^2 - SES^2)     a seed's own case-level errors, which averaging seeds removes,
    V_shared = (S SES^2 - SE1^2)/(S-1)     test-sampling error common to all seeds (floored at 0 and flagged),
    skill    = max(s2 - V_int, 0)          differences in skill between seeds,
with s2 the unbiased variance across seeds on the fixed test set (var(AUC_A) + var(AUC_B), ddof = 1, for independent
seeds; ddof = 1 over the paired seed differences for shared seeds). The variance of one run is s2 + V_shared and that
of the S-seed mean s2/S + V_shared; the seed share is the part that averaging seeds removes:
    one run: s2 / (s2 + V_shared),        S seeds: (s2/S) / (s2/S + V_shared).

  (a) one model's pooled AUC: SE from DeLong (iid) and from the calendar-year block bootstrap (B = 500, the resamples
      of exp68's noise budget), for the five models of Table S5;
  (b) the paired difference, CR2, both co-primary metrics, the three declared families. Single runs: all 15 x 15 seed
      pairings (i = i for shared seeds; 15 for the climatology, which has no seeds).
  (c) for every contrast of exp75 (Table S23): CR2 + seeds as used (SES^2 + s2/S) against the decomposition
      (s2/S + V_shared = SES^2 + s2/S - V_int/S): width ratio and whether the verdict on zero would change.

  python code/local_experiments/exp89_noise_budget_paired.py
Output: results/local_exp89_noise_budget_paired.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import (cluster_bootstrap_aucs, cluster_robust_delta, cluster_robust_within_delta,  # noqa: E402
                      delong_covariance, rank_auc, within_auc)

RUN = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp89_noise_budget_paired.json')
EXP75 = os.path.join(ROOT, 'results', 'local_exp75_cr2_plus_seeds.json')
SHARED = {'PureLSTM', 'QTL_FIXED', 'QTL_CLASSICAL', 'QTL_TENSOR1'}     # as in exp68
BUDGET_MODELS = ('RF', 'XGB', 'PureLSTM', 'LSTM_QNN', 'QTL_FIXED')     # Table S5 (a)
S = 15


def load():
    with open(os.path.join(RUN, 'test_rows.csv'), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r['y_te']) for r in rows])
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    t = np.load(os.path.join(RUN, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(t['y_te'].astype(int), y)
    return y, years, stations, {'RF': t['train_only_RF_probs'], 'XGB': t['train_only_XGB_probs']}


def climatology(y):
    """Month x station climatology of the test rows, as in exp68 (training-period frequencies)."""
    from exp28_labels_recalibration import climatology as clim
    from trainonly_dataset import build_dataset
    _, ds = build_dataset(os.path.join(HERE, 'datos_limpios_multiestacion.csv'), train_only=True, fix_et0_verano=True)
    assert np.array_equal(ds.y_te.numpy().astype(int), y)
    return clim(ds)[1][None, :]


def probs(name, cache):
    if name not in cache:
        z = np.load(os.path.join(RUN, f'final_{name}_probs.npz'))
        cache[name] = next(z[k] for k in z.files if z[k].ndim == 2 and z[k].shape[1] == 533)
    return cache[name]


def decompose(s2, se1_sq, ses_sq, n=S):
    v_int = n / (n - 1) * (se1_sq - ses_sq)
    v_shared_raw = (n * ses_sq - se1_sq) / (n - 1)
    v_shared = max(v_shared_raw, 0.0)
    return dict(s2=s2, se1_sq=se1_sq, ses_sq=ses_sq, v_int=v_int, v_shared=v_shared, v_shared_raw=v_shared_raw,
                v_shared_floored=bool(v_shared_raw < 0), skill=max(s2 - v_int, 0.0),
                share_1=s2 / (s2 + v_shared), share_S=(s2 / n) / (s2 / n + v_shared))


def seed_metric(y, p, stations, metric):
    return np.array([rank_auc(y, s) for s in p]) if metric == 'pooled' else within_auc(y, p, stations)


def single_model(y, years, P):
    out = {}
    for m in BUDGET_MODELS:
        p = P[m]
        auc, cov = delong_covariance(y, p)
        s2 = float(np.var(auc, ddof=1))
        iid = decompose(s2, float(np.mean(np.diag(cov))), float(cov.sum() / S ** 2))
        boot = cluster_bootstrap_aucs(y, p, years, n_boot=500, random_state=1)   # resamples of exp68
        blk = decompose(s2, float(np.mean(boot.var(0, ddof=1))), float(boot.mean(1).var(ddof=1)))
        out[m] = dict(mean=float(auc.mean()), sd_seed=float(np.sqrt(s2)), iid=iid, block=blk)
    return out


def paired(y, years, stations, a, b, shared, metric):
    fn = (lambda p, q: cluster_robust_delta(y, p, q, years)) if metric == 'pooled' else \
         (lambda p, q: cluster_robust_within_delta(y, p, q, stations, years))
    sa, sb = a.shape[0], b.shape[0]
    pairs = [(i, i) for i in range(sa)] if shared else [(i, j) for i in range(sa) for j in range(sb)]
    se1_sq = float(np.mean([fn(a[i:i + 1], b[j:j + 1]).se_cr2 ** 2 for i, j in pairs]))
    ua, ub = seed_metric(y, a, stations, metric), seed_metric(y, b, stations, metric)
    if shared:
        s2 = float(np.var(ua - ub, ddof=1))
    else:
        s2 = sum(float(np.var(u, ddof=1)) for u in (ua, ub) if u.size > 1)
    r = fn(a, b)
    out = decompose(s2, se1_sq, float(r.se_cr2 ** 2))
    out.update(delta=float(r.delta), df=float(r.df), se_cr2=float(r.se_cr2), n_pairings=len(pairs))
    return out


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
    cache['CLIM'] = climatology(y)
    assert abs(rank_auc(y, cache['CLIM'][0]) - A['auc']['CLIM']['pooled']) < 1e-12
    for m in BUDGET_MODELS:
        probs(m, cache)
    res = {'S': S, 'single_model': single_model(y, years, cache), 'paired': {}, 'cr2_plus_seeds': {}}

    declared = {k: f for f, rows in A['families'].items() for k in rows}
    table = {k: v for f in A['families'].values() for k, v in f.items()}
    table.update(A['secondary']); table.update(A['vs_climatology'])
    for key in sorted(set(declared) | set(e75), key=lambda k: (k not in declared, k)):
        na, nb = key.split('-')
        a, b = probs(na, cache), probs(nb, cache)
        shared = na in SHARED and nb in SHARED
        row = {'family': declared.get(key, 'secondary'), 'shared_seeds': shared}
        for m in ('pooled', 'within'):
            d = paired(y, years, stations, a, b, shared, m)
            assert abs(d['delta'] - table[key][m]['delta']) < 1e-9 and abs(d['se_cr2'] - table[key][m]['se_cr2']) < 1e-9
            row[m] = d
        res['paired'][key] = row
        if key in e75:
            c = {}
            for m in ('pooled', 'within'):
                d, q = row[m], float(student_t.ppf(0.975, row[m]['df']))
                used = np.sqrt(d['ses_sq'] + d['s2'] / S)
                lo2, hi2 = e75[key][m]['ci_cr2_seeds']
                assert abs(2 * q * used - (hi2 - lo2)) < 1e-9, (key, m)     # same interval as exp75
                corr = np.sqrt(d['s2'] / S + d['v_shared'])
                ci = [d['delta'] - q * corr, d['delta'] + q * corr]
                c[m] = dict(width_ratio=float(corr / used), ci_used=[lo2, hi2], ci_decomposed=ci,
                            excludes_zero_used=bool(lo2 > 0 or hi2 < 0), excludes_zero_decomposed=bool(ci[0] > 0 or ci[1] < 0))
            res['cr2_plus_seeds'][key] = c
        print(key, {m: (round(row[m]['share_1'], 3), round(row[m]['share_S'], 3), row[m]['v_shared_floored'])
                    for m in ('pooled', 'within')}, flush=True)

    for m in ('pooled', 'within'):
        for k in ('share_1', 'share_S'):
            v = [res['paired'][c][m][k] for c in declared]
            res[f'range_{m}_{k}'] = [min(v), max(v)]
    res['v_shared_floored'] = [f'{k}/{m}' for k, r in res['paired'].items() for m in ('pooled', 'within')
                               if r[m]['v_shared_floored']]
    res['cr2_plus_seeds_verdict_changes'] = [f'{k}/{m}' for k, c in res['cr2_plus_seeds'].items()
                                             for m in ('pooled', 'within')
                                             if c[m]['excludes_zero_used'] != c[m]['excludes_zero_decomposed']]
    with open(args.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(res, fh, indent=1)
    print({k: v for k, v in res.items() if k.startswith('range') or k in ('v_shared_floored', 'cr2_plus_seeds_verdict_changes')})


if __name__ == '__main__':
    main()
