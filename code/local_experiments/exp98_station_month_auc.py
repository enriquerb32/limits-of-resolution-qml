#!/usr/bin/env python3
"""
exp98_station_month_auc.py - skill beyond the climatology in the precipitation benchmark (review, 2026-12-13)
=============================================================================================================
Not in any deposited plan; added after the results. Reads the saved refit predictions only: nothing is refitted.

A meteorology review asked for skill measured conditional on the climatology, since the within-station AUC still
rewards recognizing the seasonal cycle. The reference is the month x station climatology (training exceedance
frequency per station and calendar month; exp28_labels_recalibration.climatology), which is constant within a station
and calendar month, so its AUC over pairs of the same station and calendar month is exactly 0.5. For each of the six
models compared with the climatology (15-seed means of the refit, original pooled P60 label), this script computes
that within-station-and-month AUC and its CR2 difference from the climatology (calendar-year clusters,
Bell-McCaffrey df), with benchres.cluster_robust_within_delta and the station x calendar month as strata.

Strata with a single class contribute no pair and are left out (the package refuses them); the rows used and the
strata kept are reported. The archived pipeline gave 0.449-0.495 for the same statistic (supplement, Sec. S8).

  python code/local_experiments/exp98_station_month_auc.py
Output: results/local_exp98_station_month_auc.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_within_delta, within_auc  # noqa: E402

REFIT = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp98_station_month_auc.json')
# the six models of the comparison with the climatology (refit analysis.json, 'vs_climatology')
MODELS = ['RF', 'XGB', 'PureLSTM', 'CTRL_LINEAR4D', 'LSTM_QNN', 'QTL_FIXED']


def load():
    with open(os.path.join(REFIT, 'test_rows.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(float(r['y_te'])) for r in rows])
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    months = np.array([int(r['fecha'][5:7]) for r in rows])
    trees = np.load(os.path.join(REFIT, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(trees['y_te'].astype(int), y)
    probs = {'RF': trees['train_only_RF_probs'], 'XGB': trees['train_only_XGB_probs']}
    for m in MODELS[2:]:
        z = np.load(os.path.join(REFIT, f'final_{m}_probs.npz'))
        assert np.array_equal(z['y_te'].astype(int), y), m
        probs[m] = z['test']
    return y, years, stations, months, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; refusing to overwrite (use --out)')
    y, years, stations, months, probs = load()
    strata = np.array([f'{s}-{m:02d}' for s, m in zip(stations, months)])
    keep = np.zeros(y.size, dtype=bool)
    for s in np.unique(strata):
        idx = strata == s
        keep[idx] = 0 < y[idx].sum() < idx.sum()
    yk, gk, sk = y[keep], years[keep], strata[keep]
    clim = np.zeros(yk.size)               # constant within each stratum, as the climatology: AUC 0.5 there
    assert abs(float(within_auc(yk, clim, sk)[0]) - 0.5) < 1e-12
    res = {'n_rows': int(y.size), 'n_rows_used': int(keep.sum()), 'strata': int(np.unique(strata).size),
           'strata_used': int(np.unique(sk).size), 'years_used': int(np.unique(gk).size), 'models': {}}
    for m in MODELS:
        p = probs[m][:, keep]
        w = within_auc(yk, p, sk)
        r = cluster_robust_within_delta(yk, p, clim, sk, gk)
        lo, hi = r.ci()
        q = student_t.ppf(0.975, r.df) + student_t.ppf(0.80, r.df)
        res['models'][m] = {'auc_station_month': float(w.mean()), 'auc_seed_range': [float(w.min()), float(w.max())],
                            'delta_vs_climatology': r.delta, 'ci_cr2': [lo, hi], 'p_cr2': r.p_value, 'df': r.df,
                            'se_cr2': r.se_cr2, 'ratio_cr1_iid': r.se_cr1 / r.se_iid, 'mde_cr2': float(q * r.se_cr2),
                            'resolved_above': bool(lo > 0), 'resolved_below': bool(hi < 0)}
        print(f"{m:14s} AUC {w.mean():.3f} (seeds {w.min():.3f}-{w.max():.3f})  minus clim {r.delta:+.3f} "
              f"CR2 [{lo:+.3f},{hi:+.3f}] p={r.p_value:.3f} df={r.df:.1f} MDE {q * r.se_cr2:.3f}")
    a = [v['auc_station_month'] for v in res['models'].values()]
    res['summary'] = {'auc_range': [min(a), max(a)],
                      'p_range': [min(v['p_cr2'] for v in res['models'].values()),
                                  max(v['p_cr2'] for v in res['models'].values())],
                      'mde_range': [min(v['mde_cr2'] for v in res['models'].values()),
                                    max(v['mde_cr2'] for v in res['models'].values())],
                      'any_resolved_above': any(v['resolved_above'] for v in res['models'].values()),
                      'resolved_below': [k for k, v in res['models'].items() if v['resolved_below']]}
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ('n_rows_used', 'strata_used', 'years_used', 'summary')}, indent=1))


if __name__ == '__main__':
    main()
