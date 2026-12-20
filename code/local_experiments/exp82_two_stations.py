#!/usr/bin/env python3
"""
exp82_two_stations.py - refit v3: sensitivity of the declared families to the station mix (not in the plan)
============================================================================================================
Added after the results, outside the plan: the estimand of the first case study is the difference on new years with the
observed mix of stations, in which Alicante and Barcelona supply 82.7 % of the 533 test cases and Valencia and San
Javier contribute no test cases after 2011 and 2012. This script repeats the CR2 inference of
exp68_refit_v3_analysis.py for the 14 contrasts of the three declared families on the 441 test cases of Alicante and
Barcelona only (calendar-year clusters, 15-seed means, pooled and within-station AUC), with the joint p-value
max(p_pooled, p_within) (1 when the signs differ) and Holm within each family.

Reads only archived predictions: results/refit_v3/final_*_probs.npz, results/refit_v3/trees/
results_rerun_train_only_canonical_probs.npz and results/refit_v3/test_rows.csv (station and year of each test row,
in the order of the predictions). No model is retrained.
Output: results/local_exp82_two_stations.json (refuses to overwrite; use --out for a fresh path)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402

REFIT = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp82_two_stations.json')
KEEP = ('Alicante', 'Barcelona')
FAMILIES = {'classical': [('RF', 'XGB'), ('RF', 'PureLSTM'), ('XGB', 'PureLSTM')],
            'hybrid': [('RF', 'LSTM_QNN'), ('CTRL_LINEAR4D', 'LSTM_QNN'), ('PureLSTM', 'LSTM_QNN')],
            'interface': [(c, 'LSTM_QNN') for c in ('CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2', 'FOURIER3', 'FOURIER4',
                                                    'FOURIER_FULL1', 'FOURIER_FULL2', 'FOURIER_FULL4')]}
ALPHA = 0.05


def load():
    with open(os.path.join(REFIT, 'test_rows.csv'), newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r['y_te']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    years = np.array([int(r['year']) for r in rows])
    P = {}
    models = {m for fam in FAMILIES.values() for pair in fam for m in pair} - {'RF', 'XGB'}
    for m in sorted(models):
        z = np.load(os.path.join(REFIT, f'final_{m}_probs.npz'))
        assert np.array_equal(z['y_te'].astype(int), y), m
        P[m] = z['test']
    t = np.load(os.path.join(REFIT, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(t['y_te'].astype(int), y)
    P['RF'], P['XGB'] = t['train_only_RF_probs'], t['train_only_XGB_probs']
    return y, stations, years, P


def holm_adjusted(p):
    order = np.argsort(p)
    adj, running = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def metric(r):
    lo, hi = r.ci()
    return dict(delta=r.delta, se_cr2=r.se_cr2, df=r.df, ci_cr2=[lo, hi], p_cr2=r.p_value,
                resolved=bool(lo > 0 or hi < 0), ratio_cr1_iid=r.se_cr1 / r.se_iid)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; refusing to overwrite (use --out)')
    y_all, st_all, yr_all, P_all = load()
    keep = np.isin(st_all, KEEP)
    y, st, yr = y_all[keep], st_all[keep], yr_all[keep]
    P = {m: p[:, keep] for m, p in P_all.items()}
    res = dict(stations=list(KEEP), n=int(keep.sum()), n_all=int(y_all.size), years=int(np.unique(yr).size),
               share=float(keep.mean()), families={})
    for fam, pairs in FAMILIES.items():
        rows = {}
        for a, b in pairs:
            pooled = metric(cluster_robust_delta(y, P[a], P[b], yr))
            within = metric(cluster_robust_within_delta(y, P[a], P[b], st, yr))
            same = np.sign(pooled['delta']) == np.sign(within['delta'])
            both = pooled['resolved'] and within['resolved'] and same
            rows[f'{a}-{b}'] = dict(pooled=pooled, within=within,
                                    verdict='resolved' if both else (
                                        'metric-dependent' if pooled['resolved'] or within['resolved']
                                        else 'not resolved'),
                                    p_joint=float(max(pooled['p_cr2'], within['p_cr2'])) if same else 1.0)
        adj = holm_adjusted(np.array([v['p_joint'] for v in rows.values()]))
        for (k, v), p in zip(rows.items(), adj):
            v['p_joint_holm'] = float(p)
            v['resolved_joint_holm'] = bool(p < ALPHA)
        res['families'][fam] = rows
    res['resolved_after_holm'] = [k for f in res['families'].values() for k, v in f.items()
                                  if v['resolved_joint_holm']]
    res['resolved_individually'] = [k for f in res['families'].values() for k, v in f.items()
                                    if v['verdict'] == 'resolved']
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ('n', 'years', 'share', 'resolved_after_holm', 'resolved_individually')}))
    for fam, rows in res['families'].items():
        for k, v in rows.items():
            print(f"{fam:10s} {k:28s} pooled {v['pooled']['delta']:+.4f} p={v['pooled']['p_cr2']:.3f}  "
                  f"within {v['within']['delta']:+.4f} p={v['within']['p_cr2']:.3f}  "
                  f"{v['verdict']:16s} p_J,Holm={v['p_joint_holm']:.3f}")


if __name__ == '__main__':
    main()
