#!/usr/bin/env python3
"""
export_refit_v3_test_rows.py - station, month, year and label of the 533 test rows of the refit, in prediction order
=====================================================================================================================
The prediction archives of results/refit_v3 (final_*_probs.npz and trees/) hold one column per test row but not the
station and the date of the row. The rows are sorted by date with an unstable sort, so the order of the stations
within a month cannot be read off the date. This script rebuilds the dataset of the run (it needs the raw daily
records, which are not redistributed), and checks the order before writing: the labels must equal those of every
archive, and every archived pooled and within-station CR2 result of analysis.json that has stored predictions must be
reproduced. The file was written after the run and is not listed in MANIFEST.sha256.

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/export_refit_v3_test_rows.py
Output: results/refit_v3/test_rows.csv (row, ciudad, fecha, year, y_te)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
V3 = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(V3, 'test_rows.csv')


def predictions():
    P, Y = {}, []
    for f in sorted(os.listdir(V3)):
        if f.startswith('final_') and f.endswith('_probs.npz'):
            z = np.load(os.path.join(V3, f))
            P[f[len('final_'):-len('_probs.npz')]] = z['test']; Y.append(z['y_te'])
    t = np.load(os.path.join(V3, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    P['RF'], P['XGB'] = t['train_only_RF_probs'], t['train_only_XGB_probs']; Y.append(t['y_te'])
    return P, Y


def check(d, P, Y):
    """Labels of every archive, and the CR2 results of every contrast with stored predictions."""
    from qml_resolution import cluster_robust_delta, cluster_robust_within_delta
    y, years, st = d['y_te'].values, d['year'].values, d['ciudad'].values
    assert all(np.array_equal(a.astype(int), y) for a in Y)
    A = json.load(open(os.path.join(V3, 'analysis.json'), encoding='utf-8'))
    rows = {k: v for f in A['families'].values() for k, v in f.items()}
    rows.update(A['secondary'])
    n = 0
    for k, v in rows.items():
        a, b = k.split('-')
        if a not in P or b not in P:
            print('no stored predictions:', k); continue
        for m, r in (('pooled', cluster_robust_delta(y, P[a], P[b], years)),
                     ('within', cluster_robust_within_delta(y, P[a], P[b], st, years))):
            for got, want in ((r.delta, v[m]['delta']), (r.se_cr2, v[m]['se_cr2']), (r.df, v[m]['df'])):
                assert abs(got - want) < 1e-9, (k, m, got, want)
        n += 1
    return n


def main():
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('needs LOR_DATASET=v2 and V2_CAUSAL=1')
    from trainonly_dataset import build_dataset
    _, ds = build_dataset(os.path.join(HERE, 'datos_limpios_multiestacion.csv'), train_only=True, fix_et0_verano=True)
    f = pd.to_datetime(pd.Series(ds.meta_te['fecha']))
    d = pd.DataFrame({'row': np.arange(f.size), 'ciudad': np.asarray(ds.meta_te['ciudad']).astype(str), 'fecha': f,
                      'year': f.dt.year, 'y_te': ds.y_te.numpy().astype(int)})
    assert len(d) == 533 and d['year'].nunique() == 19
    n = check(d, *predictions())
    d.to_csv(OUT, index=False, date_format='%Y-%m-%d', lineterminator='\n')
    print('wrote', OUT, len(d), 'rows; contrasts reproduced on both metrics:', n)


if __name__ == '__main__':
    main()
