#!/usr/bin/env python3
"""
exp69_archived_vs_refit_v3.py - refit v3 against the archived pipeline (plan v3, section 1: kept as sensitivity)
================================================================================================================
Runs in the v2 worktree, not in the clean refit worktree, because it reads the archived predictions of v2 (which the
date audit of the refit forbids there). Inputs: the archived v2 predictions (results/json/) and the refit v3 outputs
copied read-only from the refit worktree (--v3 <path to its results/>).

For every model present in both runs: the 15-seed mean pooled AUC on the 529 test windows the two pipelines share,
archived minus refit, with a calendar-year block bootstrap interval of that difference (B = 2,000); and the two
primary families under CR2 on the common rows for both runs, so that a reader can see which verdicts changed with the
causal pipeline and the new training budget together (the two changes are not separated here).

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/exp69_archived_vs_refit_v3.py --v3 ../lor-v3-refit/results
Output: results/local_exp69_archived_vs_refit_v3.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import cluster_bootstrap_delta, cluster_robust_delta, percentile_ci, rank_auc  # noqa: E402

R, J = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'results', 'json')
NEURAL = ['PureLSTM', 'LSTM_QNN', 'QTL_FIXED', 'CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2', 'FOURIER3', 'FOURIER4',
          'FOURIER_FULL1', 'FOURIER_FULL2', 'FROZEN_RANDOM', 'FROZEN_IDENTITY', 'QTL_CLASSICAL', 'QTL_TENSOR1']
ARCH_KEY = {'QTL_CLASSICAL': 'QTL_CLASSICAL', 'QTL_TENSOR1': 'QTL_TENSOR1'}
FAMILIES = {'classical': [('RF', 'XGB'), ('RF', 'PureLSTM'), ('XGB', 'PureLSTM')],
            'hybrid': [('RF', 'LSTM_QNN'), ('CTRL_LINEAR4D', 'LSTM_QNN'), ('PureLSTM', 'LSTM_QNN')]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--v3', required=True); a = ap.parse_args()
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('set LOR_DATASET=v2 and V2_CAUSAL=1 (the causal dataset gives the order of the v3 rows)')
    from trainonly_dataset import build_dataset
    _, ds = build_dataset(os.path.join(HERE, 'datos_limpios_multiestacion.csv'), train_only=True, fix_et0_verano=True)
    keys = list(zip(np.asarray(ds.meta_te['ciudad']).astype(str),
                    pd.to_datetime(pd.Series(ds.meta_te['fecha'])).dt.strftime('%Y-%m-%d')))
    y3 = ds.y_te.numpy().astype(int)
    meta = pd.read_csv(os.path.join(R, 'test_meta.csv'))
    pos = {k: i for i, k in enumerate(keys)}
    ib = np.array([pos[k] for k in zip(meta.ciudad, meta.fecha.str[:10])])
    years = pd.to_datetime(meta.fecha).dt.year.values
    core = np.load(os.path.join(J, 'results_core_hybrids_controls_fixet0_p60_28.1_probs.npz'))
    trees = np.load(os.path.join(J, 'results_rerun_train_only_canonical_probs.npz'))
    ya = core['y_te'].astype(int)
    assert np.array_equal(ya, y3[ib]), 'labels of the common rows differ'
    A = {k[:-6]: core[k] for k in core.files if k.endswith('_probs')}
    A.update(RF=trees['train_only_RF_probs'], XGB=trees['train_only_XGB_probs'])
    V = {}
    for m in NEURAL:
        z = np.load(os.path.join(a.v3, 'refit_v3', f'final_{m}_probs.npz'))
        assert np.array_equal(z['y_te'], y3), m
        V[m] = z['test'][:, ib]
    t3 = np.load(os.path.join(a.v3, 'json', 'results_rerun_train_only_canonical_probs.npz'))
    V.update(RF=t3['train_only_RF_probs'][:, ib], XGB=t3['train_only_XGB_probs'][:, ib])
    out = dict(n_common=int(ib.size), n_refit=int(y3.size), models={}, families={})
    for m in V:
        k = ARCH_KEY.get(m, m)
        if k not in A:
            print('not in the archive:', m); continue
        reps = cluster_bootstrap_delta(ya, A[k], V[m], years, n_boot=2000, random_state=0)
        out['models'][m] = dict(archived=float(rank_auc(ya, A[k]).mean()), refit=float(rank_auc(ya, V[m]).mean()),
                                delta=float(rank_auc(ya, A[k]).mean() - rank_auc(ya, V[m]).mean()),
                                ci95_year_block=list(percentile_ci(reps)))
        print(f"{m:16s} archived {out['models'][m]['archived']:.4f} refit {out['models'][m]['refit']:.4f} "
              f"diff {out['models'][m]['delta']:+.4f}", flush=True)
    for run, P in (('archived', A), ('refit_v3', V)):
        out['families'][run] = {}
        for fam, pairs in FAMILIES.items():
            for x, z in pairs:
                r = cluster_robust_delta(ya, P[x], P[z], years); lo, hi = r.ci()
                out['families'][run][f'{x}-{z}'] = dict(delta=r.delta, ci_cr2=[lo, hi], p_cr2=r.p_value,
                                                        resolved=bool(lo > 0 or hi < 0))
    json.dump(out, open(os.path.join(R, 'local_exp69_archived_vs_refit_v3.json'), 'w'), indent=1)
    print(json.dumps(out['families'], indent=1))


if __name__ == '__main__':
    main()
