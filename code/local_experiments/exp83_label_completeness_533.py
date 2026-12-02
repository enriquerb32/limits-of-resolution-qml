#!/usr/bin/env python3
"""
exp83_label_completeness_533.py - label completeness of the 533 test targets of the refit (review, not in the plan)
==================================================================================================================
exp47 (part B) counted missing days in the target months of the 529 test cases of the archived pipeline. The refit
(causal pipeline) has 533 test cases. This script repeats the count for the 533 targets, using the station and
month of each test row (results/refit_v3/test_rows.csv, in the order of the predictions) and the number of observed
days of the target month in the monthly panel built as in exp47 (labels use the precipitation record alone, so the
count does not depend on the imputation). If some targets have missing days, it recomputes the 15-seed mean pooled
AUC of every refit model on the complete-month rows.

  LOR_DATASET=v2 python code/local_experiments/exp83_label_completeness_533.py
Output: results/local_exp83_label_completeness_533.json (refuses to overwrite; use --out)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import dataset_v2  # noqa: E402
import trainonly_dataset as tds  # noqa: E402

from benchres import rank_auc  # noqa: E402

RAW_CSV = os.path.join(HERE, 'datos_limpios_multiestacion.csv')
REFIT = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp83_label_completeness_533.json')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; refusing to overwrite (use --out)')
    daily = pd.read_csv(RAW_CSV, index_col='fecha', parse_dates=['fecha'])  # as in exp47
    dataset_v2.CAUSAL = True
    agg = dataset_v2.agregar_mensual_v2(daily)
    rows = pd.read_csv(os.path.join(REFIT, 'test_rows.csv'), parse_dates=['fecha'])
    key = agg.reset_index().set_index(['ciudad', 'fecha'])
    dias = key.loc[list(zip(rows.ciudad, rows.fecha)), 'dias'].values
    label_ok = key.loc[list(zip(rows.ciudad, rows.fecha)), 'label_ok'].values.astype(bool)
    miss = rows['fecha'].dt.days_in_month.values - dias
    y = rows['y_te'].values.astype(int)
    comp = miss == 0
    auc = {}
    for f in sorted(glob.glob(os.path.join(REFIT, 'final_*_probs.npz'))):
        z = np.load(f)
        assert np.array_equal(z['y_te'].astype(int), y), f
        name = os.path.basename(f)[len('final_'):-len('_probs.npz')]
        auc[name] = dict(all=float(rank_auc(y, z['test']).mean()),
                         complete=float(rank_auc(y[comp], z['test'][:, comp]).mean()) if not comp.all() else None)
    res = dict(n=int(len(rows)), all_label_ok=bool(label_ok.all()),
               missing_days_hist={int(k): int(v) for k, v in pd.Series(miss).value_counts().sort_index().items()},
               test_rows_incomplete=int((miss > 0).sum()),
               test_negatives_incomplete=int(((miss > 0) & (y == 0)).sum()),
               incomplete_rows=rows.loc[miss > 0, ['ciudad', 'fecha', 'y_te']].astype(str).to_dict('records'),
               auc_all_vs_complete_rows=auc)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ('n', 'all_label_ok', 'missing_days_hist', 'test_rows_incomplete',
                                          'test_negatives_incomplete', 'incomplete_rows')}, indent=1))


if __name__ == '__main__':
    main()
