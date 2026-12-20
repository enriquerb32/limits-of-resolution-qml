#!/usr/bin/env python3
"""
exp95_wet_months.py - how often P60 is exceeded, by station and calendar month (1938-1996)
==========================================================================================
Not in any deposited plan; added after the results (review, 2026-12-11), to describe what the pooled threshold
P60 = 29.9 mm means at each station. Descriptive only: it reads the archived monthly panel and trains nothing.

From results/panel_v2_monthly.csv, the labeled months up to 1996 (label_ok, the 2,847 months that define P60) give
  * P60 recomputed as the 60th percentile of their label totals (must be 29.9 mm, as in the paper);
  * per station, the share of months above P60 and the mean number of such months per year (12 x share);
  * per station and calendar month, the share of months above P60.

  python code/local_experiments/exp95_wet_months.py
Output: results/local_exp95_wet_months.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PANEL = os.path.join(ROOT, 'results', 'panel_v2_monthly.csv')
OUT = os.path.join(ROOT, 'results', 'local_exp95_wet_months.json')
LAST_TRAIN_YEAR = 1996
P60_PAPER = 29.9


def main(out: str) -> None:
    if os.path.exists(out):
        raise SystemExit(f'{out} exists; use --out with a fresh path')
    df = pd.read_csv(PANEL, parse_dates=['fecha'])
    lab = df[(df['fecha'].dt.year <= LAST_TRAIN_YEAR) & df['label_ok'].astype(bool) & df['precip_label'].notna()].copy()
    p60 = float(np.quantile(lab['precip_label'], 0.60))
    assert round(p60, 1) == P60_PAPER, p60
    lab['wet'] = lab['precip_label'] > P60_PAPER
    lab['month'] = lab['fecha'].dt.month
    by_station = {
        str(st): {
            'n_months': int(len(g)),
            'share_wet': float(g['wet'].mean()),
            'wet_months_per_year': float(12 * g['wet'].mean()),
            'share_wet_by_calendar_month': {int(m): float(v) for m, v in g.groupby('month')['wet'].mean().items()},
        }
        for st, g in lab.groupby('ciudad')
    }
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    res = {
        'n_labeled_months': int(len(lab)),
        'p60_mm': p60,
        'threshold_mm': P60_PAPER,
        'stations': by_station,
        'source': os.path.relpath(PANEL, ROOT).replace(os.sep, '/'),
        'commit': commit,
    }
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2)
    for st, r in by_station.items():
        print(f"{st:12s} {r['n_months']:4d} months, {100 * r['share_wet']:.1f} % wet, "
              f"{r['wet_months_per_year']:.1f} wet months per year")
    print(f'P60 = {p60:.2f} mm from {len(lab)} labeled months -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    main(ap.parse_args().out)
