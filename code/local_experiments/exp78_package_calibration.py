#!/usr/bin/env python3
"""
exp78_package_calibration.py - does qml_resolution.calibrate_design reproduce the calibrations of the paper?
=====================================================================================================================
Not in the deposited plan. The package function is run on the two masks of the paper with their mechanisms:
  pooled : the 529 archived test cases, scenarios of exp48 (AUC 0.66, rho 0.85, opposite station loadings), against
           results/local_exp48_primary_calibration.json (600 replications per cell);
  refit  : the 533 cases of the refit, same scenarios plus the within-station AUC and the two-metric rule, against
           results/local_exp71_within_calibration.json (4,000 replications per cell).
The prevalence dipole with a base-rate scorer is not a mechanism of the package function and is left out. Also timed:
the default call on the 533-case mask (1,000 replications per cell).

  python code/local_experiments/exp78_package_calibration.py [--reps 4000]
Output: results/local_exp78_package_calibration.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import Scenario, calibrate_design, stratum_base_rates  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp78_package_calibration.json')
SIGNS = {'Alicante': 1.0, 'San_Javier': 1.0, 'Barcelona': -1.0, 'Valencia': -1.0}
SCENARIOS = [Scenario('iid'), Scenario('shared', 0.85, 0.3, 0.3), Scenario('specific', 0.85, 0.3, 0.3, 0.15),
             Scenario('station_year', 0.85, 0.3, 0.3, 0.0, 0.25),
             Scenario('specific_ar1', 0.85, 0.3, 0.3, 0.15, 0.0, 0.5),
             Scenario('station_year_specific_ar1', 0.85, 0.3, 0.3, 0.15, 0.25, 0.5)]


def mask(path, year):
    with open(path, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    return (np.array([int(year(r)) for r in rows]), np.array([r['ciudad'] for r in rows]),
            np.array([int(r['y_te']) for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=78)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    res = {'config': {'reps': a.reps, 'seed': a.seed}}
    masks = {'pooled': mask(os.path.join(ROOT, 'results', 'test_meta.csv'), lambda r: r['fecha'][:4]),
             'refit': mask(os.path.join(ROOT, 'results', 'refit_v3', 'test_rows.csv'), lambda r: r['year'])}
    for name, (years, st, y) in masks.items():
        t0 = time.time()
        rows = calibrate_design(years, stratum_base_rates(y, st), st, scenarios=SCENARIOS, auc=0.66, stratum_signs=SIGNS,
                                reps=a.reps, random_state=a.seed)
        res[name] = {'n': int(y.size), 'rows': [asdict(r) for r in rows]}
        for r in rows:
            print(f'{name:7s} {r.scenario:26s} d={r.delta:.2f} CR2 {r.coverage_cr2:.3f} DeLong {r.coverage_delong:.3f} '
                  f'within {r.coverage_cr2_within:.3f} both {r.resolved_both:.3f} q05 {r.ratio_q05:.3f}', flush=True)
        print(f'{time.time() - t0:.0f} s', flush=True)
    years, st, y = masks['refit']
    t0 = time.time()
    n_def = len(calibrate_design(years, y.mean(), reps=1000))
    t1 = time.time()
    n_str = len(calibrate_design(years, stratum_base_rates(y, st), st, ordered=True, reps=1000))
    res['timing_s'] = {'default': t1 - t0, 'default_cells': n_def, 'with_strata': time.time() - t1, 'strata_cells': n_str}
    print(res['timing_s'])
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
