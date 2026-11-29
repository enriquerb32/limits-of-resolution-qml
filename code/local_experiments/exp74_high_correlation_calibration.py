#!/usr/bin/env python3
"""
exp74_high_correlation_calibration.py - is CR2 calibrated where the fitted models are? (highly correlated scorers)
=====================================================================================================================
Not in the deposited plan. The scorers of exp48/exp71 have a paired standard error of the pooled AUC difference of
0.013-0.018; the fitted models of the refit have 0.003-0.009 (15-seed means), because they are much more correlated.
This script repeats exp71 (same test mask, 533 station-months and 19 years, same mechanism and scenarios, CR2 and DeLong
on both metrics and the intersection-union rule) with the correlation of the two scorers raised from 0.85 to
RHO = 0.93, 0.97 and 0.99. Every term that differs between the two scorers (scorer-specific year and year x station
effects, and the base-rate term of the dipole scenario) is multiplied by sqrt((1 - rho) / (1 - 0.85)), so that the
balance between dependent and independent noise of the DIFFERENCE is that of exp71 and only its size changes.
True differences: 0 and DELTA = 0.01 AUC.

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/exp74_high_correlation_calibration.py [--reps 4000] [--jobs 6]
Output: results/local_exp74_high_correlation_calibration.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import exp48_primary_calibration as e48  # noqa: E402
import exp71_within_calibration as e71  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp74_high_correlation_calibration.json')
RHO, RHO_REF, DELTA = (0.93, 0.97, 0.99), 0.85, 0.01


def scaled(sc, rho):
    f = float(np.sqrt((1 - rho) / (1 - RHO_REF)))
    return dict(sc, rho=rho, tm=sc['tm'] * f, tc=sc['tc'] * f, **({'beta': sc['beta'] * f} if 'beta' in sc else {}))


def cell(args):
    mask, sc, rho, delta, reps, seed = args
    r = e71.run_cell(np.random.default_rng(seed), mask, scaled(sc, rho), delta, reps)
    return dict(r, rho=rho)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000); ap.add_argument('--seed', type=int, default=74)
    ap.add_argument('--jobs', type=int, default=6); ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    m = e71.refit_mask()
    mask = e71.mask_dict(m)
    mask['station'] = np.asarray(mask['station'], dtype='U20')
    grid = [(sc, rho, d) for sc in e48.SCENARIOS for rho in RHO for d in (0.0, DELTA)]
    seeds = np.random.SeedSequence(a.seed).spawn(len(grid))
    t0, rows = time.time(), []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(cell, [(mask, *g, a.reps, s) for g, s in zip(grid, seeds)]):
            rows.append(r)
            print(f"{r['scenario']:26s} rho={r['rho']} d={r['delta_design']:.2f} | SE {r['mean_se_cr2']['pooled']:.4f} "
                  f"{r['mean_se_cr2']['within']:.4f} | cov pooled {r['coverage']['pooled']['cr2_bm']:.3f} "
                  f"(DeLong {r['coverage']['pooled']['delong']:.3f}) within {r['coverage']['within']['cr2_bm']:.3f} "
                  f"| IU {r['iu_resolved']:.3f} wrong/null {r['iu_resolved_wrong_or_null']:.3f} | {time.time() - t0:.0f}s", flush=True)
    with open(a.out, 'w', newline='\n') as fh:
        json.dump(dict(config=dict(reps=a.reps, seed=a.seed, rho=RHO, rho_ref=RHO_REF, delta=DELTA), design=dict(rows=len(m)),
                       scenarios=e48.SCENARIOS, rows=rows, minutes=(time.time() - t0) / 60), fh, indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
