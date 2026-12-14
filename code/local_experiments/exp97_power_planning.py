#!/usr/bin/env python3
"""
exp97_power_planning.py - power of the decision rule and a planning grid, asked by a software review (2026-12-12)
===============================================================================================================
Not in any deposited plan; added after the results. Nothing is refitted.

1. Power of the decision rule (a positive control of the inference). benchres.calibrate_design on the 533-case test
   design of the precipitation benchmark (years as clusters, stations as strata), with the mechanisms of the paper's
   calibration (exp48/exp71/exp78: AUC 0.66, scorer correlation 0.85, opposite station loadings) for the four
   scenarios with independent years, at true differences 0 to 0.08. Rates: the two-metric rule (CR2 on both metrics,
   same sign; resolved_both) and CR2 on the pooled AUC alone.
2. Planning grid (analytic, Sec. 7.2 of the paper). MDE of a paired AUC comparison with K clusters of m rows on
   average: Hanley-McNeil MDE for N = K m independent rows (prevalence 0.41, AUC 0.68, AUC correlation 0.75), times
   the square root of the design effect 1 + ((1 + CV^2) m - 1) rho (CV 0.5; benchres.design_effect), times
   (t_{0.975,K-1} + t_{0.80,K-1}) / 2.80 for a CR2 decision with K - 1 degrees of freedom.
3. Restarts. Each seed of the refit keeps the best of three starts by validation AUC (results/refit_v3/final_*.json,
   which store every start's validation AUC). Spread of the validation AUC across the 15 seeds when each keeps its
   chosen start, against keeping its first start: the effect of the restarts where the choice was made.

  python code/local_experiments/exp97_power_planning.py [--reps 2000]
Output: results/local_exp97_power_planning.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys

import numpy as np
from scipy.stats import norm, t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import Scenario, calibrate_design, design_effect, paired_mde_hanley_mcneil, stratum_base_rates  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp97_power_planning.json')
SIGNS = {'Alicante': 1.0, 'San_Javier': 1.0, 'Barcelona': -1.0, 'Valencia': -1.0}
SCENARIOS = [Scenario('independent'), Scenario('shared year effects', 0.85, 0.3, 0.3),
             Scenario('scorer-specific year effects', 0.85, 0.3, 0.3, 0.15),
             Scenario('year x station effects', 0.85, 0.3, 0.3, 0.0, 0.25)]
DELTAS = tuple(round(0.01 * k, 2) for k in range(9))
K_GRID = (8, 10, 12, 15, 19, 25, 30, 40, 50, 60, 80, 100)
M_GRID = (12, 24, 48)
RHO_GRID = (0.01, 0.05, 0.10)
CV = 0.5


def power(reps, seed):
    with open(os.path.join(ROOT, 'results', 'refit_v3', 'test_rows.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    years = np.array([r['year'] for r in rows])
    st = np.array([r['ciudad'] for r in rows])
    y = np.array([int(float(r['y_te'])) for r in rows])
    out = calibrate_design(years, stratum_base_rates(y, st), st, scenarios=SCENARIOS, auc=0.66, deltas=DELTAS,
                           stratum_signs=SIGNS, reps=reps, random_state=seed)
    return [{'scenario': r.scenario, 'delta': r.delta, 'rule': r.resolved_both, 'cr2_pooled': r.resolved_cr2,
             'coverage_cr2': r.coverage_cr2, 'mc_se': r.mc_se, 'reps': r.reps} for r in out]


def planning():
    grid = []
    for m in M_GRID:
        # cluster sizes with mean m and coefficient of variation CV (two sizes, half each), for benchres.design_effect
        sizes = np.array([m * (1 - CV), m * (1 + CV)])
        for rho in RHO_GRID:
            deff = design_effect(sizes, rho)
            assert abs(deff - (1 + ((1 + CV ** 2) * m - 1) * rho)) < 1e-9
            for k in K_GRID:
                base = paired_mde_hanley_mcneil(k * m, auc=0.68, prevalence=0.41, rho=0.75)
                t_factor = (student_t.ppf(0.975, k - 1) + student_t.ppf(0.80, k - 1)) / (norm.ppf(0.975) + norm.ppf(0.80))
                grid.append({'m': m, 'rho': rho, 'K': k, 'mde': base * np.sqrt(deff) * t_factor,
                             'mde_independent_rows': base})
    return grid


def restarts():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'refit_v3', 'final_*.json'))):
        d = json.load(open(f, encoding='utf-8'))
        fits = d['fits']
        chosen = [fit['starts'][fit['start_chosen']]['val_auc'] for fit in fits]
        best = [max(s['val_auc'] for s in fit['starts']) for fit in fits]
        assert chosen == best, d['model']  # the chosen start is the best by validation AUC
        first = [fit['starts'][0]['val_auc'] for fit in fits]
        out[d['model']] = {'starts': d['starts'], 'seeds': len(fits), 'sd_chosen': statistics.stdev(chosen),
                           'sd_first': statistics.stdev(first),
                           'ratio': statistics.stdev(chosen) / statistics.stdev(first)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=97)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f'{a.out} exists; refusing to overwrite (use --out)')
    res = {'config': {'reps': a.reps, 'seed': a.seed, 'auc': 0.66, 'scorer_correlation': 0.85, 'cv': CV,
                      'planning': {'auc': 0.68, 'prevalence': 0.41, 'auc_correlation': 0.75}},
           'power': power(a.reps, a.seed), 'planning': planning(), 'restarts': restarts()}
    ratios = [v['ratio'] for v in res['restarts'].values()]
    res['summary'] = {'restart_ratio_median': statistics.median(ratios), 'restart_ratio_range': [min(ratios), max(ratios)],
                      'restart_models': len(ratios)}
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    for d in DELTAS:
        r = [p for p in res['power'] if p['delta'] == d]
        print(f"delta {d:.2f}: rule {min(p['rule'] for p in r):.3f}-{max(p['rule'] for p in r):.3f}; "
              f"CR2 pooled {min(p['cr2_pooled'] for p in r):.3f}-{max(p['cr2_pooled'] for p in r):.3f}")
    print(json.dumps(res['summary'], indent=1))


if __name__ == '__main__':
    main()
