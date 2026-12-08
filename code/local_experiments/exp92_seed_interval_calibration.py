#!/usr/bin/env python3
"""
exp92_seed_interval_calibration.py - calibration of CR2 + seeds without counting seeds' case-level errors twice
=============================================================================================================
Not in the deposited plan; added after the results (review, 2026-12-09). exp73 calibrated CR2 + seeds,
    SE^2 = SES^2 + s2/S,
which counts each seed's own case-level errors twice (exp89). The decomposition of multi-reader ROC studies
(Obuchowski & Rockette 1995; Hillis 2007), with seeds as readers, removes the overlap:
    V_int = S/(S-1) (SE1^2 - SES^2)          (exp89; SE1^2: mean squared CR2 SE of single-run differences)
    corrected:          SE^2 = SES^2 + (s2 - V_int)/S          (the form of exp89 (c))
    corrected, floored: SE^2 = SES^2 + max(s2 - V_int, 0)/S    (Hillis's truncation of the seed variance at 0)
with the t quantile of CR2's Bell-McCaffrey df, as for CR2 + seeds. If SE^2 < SES^2 (possible unfloored), SE = SES.

Mechanism: exp73's (529-case design, 19 years, scorer AUC 0.66 and 0.66 + delta, S = 15 independent seeds per model,
seed skill SD in AUC 0, 0.010, 0.020), with the share r of a seed's non-shared case noise that is common to all its
seeds set to 0.9 (exp73), 0.5 and 0 (all of it seed-specific). The refit's budget (Table S5b: seed case errors
0.008-0.018 against shared sampling 0.002-0.012) lies towards r = 0.5-0. Scenarios: the five of exp73.
SE1^2 is estimated from the 15 pairings (i, i) of seed i of A with seed i of B; for independent seeds these are 15
random pairings, an unbiased estimate of the mean over all 225 that exp89 uses on the refit (noisier, so if anything
this check is harsher on the corrected intervals).

Decision rule, fixed before the run: the corrected interval replaces CR2 + seeds in the paper and in benchres 2.4.0
if its coverage is at least 0.94 in every cell of the scenarios in which CR2 itself is calibrated (iid, specific,
station_year, specific_ar1), on both metrics, for both true differences, every r and every skill SD. Variant: the
floored form, unless only the unfloored one passes. The regime 'station_year_specific_ar1', where no procedure that
clusters by single years is calibrated (Sec. 4.1), is reported but does not enter the rule.

  python code/local_experiments/exp92_seed_interval_calibration.py [--reps 2000] [--jobs 6]
Output: results/local_exp92_seed_interval_calibration.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import exp48_primary_calibration as e48  # noqa: E402
import exp73_two_way_calibration as e73  # noqa: E402
from benchres import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp92_seed_interval_calibration.json')
S = e73.S
R_GRID = (0.9, 0.5, 0.0)
NAMES = e73.NAMES
RULE_SCENARIOS = ('iid', 'specific', 'station_year', 'specific_ar1')
METHODS = ('cr2', 'cr2_plus_seeds', 'corrected', 'corrected_floored')


def simulate(rng, st, yr, p_station, mu, sc, sigma, r_common):
    """exp73.simulate with the common share r of each seed's non-shared case noise as a parameter."""
    K, N = int(yr.max()) + 1, yr.size
    a, w, vA, vB, eA, eB = e48.ar1(rng, K, sc['phi'], 6)
    lam = np.array([e48.LAMBDA[s] for s in st])
    y = (rng.random(N) < expit(logit(np.array([p_station[s] for s in st])) + sc['tp'] * a[yr])).astype(int)
    z, out = rng.standard_normal(N), []
    for m, v, eta in ((mu[0], vA, eA), (mu[1], vB, eB)):
        h, q = rng.standard_normal(N), rng.standard_normal((S, N))
        e = np.sqrt(sc['rho']) * z + np.sqrt(1 - sc['rho']) * (np.sqrt(r_common) * h + np.sqrt(1 - r_common) * q)
        skill = m + sigma * rng.standard_normal((S, 1))
        out.append(skill * y + e + sc['ts'] * w[yr] + sc['tm'] * v[yr] + sc['tc'] * lam * eta[yr])
    return y, out[0], out[1]


def run_cell(args):
    sc, delta, seed_sd, r_common, reps, seed = args
    rng = np.random.default_rng(seed)
    m = e73.mask(); st, yr = m['station'], m['year']
    c = np.sqrt(2 * (1 + sc['ts'] ** 2 + sc['tm'] ** 2 + sc['tc'] ** 2))
    sig = e73.sigma_for(seed_sd, c)
    cc = np.sqrt(c ** 2 + sig ** 2)
    mu = (cc * norm.ppf(e73.BASE_AUC + delta), cc * norm.ppf(e73.BASE_AUC))
    truth = float(norm.cdf(mu[0] / cc) - norm.cdf(mu[1] / cc))
    fns = {'pooled': lambda a, b: cluster_robust_delta(y, a, b, yr),
           'within': lambda a, b: cluster_robust_within_delta(y, a, b, st, yr)}
    cov = {k: {q: 0 for q in METHODS} for k in fns}
    rej = {k: {q: 0 for q in METHODS} for k in fns}
    width = {k: {q: 0.0 for q in METHODS} for k in fns}
    neg_skill = {k: 0 for k in fns}
    used = 0
    while used < reps:
        y, A, B = simulate(rng, st, yr, m['p_station'], mu, sc, sig, r_common)
        if any(y[st == s].min() == y[st == s].max() for s in np.unique(st)):
            continue
        used += 1
        for k, fn in fns.items():
            r = fn(A, B)
            ses2 = r.se_cr2 ** 2
            se1_sq = float(np.mean([fn(A[i:i + 1], B[i:i + 1]).se_cr2 ** 2 for i in range(S)]))
            if k == 'pooled':
                from benchres import rank_auc
                ua = np.array([rank_auc(y, s) for s in A]); ub = np.array([rank_auc(y, s) for s in B])
            else:
                from benchres import within_auc
                ua, ub = within_auc(y, A, st), within_auc(y, B, st)
            assert abs(r.delta - (ua.mean() - ub.mean())) < 1e-9
            s2 = float(np.var(ua, ddof=1) + np.var(ub, ddof=1))
            v_int = S / (S - 1) * (se1_sq - ses2)
            neg_skill[k] += s2 - v_int < 0
            se = dict(cr2=np.sqrt(ses2), cr2_plus_seeds=np.sqrt(ses2 + s2 / S),
                      corrected=np.sqrt(max(ses2 + (s2 - v_int) / S, ses2)),
                      corrected_floored=np.sqrt(ses2 + max(s2 - v_int, 0.0) / S))
            q = float(student_t.ppf(0.975, r.df))
            for meth, s in se.items():
                lo, hi = r.delta - q * s, r.delta + q * s
                cov[k][meth] += lo <= truth <= hi
                rej[k][meth] += lo > 0 or hi < 0
                width[k][meth] += 2 * q * s
    f = lambda d: {k: {q: v / used for q, v in x.items()} for k, x in d.items()}  # noqa: E731
    return dict(scenario=sc['name'], delta=delta, seed_sd_design=seed_sd, r_common=r_common, truth=truth, reps=used,
                coverage=f(cov), rejection=f(rej), mean_width=f(width),
                share_negative_skill={k: v / used for k, v in neg_skill.items()},
                mc_se_coverage=float(np.sqrt(0.05 * 0.95 / used)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=92)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    sc_by = {s['name']: s for s in e48.SCENARIOS}
    grid = [(sc_by[n], d, sd, r) for n in NAMES for r in R_GRID for sd in e73.SEED_SD for d in (0.0, 0.02)]
    seeds = np.random.SeedSequence(a.seed).spawn(len(grid))
    t0, rows = time.time(), []
    with ProcessPoolExecutor(a.jobs) as ex:
        for row in ex.map(run_cell, [(sc, d, sd, r, a.reps, s) for (sc, d, sd, r), s in zip(grid, seeds)]):
            rows.append(row)
            print(f"{row['scenario']:26s} r={row['r_common']:.1f} sd={row['seed_sd_design']:.3f} d={row['delta']:.2f} | "
                  + ' '.join(f"{k[0]}:{q} {row['coverage'][k][q]:.3f}" for k in ('pooled', 'within') for q in METHODS)
                  + f" | {time.time() - t0:.0f}s", flush=True)
    rule = [r for r in rows if r['scenario'] in RULE_SCENARIOS]
    summary = {meth: dict(min_coverage_rule=min(r['coverage'][k][meth] for r in rule for k in ('pooled', 'within')),
                          max_coverage_rule=max(r['coverage'][k][meth] for r in rule for k in ('pooled', 'within')))
               for meth in METHODS}
    passes = {meth: summary[meth]['min_coverage_rule'] >= 0.94 for meth in ('corrected', 'corrected_floored')}
    decision = ('corrected_floored' if passes['corrected_floored'] else
                'corrected' if passes['corrected'] else 'keep cr2_plus_seeds')
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(dict(config=dict(reps=a.reps, seed=a.seed, S=S, r_grid=R_GRID, seed_sd=e73.SEED_SD,
                                   rule_scenarios=RULE_SCENARIOS, threshold=0.94),
                       scenarios=[sc_by[n] for n in NAMES], rows=rows, summary=summary, passes=passes,
                       decision=decision, minutes=(time.time() - t0) / 60), fh, indent=1)
    print(json.dumps(dict(summary=summary, passes=passes, decision=decision), indent=1))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
