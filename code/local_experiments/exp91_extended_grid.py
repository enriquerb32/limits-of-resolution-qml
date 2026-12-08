#!/usr/bin/env python3
"""
exp91_extended_grid.py - calibration outside the simulated range: few clusters, low prevalence, one-class clusters, AUC 0.97
==========================================================================================================================
Not in a deposited plan; added after the results (reviewer request). The mechanism of benchres.calibrate_design (two
binormal scorers; cluster effects on the prevalence logit, shared and scorer-specific; scorer correlation 0.85) on a
generic design of K clusters of unequal size (gamma sizes with coefficient of variation 0.5, about 533 cases in all),
with 4,000 usable test sets per setting. Settings, each with independent clusters and with cluster effects
(tau_prevalence = tau_shared = 0.3, tau_specific = 0.15):

  K = 5, K = 8                        (prevalence 0.40, AUC 0.70, true differences 0 and 0.02)
  prevalence 0.05, prevalence 0.10    (K = 19)
  20 % of clusters without positives  (K = 19, prevalence 0.40 elsewhere)
  AUC 0.965                           (K = 19, true differences 0 and 0.005)

Procedures: DeLong (normal reference), CR1 with t(K - 1), CR2 with Bell-McCaffrey df, delete-one-cluster jackknife with
t(K - 1). Measures: coverage of the 95 % interval, false resolution (interval excludes zero at a true difference of 0)
and wrong sign (interval excludes zero on the wrong side at a positive difference). Test sets with fewer than two
cases of a class, or where leaving out one cluster leaves a single class (no jackknife), are redrawn and counted.

  python code/local_experiments/exp91_extended_grid.py [--reps 4000]
Output: results/local_exp91_extended_grid.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_delta, jackknife_delta  # noqa: E402
from benchres.calibration import Scenario, _Design  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp91_extended_grid.json')
N, CV = 533, 0.5
SETTINGS = [  # name, K, prevalence, share of clusters without positives, AUC, true differences
    ('K = 5', 5, 0.40, 0.0, 0.70, (0.0, 0.02)),
    ('K = 8', 8, 0.40, 0.0, 0.70, (0.0, 0.02)),
    ('prevalence 0.05', 19, 0.05, 0.0, 0.70, (0.0, 0.02)),
    ('prevalence 0.10', 19, 0.10, 0.0, 0.70, (0.0, 0.02)),
    ('20 % of clusters without positives', 19, 0.40, 0.2, 0.70, (0.0, 0.02)),
    ('AUC 0.965', 19, 0.40, 0.0, 0.965, (0.0, 0.005)),
]
SCENARIOS = [Scenario('independent clusters'), Scenario('cluster effects', 0.85, 0.3, 0.3, 0.15)]
PROCS = ('delong', 'cr1', 'cr2', 'jackknife')


def layout(k, prev, empty, seed):
    rng = np.random.default_rng(seed)
    sizes = np.maximum(2, np.round(rng.gamma(1 / CV**2, N / k * CV**2, k))).astype(int)
    clusters = np.repeat(np.arange(k), sizes)
    p = np.full(clusters.size, prev)
    n_empty = int(round(empty * k))
    if n_empty:
        p[np.isin(clusters, np.arange(n_empty))] = 1e-9   # these clusters never hold a positive
    return clusters, p, sizes


def run_cell(args):
    name, k, prev, empty, auc, delta, sc, reps, seed = args
    clusters, p, sizes = layout(k, prev, empty, seed)
    design = _Design(clusters, p, None, None)
    rng = np.random.default_rng(seed + 1)
    scale = float(np.sqrt(2.0)) * sc.score_sd
    mu = (scale * float(norm.ppf(auc + delta)), scale * float(norm.ppf(auc)))
    side = {q: [] for q in PROCS}
    cover = {q: [] for q in PROCS}
    redrawn, t0 = 0, time.time()
    q_k1, z = float(student_t.ppf(0.975, k - 1)), float(norm.ppf(0.975))
    while len(cover['cr2']) < reps:
        y, (a, b) = design.draw(rng, sc, mu)
        if not design.usable(y):
            redrawn += 1
            continue
        try:
            jk = jackknife_delta(y, a, b, clusters)
        except ValueError:
            redrawn += 1
            continue
        r = cluster_robust_delta(y, a, b, clusters)
        ci = {'delong': (r.delta - z * r.se_iid, r.delta + z * r.se_iid),
              'cr1': (r.delta - q_k1 * r.se_cr1, r.delta + q_k1 * r.se_cr1),
              'cr2': r.ci(0.95),
              'jackknife': (jk.delta - q_k1 * jk.se, jk.delta + q_k1 * jk.se)}
        for q, (lo, hi) in ci.items():
            cover[q].append(lo <= delta <= hi)
            side[q].append(int(lo > 0) - int(hi < 0))
    out = dict(setting=name, scenario=sc.name, K=k, prevalence=prev, empty_share=empty, auc=auc, delta=delta,
               reps=reps, redrawn=redrawn, n=int(clusters.size), sizes=sizes.tolist(),
               bm_df=float(r.df), mc_se=float(np.sqrt(0.95 * 0.05 / reps)), seconds=time.time() - t0)
    for q in PROCS:
        s = np.array(side[q])
        out[f'coverage_{q}'] = float(np.mean(cover[q]))
        out[f'resolved_{q}'] = float(np.mean(s != 0))
        out[f'wrong_sign_{q}'] = float(np.mean(s * np.sign(delta) < 0)) if delta else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=91)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f'{a.out} exists; use a fresh path with --out')
    cells = [(name, k, prev, empty, auc, d, sc, a.reps, a.seed + 100 * i)
             for i, (name, k, prev, empty, auc, deltas) in enumerate(SETTINGS) for sc in SCENARIOS for d in deltas]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_cell, cells):
            rows.append(r)
            print(f"{r['setting']:36s} {r['scenario']:20s} d={r['delta']:.3f} | cov DeLong {r['coverage_delong']:.3f} "
                  f"CR1 {r['coverage_cr1']:.3f} CR2 {r['coverage_cr2']:.3f} JK {r['coverage_jackknife']:.3f} | "
                  f"res CR2 {r['resolved_cr2']:.3f} wrong {r['wrong_sign_cr2']} | redrawn {r['redrawn']} "
                  f"df {r['bm_df']:.1f} {r['seconds']:.0f}s", flush=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(dict(config=dict(N=N, CV=CV, reps=a.reps, seed=a.seed,
                                   scenarios=[sc.__dict__ for sc in SCENARIOS]), rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
