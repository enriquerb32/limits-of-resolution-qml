#!/usr/bin/env python3
"""
exp94_discrete_scores.py - calibration with discrete scores (ties), as the share score of EUPPBench
====================================================================================================
Not in any deposited plan; added after the results (review, 2026-12-09). F4 of EUPPBench changes its verdict when the
forecasts are ranked by the share of the 51 members below freezing, a score with 52 levels and many ties at zero
(F1 changes with the ensemble mean, which is continuous). Does CR2 stay calibrated with such scores?

Mechanism: exp91's (benchres.calibration, N = 533, K = 19 clusters of gamma sizes with CV 0.5, the two scenarios of
exp91), with each continuous score a mapped to a share of 51 members, round(51 Phi((a - m) / s)) / 51:
  * '52 levels': m, s the mean and SD of the scores in a pilot of 200 test sets; prevalence 0.40, AUC 0.70,
    true differences 0 and 0.02 (as the other rows of Table S19b);
  * '52 levels, 60 % at zero, AUC 0.965': m set so that 60 % of the pilot scores map to 0; prevalence 0.23 and
    AUC 0.965 (EUPPBench: 22.8 % frost, AUCs 0.97-0.98), true differences 0 and 0.005.
Discretizing changes the AUCs, so the true difference is recomputed: the mean, over 2,000 pairs of independent test
sets, of the difference of the AUCs that rank the positives of one against the negatives of the other (ties count
1/2), i.e. a positive and a negative from new, independent clusters, the estimand of benchres.calibrate_design. For
the continuous scores this reproduces the design difference (checked). With a true difference of 0 the two scorers
are exchangeable, so the truth is 0 exactly. Procedures and output as exp91 (DeLong, CR1 t(K-1), CR2, jackknife).

  python code/local_experiments/exp94_discrete_scores.py [--reps 4000]
Output: results/local_exp94_discrete_scores.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import exp91_extended_grid as e91  # noqa: E402
from benchres import cluster_robust_delta, jackknife_delta  # noqa: E402
from benchres.calibration import _Design  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp94_discrete_scores.json')
SETTINGS = [  # name, prevalence, AUC, share of scores at zero (None: centred), true differences
    ('52 levels', 0.40, 0.70, None, (0.0, 0.02)),
    ('52 levels, 60 % at zero, AUC 0.965', 0.23, 0.965, 0.60, (0.0, 0.005)),
]
PROCS = e91.PROCS
K = 19


def auc_cross(y1, a1, y2, a2):
    """AUC of the positives of one test set against the negatives of another (midranks for ties)."""
    p, n = a1[y1], a2[~y2]
    r = rankdata(np.concatenate([p, n]))
    return (r[:p.size].sum() - p.size * (p.size + 1) / 2) / (p.size * n.size)


def make_disc(design, rng, sc, mu, zero_share):
    pilot = np.concatenate([np.concatenate(design.draw(rng, sc, mu)[1]) for _ in range(200)])
    s = float(pilot.std())
    if zero_share is None:
        m = float(pilot.mean())
    else:  # share == 0 iff 51 Phi(x) < 0.5, i.e. x < Phi^-1(1/102)
        m = float(np.quantile(pilot, zero_share)) - norm.ppf(1 / 102) * s
    return lambda a: np.round(51 * norm.cdf((a - m) / s)) / 51, dict(m=m, s=s)


def truth_mc(design, rng, sc, mu, disc, pairs=2000):
    d_cont, d_disc = [], []
    while len(d_disc) < pairs:
        y1, (a1, b1) = design.draw(rng, sc, mu)
        y2, (a2, b2) = design.draw(rng, sc, mu)
        if not (design.usable(y1) and design.usable(y2)):
            continue
        d_cont.append(auc_cross(y1, a1, y2, a2) - auc_cross(y1, b1, y2, b2))
        d_disc.append(auc_cross(y1, disc(a1), y2, disc(a2)) - auc_cross(y1, disc(b1), y2, disc(b2)))
    return float(np.mean(d_cont)), float(np.mean(d_disc)), float(np.std(d_disc, ddof=1) / np.sqrt(pairs))


def run_cell(args):
    name, prev, auc, zero_share, delta, sc, reps, seed = args
    clusters, p, sizes = e91.layout(K, prev, 0.0, seed)
    design = _Design(clusters, p, None, None)
    rng = np.random.default_rng(seed + 1)
    scale = float(np.sqrt(2.0)) * sc.score_sd
    mu = (scale * float(norm.ppf(auc + delta)), scale * float(norm.ppf(auc)))
    disc, disc_par = make_disc(design, rng, sc, mu, zero_share)
    if delta == 0.0:
        truth, truth_cont, truth_se = 0.0, 0.0, 0.0
    else:
        truth_cont, truth, truth_se = truth_mc(design, rng, sc, mu, disc)
        assert abs(truth_cont - delta) < 0.002, (name, sc.name, truth_cont, delta)
    side = {q: [] for q in PROCS}
    cover = {q: [] for q in PROCS}
    ties, zeros = [], []
    redrawn, t0 = 0, time.time()
    q_k1, z = float(student_t.ppf(0.975, K - 1)), float(norm.ppf(0.975))
    while len(cover['cr2']) < reps:
        y, (a, b) = design.draw(rng, sc, mu)
        if not design.usable(y):
            redrawn += 1
            continue
        a, b = disc(a), disc(b)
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
            cover[q].append(lo <= truth <= hi)
            side[q].append(int(lo > 0) - int(hi < 0))
        zeros.append(float(np.mean(a == 0)))
        ties.append(1.0 - np.unique(a).size / a.size)
    out = dict(setting=name, scenario=sc.name, K=K, prevalence=prev, auc=auc, delta=delta, truth=truth,
               truth_continuous_check=truth_cont, truth_mc_se=truth_se, discretization=disc_par,
               share_scores_at_zero=float(np.mean(zeros)), share_tied=float(np.mean(ties)),
               reps=reps, redrawn=redrawn, n=int(clusters.size), sizes=sizes.tolist(), bm_df=float(r.df),
               mc_se=float(np.sqrt(0.95 * 0.05 / reps)), seconds=time.time() - t0)
    for q in PROCS:
        s = np.array(side[q])
        out[f'coverage_{q}'] = float(np.mean(cover[q]))
        out[f'resolved_{q}'] = float(np.mean(s != 0))
        out[f'wrong_sign_{q}'] = float(np.mean(s * np.sign(truth) < 0)) if delta else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--seed', type=int, default=94)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f'{a.out} exists; use a fresh path with --out')
    cells = [(name, prev, auc, zs, d, sc, a.reps, a.seed + 100 * i)
             for i, (name, prev, auc, zs, deltas) in enumerate(SETTINGS) for sc in e91.SCENARIOS for d in deltas]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_cell, cells):
            rows.append(r)
            print(f"{r['setting']:36s} {r['scenario']:20s} d={r['delta']:.3f} truth={r['truth']:.4f} | cov DeLong "
                  f"{r['coverage_delong']:.3f} CR1 {r['coverage_cr1']:.3f} CR2 {r['coverage_cr2']:.3f} JK "
                  f"{r['coverage_jackknife']:.3f} | zeros {r['share_scores_at_zero']:.2f} tied {r['share_tied']:.2f} "
                  f"| df {r['bm_df']:.1f} {r['seconds']:.0f}s", flush=True)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(dict(config=dict(N=e91.N, CV=e91.CV, K=K, reps=a.reps, seed=a.seed,
                                   scenarios=[sc.__dict__ for sc in e91.SCENARIOS]), rows=rows), fh, indent=1)


if __name__ == '__main__':
    main()
