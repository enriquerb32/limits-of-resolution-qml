#!/usr/bin/env python3
"""
exp73_two_way_calibration.py - calibration of the years x seeds bootstrap interval
=====================================================================================================================
Not in the deposited plan. The paper supports a statement about a TRAINING PROCEDURE only when the interval that
resamples years and seeds excludes zero, but exp48/exp71 calibrated CR2, which holds the fitted models fixed. This
script checks the years x seeds percentile interval against a known truth, on both co-primary metrics.

Truth: the difference, for new independent years, of the AUCs of the two procedures averaged over ALL training seeds.

Mechanism: that of exp48 (same rows, year effects and parameters; scorer AUC 0.66 and 0.66 + delta) with S = 15 seeds per
model. Seed s of model k scores
    S_{k,s} = (mu_k + sigma g_{k,s}) y + e_{k,s} + tau_s w_u + tau_m v_{k,u} + tau_c lambda_s eta_{k,u},   g ~ N(0, 1),
so that seeds differ in skill (sigma) and in case noise: e_{k,s} = sqrt(rho) z + sqrt(1-rho) (sqrt(r) h_k +
sqrt(1-r) q_{k,s}), all standard normal, r = 0.9. Seeds of the two models are independent. Positives and negatives of
the population come from different years, so the seed-averaged AUC of model k for new years is analytic,
    E_g Phi((mu_k + sigma g) / c) = Phi(mu_k / sqrt(c^2 + sigma^2)),    c^2 = 2 (1 + tau_s^2 + tau_m^2 + tau_c^2),
for the pooled and for the within-station AUC alike (exp71). sigma is set so that the AUC of a seed varies with the
skill SD given in SEED_SD (0: no skill variation; 0.010 and 0.020 AUC, around and above the 0.003-0.013 of the refit).

Procedures (95 %): years x seeds percentile bootstrap (the one of the paper); year-only percentile bootstrap; CR2 with
Bell-McCaffrey df on the seed means (conditions on the fitted models); and, as a candidate not used in the paper, CR2
with the seed variance of the two means added to its variance, t quantile of the same df.
The bootstrap draws are the same for both metrics; for the within-station AUC a draw in which a drawn station has one
class only is dropped, as in exp68.

  python code/local_experiments/exp73_two_way_calibration.py [--reps 1000] [--B 499] [--jobs 6]
Output: results/local_exp73_two_way_calibration.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import exp48_primary_calibration as e48  # noqa: E402
from qml_resolution import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp73_two_way_calibration.json')
S, R_COMMON, BASE_AUC = 15, 0.9, 0.66
SEED_SD = (0.0, 0.010, 0.020)
NAMES = ('iid', 'specific', 'station_year', 'specific_ar1', 'station_year_specific_ar1')
METHODS = ('years_seeds', 'years_only', 'cr2', 'cr2_plus_seeds')


def mask():
    m = pd.read_csv(e48.META, parse_dates=['fecha'])
    _, yr = np.unique(m['fecha'].dt.year.values, return_inverse=True)
    return dict(station=np.asarray(m['ciudad'], dtype='U20'), year=yr, p_station=m.groupby('ciudad')['y_te'].mean().to_dict())


def sigma_for(sd_auc, c):
    """Skill SD in score units that moves the AUC by sd_auc (first order, at the base AUC)."""
    return sd_auc * c / norm.pdf(norm.ppf(BASE_AUC))


def simulate(rng, st, yr, p_station, mu, sc, sigma):
    K, N = int(yr.max()) + 1, yr.size
    a, w, vA, vB, eA, eB = e48.ar1(rng, K, sc['phi'], 6)
    lam = np.array([e48.LAMBDA[s] for s in st])
    y = (rng.random(N) < expit(logit(np.array([p_station[s] for s in st])) + sc['tp'] * a[yr])).astype(int)
    z, out = rng.standard_normal(N), []
    for m, v, eta in ((mu[0], vA, eA), (mu[1], vB, eB)):
        h, q = rng.standard_normal(N), rng.standard_normal((S, N))
        e = np.sqrt(sc['rho']) * z + np.sqrt(1 - sc['rho']) * (np.sqrt(R_COMMON) * h + np.sqrt(1 - R_COMMON) * q)
        skill = m + sigma * rng.standard_normal((S, 1))
        out.append(skill * y + e + sc['ts'] * w[yr] + sc['tm'] * v[yr] + sc['tc'] * lam * eta[yr])
    return y, out[0], out[1]


def pair_counts(y, mat, yr, st, K):
    """Mann-Whitney counts U[s, g, h] (positive of year g above negative of year h): pooled and same-station pairs."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    Gp, Gn = np.eye(K)[yr[pos]], np.eye(K)[yr[neg]]
    same = (st[pos][:, None] == st[neg][None, :]).astype(float)
    U, W = np.empty((len(mat), K, K)), np.empty((len(mat), K, K))
    for s, row in enumerate(mat):
        c = (row[pos][:, None] > row[neg][None, :]).astype(float)
        U[s] = Gp.T @ c @ Gn; W[s] = Gp.T @ (c * same) @ Gn
    return U, W, Gp.T @ np.ones((len(pos), len(neg))) @ Gn, Gp.T @ same @ Gn


def boot_aucs(U, D, C):
    """AUC of every seed on every draw; C: (B, K) cluster counts."""
    return np.einsum('bg,sgh,bh->bs', C, U, C, optimize=True) / np.einsum('bg,gh,bh->b', C, D, C, optimize=True)[:, None]


def run_cell(args):
    sc, delta, seed_sd, reps, B, seed = args
    rng = np.random.default_rng(seed)
    m = mask(); st, yr, K = m['station'], m['year'], int(m['year'].max()) + 1
    c = np.sqrt(2 * (1 + sc['ts'] ** 2 + sc['tm'] ** 2 + sc['tc'] ** 2))
    sig = sigma_for(seed_sd, c)
    cc = np.sqrt(c ** 2 + sig ** 2)
    mu = (cc * norm.ppf(BASE_AUC + delta), cc * norm.ppf(BASE_AUC))
    truth = float(norm.cdf(mu[0] / cc) - norm.cdf(mu[1] / cc))
    cov = {k: {q: 0 for q in METHODS} for k in ('pooled', 'within')}
    rej = {k: {q: 0 for q in METHODS} for k in ('pooled', 'within')}
    both = {q: 0 for q in METHODS}
    sds, est, used = [], {'pooled': [], 'within': []}, 0
    for _ in range(reps):
        y, A, Bm = simulate(rng, st, yr, m['p_station'], mu, sc, sig)
        if any(y[st == s].min() == y[st == s].max() for s in np.unique(st)):
            continue
        used += 1
        UA, WA, D, DW = pair_counts(y, A, yr, st, K); UB, WB, _, _ = pair_counts(y, Bm, yr, st, K)
        C = np.eye(K)[rng.integers(0, K, (B, K))].sum(1)
        # draws with a drawn station of one class only are dropped for the within-station AUC
        Y1 = np.array([[((st == s) & (yr == g) & (y == 1)).sum() for g in range(K)] for s in np.unique(st)], float)
        Y0 = np.array([[((st == s) & (yr == g) & (y == 0)).sum() for g in range(K)] for s in np.unique(st)], float)
        n1, n0 = C @ Y1.T, C @ Y0.T
        ok = {'pooled': (n1.sum(1) > 0) & (n0.sum(1) > 0), 'within': (((n1 > 0) == (n0 > 0))).all(1) & ((n1 > 0).any(1))}
        ia, ib = rng.integers(0, S, (B, S)), rng.integers(0, S, (B, S))
        res = {'pooled': cluster_robust_delta(y, A, Bm, yr), 'within': cluster_robust_within_delta(y, A, Bm, st, yr)}
        one = np.ones((1, K))
        sides = {}
        for k, ua, ub, d in (('pooled', UA, UB, D), ('within', WA, WB, DW)):
            g = ok[k]
            fa, fb = boot_aucs(ua, d, C[g]), boot_aucs(ub, d, C[g])
            two = np.take_along_axis(fa, ia[g], 1).mean(1) - np.take_along_axis(fb, ib[g], 1).mean(1)
            blk = fa.mean(1) - fb.mean(1)
            sa, sb = boot_aucs(ua, d, one)[0], boot_aucs(ub, d, one)[0]
            r = res[k]; q = float(student_t.ppf(0.975, r.df))
            assert abs(r.delta - (sa.mean() - sb.mean())) < 1e-9
            se_s = np.sqrt(r.se_cr2 ** 2 + sa.var(ddof=1) / S + sb.var(ddof=1) / S)
            ci = dict(years_seeds=np.percentile(two, [2.5, 97.5]), years_only=np.percentile(blk, [2.5, 97.5]),
                      cr2=(r.delta - q * r.se_cr2, r.delta + q * r.se_cr2), cr2_plus_seeds=(r.delta - q * se_s, r.delta + q * se_s))
            for meth, (lo, hi) in ci.items():
                cov[k][meth] += lo <= truth <= hi
                side = 1 if lo > 0 else (-1 if hi < 0 else 0)
                rej[k][meth] += side != 0
                sides.setdefault(meth, []).append(side)
            est[k].append(r.delta)
            if k == 'pooled':
                sds.append(sa.std(ddof=1))
        for meth, (p, w) in sides.items():
            both[meth] += p != 0 and p == w
    f = lambda d: {k: {q: v / used for q, v in x.items()} for k, x in d.items()}  # noqa: E731
    return dict(scenario=sc['name'], delta=delta, seed_sd_design=seed_sd, truth=truth, reps=reps, used=used, B=B,
                seed_sd_observed=float(np.mean(sds)), coverage=f(cov), rejection=f(rej),
                rejection_both={q: v / used for q, v in both.items()},
                sd_estimate={k: float(np.std(v, ddof=1)) for k, v in est.items()},
                mc_se_coverage=float(np.sqrt(0.05 * 0.95 / used)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=1000); ap.add_argument('--B', type=int, default=499)
    ap.add_argument('--seed', type=int, default=73); ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    sc_by = {s['name']: s for s in e48.SCENARIOS}
    grid = [(sc_by[n], d, sd) for n in NAMES for sd in SEED_SD for d in (0.0, 0.02)]
    seeds = np.random.SeedSequence(a.seed).spawn(len(grid))
    t0, rows = time.time(), []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_cell, [(sc, d, sd, a.reps, a.B, s) for (sc, d, sd), s in zip(grid, seeds)]):
            rows.append(r)
            print(f"{r['scenario']:26s} d={r['delta']:.2f} sd={r['seed_sd_design']:.3f} ({r['seed_sd_observed']:.4f}) | "
                  + ' '.join(f"{k[0]}:{q} {r['coverage'][k][q]:.3f}" for k in ('pooled', 'within') for q in METHODS)
                  + f" | {time.time() - t0:.0f}s", flush=True)
    with open(a.out, 'w') as fh:
        json.dump(dict(config=dict(reps=a.reps, B=a.B, seed=a.seed, S=S, r_common=R_COMMON), scenarios=[sc_by[n] for n in NAMES],
                       rows=rows, minutes=(time.time() - t0) / 60), fh, indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
