#!/usr/bin/env python3
"""
exp102_joint_rule_holm.py - the two-metric rule and Holm under partial nulls and opposite signs (not in any plan)
=====================================================================================================================
Review of 2026-12-21: S1.5 proves that the joint p-value p_J = max(p_pooled, p_within) (1 if the signs differ) is
valid under H0: Delta_pooled * Delta_within <= 0, and that Bonferroni on p_J also bounds errors of sign, but its
simulations (exp71, exp74) checked neither each side separately, nor true differences of opposite sign, nor whole
families corrected by Holm. This script does so on the exact test mask of the refit v3 (533 station-months, 19
calendar years, clusters = years), with the mechanism of exp48/exp71 and benchres.joint_holm.

True differences are set separately on the two metrics. Scorer A_j = scorer B shifted by mu_j on positives (moves
both metrics) plus beta_j times the centred logit of the station base rate (a constant within a station: it moves
only the pooled AUC). The within-station truth is analytic (exp71); the pooled truth is found by Monte Carlo on new
years (the mask tiled TRUTH_COPIES times), beta by bisection with common random numbers, and both are re-evaluated
with fresh draws and reported with their Monte Carlo standard errors.

Configurations (pooled, within), design difference 0.02 AUC:
  N (0, 0) complete null      P (+, 0) partial null      Q (0, +) partial null, inverse
  D (+, -) opposite signs     T (+, +) both positive     U (-, -) both negative
Families of m = 3, 5, 8, 15 comparisons share ONE reference scorer B (like 'hybrid against its controls'), so the
differences are positively correlated. Each replication draws 15 comparisons; the family of size m is the first m.
Family types: null (N...), partial (P,Q,P,Q...), opposite (D...), concordant (T,U,T,U...), mixed (T,P,U,Q,D,N...).

Reported per cell, after Holm (benchres.joint_holm) and after Bonferroni (p_J < 0.05/m):
  fwer             P(any comparison with H0 true is resolved)
  any_wrong_sign   P(any resolved comparison points against the sign of a nonzero true difference on either metric)
  any_wrong        P(any false resolution or wrong sign)
  power            mean share of the H1 comparisons (T, U) resolved in the right direction; any_power: P(at least one)
and before correction, per comparison and configuration, the rate of resolution in each direction.

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/exp102_joint_rule_holm.py [--reps 4000] [--jobs 6]
Output: results/local_exp102_joint_rule_holm.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import benchres  # noqa: E402
import exp48_primary_calibration as e48  # noqa: E402
import exp71_within_calibration as e71  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp102_joint_rule_holm.json')
ALPHA, D, AUC_B = 0.05, 0.02, 0.66
SIZES = (3, 5, 8, 15)
CONFIGS = {'N': (0.0, 0.0), 'P': (D, 0.0), 'Q': (0.0, D), 'D': (D, -D), 'T': (D, D), 'U': (-D, -D)}
FAMILIES = {'null': 'N', 'partial': 'PQ', 'opposite': 'D', 'concordant': 'TU', 'mixed': 'TPUQDN'}
SCENARIOS = [s for s in e48.SCENARIOS if s['name'] in ('iid', 'specific', 'station_year', 'station_year_specific_ar1')]
TRUTH_COPIES, TRUTH_DRAWS = 300, 4


def slots(family):
    pat = FAMILIES[family]
    return [pat[i % len(pat)] for i in range(max(SIZES))]


# ------------------------------------------------------------------ mechanism (exp48.simulate, one B and many A_j)
def simulate(rng, st, yr, p_station, sc, mu_b, arms):
    """arms: list of (mu_a, beta_a). Returns y, s_b and the list of s_a. Year effects w (shared by every scorer) and the
    case term z as in exp48; each scorer has its own year and year x station effects (v, eta) and noise."""
    K = int(yr.max()) + 1; N = yr.size
    n_sc = 1 + len(arms)
    a, w, a2 = e48.ar1(rng, K, sc['phi'], 3)
    v, eta = e48.ar1(rng, K, sc['phi'], n_sc), e48.ar1(rng, K, sc['phi'], n_sc)
    lam = np.array([e48.LAMBDA[s] for s in st])
    base = logit(np.array([p_station[s] for s in st]))
    y = (rng.random(N) < expit(base + sc['tp'] * a[yr])).astype(int)
    z = rng.standard_normal(N)
    cbase = base - base.mean()

    def score(k, mu, beta):
        e = np.sqrt(sc['rho']) * z + np.sqrt(1 - sc['rho']) * rng.standard_normal(N)
        return mu * y + e + sc['ts'] * w[yr] + sc['tm'] * v[k][yr] + sc['tc'] * lam * eta[k][yr] + beta * cbase

    return y, score(0, mu_b, 0.0), [score(k + 1, m, b) for k, (m, b) in enumerate(arms)]


def scale(sc):
    return np.sqrt(2 * (1 + sc['ts'] ** 2 + sc['tm'] ** 2 + sc['tc'] ** 2))


def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = y.size - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def truth_mc(seed, mask, sc, mu_b, mu_a, beta, copies=TRUTH_COPIES):
    """Pooled and within-station differences A - B for new years: `copies` independent copies of the design."""
    rng = np.random.default_rng(seed)
    st, yr = mask['station'], mask['year']
    ys, A, B = [], [], []
    for _ in range(copies):
        y, b, (a,) = simulate(rng, st, yr, mask['p_station'], sc, mu_b, [(mu_a, beta)])
        ys.append(y); A.append(a); B.append(b)
    y, A, B, S = np.concatenate(ys), np.concatenate(A), np.concatenate(B), np.tile(st, copies)
    return auc(y, A) - auc(y, B), e71.within_auc_scalar(y, A, S) - e71.within_auc_scalar(y, B, S)


def calibrate(mask, sc, seed):
    """mu and beta of each configuration; beta by bisection on the pooled truth (common random numbers)."""
    sca = scale(sc)
    mu_b = sca * norm.ppf(AUC_B)
    out = {}
    for c, (dp, dw) in CONFIGS.items():
        mu_a = sca * norm.ppf(AUC_B + dw)
        w_true = float(e48.true_auc(mu_a, sc['ts'], sc['tm'], sc['tc']) - e48.true_auc(mu_b, sc['ts'], sc['tm'], sc['tc']))
        beta = 0.0
        if abs(dp - dw) > 1e-12:
            lo, hi = -2.0, 2.0
            for _ in range(16):
                mid = (lo + hi) / 2
                if np.mean([truth_mc(seed + k, mask, sc, mu_b, mu_a, mid)[0] for k in range(TRUTH_DRAWS)]) < dp:
                    lo = mid
                else:
                    hi = mid
            beta = (lo + hi) / 2
        draws = [truth_mc(seed + 1000 + k, mask, sc, mu_b, mu_a, beta) for k in range(TRUTH_DRAWS)]
        p = np.array([d[0] for d in draws]); w = np.array([d[1] for d in draws])
        out[c] = dict(mu_a=float(mu_a), beta=float(beta), target=(dp, dw),
                      pooled_mc=float(p.mean()), pooled_mcse=float(p.std(ddof=1) / np.sqrt(TRUTH_DRAWS)),
                      within_analytic=w_true, within_mc=float(w.mean()),
                      within_mcse=float(w.std(ddof=1) / np.sqrt(TRUTH_DRAWS)))
    return float(mu_b), out


# ------------------------------------------------------------------ one cell = scenario x family type
def run_cell(args):
    sc, family, reps, seed, mask, mu_b, cal = args
    rng = np.random.default_rng(seed)
    st, yr = mask['station'], mask['year']
    labels = slots(family)
    arms = [(cal[c]['mu_a'], cal[c]['beta']) for c in labels]
    # truth by design: H0 unless both design differences are nonzero with the same sign
    sign_true = [(np.sign(CONFIGS[c][0]), np.sign(CONFIGS[c][1])) for c in labels]
    h1 = [bool(sp != 0 and sp == sw) for sp, sw in sign_true]
    res = {m: {k: {'fwer': 0, 'any_wrong_sign': 0, 'any_wrong': 0, 'any_power': 0, 'power_sum': 0.0}
               for k in ('holm', 'bonferroni', 'none')} for m in SIZES}
    before = {c: {'pos': 0, 'neg': 0, 'n': 0} for c in CONFIGS}
    used = redrawn = 0
    while used < reps:
        y, sb, sas = simulate(rng, st, yr, mask['p_station'], sc, mu_b, arms)
        try:
            rs = [[benchres.cluster_robust_delta(y, sa, sb, yr), benchres.cluster_robust_within_delta(y, sa, sb, st, yr)]
                  for sa in sas]
        except ValueError:                                  # a station with a single class in this draw
            redrawn += 1
            continue
        used += 1
        for j, c in enumerate(labels):
            d = benchres.joint_holm({'x': rs[j]})['x']       # single comparison: before correction
            if d.p_joint < ALPHA:
                before[c]['pos' if rs[j][0].delta > 0 else 'neg'] += 1
            before[c]['n'] += 1
        for m in SIZES:
            fam = {str(j): rs[j] for j in range(m)}
            jh = benchres.joint_holm(fam, alpha=ALPHA)
            dec = {'holm': [jh[str(j)].resolved_after_holm for j in range(m)],
                   'bonferroni': [jh[str(j)].p_joint < ALPHA / m for j in range(m)],
                   'none': [jh[str(j)].p_joint < ALPHA for j in range(m)]}
            for k, rej in dec.items():
                false_res = wrong_sign = False
                right = 0
                for j in range(m):
                    if not rej[j]:
                        continue
                    sgn = np.sign(rs[j][0].delta)
                    if not h1[j]:
                        false_res = True
                    if any(s != 0 and s != sgn for s in sign_true[j]):
                        wrong_sign = True
                    elif h1[j]:
                        right += 1
                r = res[m][k]
                r['fwer'] += false_res; r['any_wrong_sign'] += wrong_sign; r['any_wrong'] += false_res or wrong_sign
                n_h1 = sum(h1[:m])
                if n_h1:
                    r['power_sum'] += right / n_h1; r['any_power'] += right > 0
    out = dict(scenario=sc['name'], family=family, slots=labels, reps=used, redrawn_single_class=redrawn,
               mc_se_at_0_05=float(np.sqrt(0.05 * 0.95 / used)), by_size={})
    for m in SIZES:
        n_h1 = sum(h1[:m])
        out['by_size'][str(m)] = dict(
            configs=''.join(labels[:m]), n_h0=m - n_h1, n_h1=n_h1,
            **{k: dict(fwer=v['fwer'] / used, any_wrong_sign=v['any_wrong_sign'] / used, any_wrong=v['any_wrong'] / used,
                       power=(v['power_sum'] / used) if n_h1 else None, any_power=(v['any_power'] / used) if n_h1 else None)
               for k, v in res[m].items()})
    out['before_correction'] = {c: dict(n=v['n'], resolved_pos=v['pos'] / v['n'], resolved_neg=v['neg'] / v['n'])
                                for c, v in before.items() if v['n']}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=102)
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    t0 = time.time()
    mask = e71.mask_dict(e71.refit_mask())
    cals, tasks = {}, []
    ss = np.random.SeedSequence(a.seed)
    cell_seeds = iter(ss.spawn(len(SCENARIOS) * len(FAMILIES)))
    for i, sc in enumerate(SCENARIOS):
        mu_b, cal = calibrate(mask, sc, seed=a.seed * 1000 + i * 10)
        cals[sc['name']] = dict(mu_b=mu_b, configs=cal)
        print(sc['name'], {c: (round(v['beta'], 3), round(v['pooled_mc'], 4), round(v['within_mc'], 4))
                           for c, v in cal.items()}, f'{time.time() - t0:.0f}s', flush=True)
        for fam in FAMILIES:
            tasks.append((sc, fam, a.reps, next(cell_seeds), mask, mu_b, cal))
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_cell, tasks):
            rows.append(r)
            b = r['by_size']['15']
            print(f"{r['scenario']:26s} {r['family']:10s} m=15 holm fwer {b['holm']['fwer']:.4f} "
                  f"wrong {b['holm']['any_wrong']:.4f} power {b['holm']['power']} | "
                  f"bonf wrong {b['bonferroni']['any_wrong']:.4f} | {time.time() - t0:.0f}s", flush=True)
    out = dict(config=dict(vars(a), out=os.path.relpath(os.path.abspath(a.out), ROOT).replace(os.sep, '/'),
                           alpha=ALPHA, design_difference=D, auc_b=AUC_B, sizes=SIZES, configs=CONFIGS,
                           families=FAMILIES, truth_copies=TRUTH_COPIES, truth_draws=TRUTH_DRAWS,
                           benchres=benchres.__version__),
               scenarios=SCENARIOS, truth=cals, rows=rows, minutes=(time.time() - t0) / 60)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
