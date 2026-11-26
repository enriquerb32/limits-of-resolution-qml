#!/usr/bin/env python3
"""
exp71_within_calibration.py - calibration of the within-station AUC and of the intersection-union decision rule
=====================================================================================================================
Not in the deposited plan: added in revision (reviewer comment 4). exp48 calibrated the POOLED AUC under CR2; the
case study also decides with the WITHIN-STATION AUC (qml_resolution.cluster_robust_within_delta) and with the rule
"resolved only if both CR2 intervals exclude zero with the same sign". Both are checked here on the exact test mask
of the refit v3 (533 station-months, 19 calendar years; San Javier only 2008-2011, Valencia only 2008-2012).

Mechanism: that of exp48 (simulate, same scenarios, scorer AUC 0.66 and 0.66 + delta). Truth for new years:
  * pooled AUC: analytic when there is no prevalence dipole and no base-rate scoring (exp48.true_auc), otherwise the
    Monte Carlo reference of exp48.true_delta_mc;
  * within-station AUC: analytic in every scenario. A positive and a negative of the SAME station come, in the
    population of new years, from different years with probability 1; their score difference is
    mu_k + (e - e') + tau_s (w - w') + tau_m (v - v') + tau_c lambda_s (eta - eta'), and the base-rate term of the
    dipole scenario cancels because both rows have the same station. Its variance is 2 (1 + ts^2 + tm^2 + tc^2) for
    every station, so the within-station AUC equals exp48.true_auc. A Monte Carlo check of this is reported for the
    dipole scenario (--check-reps).
Procedures (95 %), clusters = calendar years: CR2 with Bell-McCaffrey df and DeLong (iid) for both metrics; the
intersection-union (IU) rule on the two CR2 intervals.

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/exp71_within_calibration.py [--reps 2000] [--mask refit]
Output: results/local_exp71_within_calibration.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402
import exp48_primary_calibration as e48  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp71_within_calibration.json')
RAW_CSV = os.path.join(HERE, 'datos_limpios_multiestacion.csv')


def refit_mask():
    """Station, calendar year and label of the 533 test rows of the refit v3 (causal pipeline)."""
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('the refit mask needs LOR_DATASET=v2 and V2_CAUSAL=1')
    from trainonly_dataset import build_dataset
    _, ds = build_dataset(RAW_CSV, train_only=True, fix_et0_verano=True)
    m = pd.DataFrame({'ciudad': np.asarray(ds.meta_te['ciudad']).astype(str),
                      'fecha': pd.to_datetime(pd.Series(ds.meta_te['fecha'])).values,
                      'y_te': ds.y_te.numpy().astype(int)})
    assert len(m) == 533, len(m)
    return m


def mask_dict(m):
    years = pd.to_datetime(m['fecha']).dt.year.values
    _, yr = np.unique(years, return_inverse=True)          # 0..K-1, as exp48.simulate expects
    return dict(station=m['ciudad'].values, year=yr, p_station=m.groupby('ciudad')['y_te'].mean().to_dict())


def within_auc_scalar(y, s, st):
    num = den = 0.0
    for g in np.unique(st):
        i = st == g
        n1 = int(y[i].sum()); n0 = int(i.sum()) - n1
        num += n1 * n0 * e48.auc(y[i], s[i]); den += n1 * n0
    return num / den


def within_truth_mc(rng, mask, mu, sc, copies=300, draws=4):
    """Monte Carlo within-station difference for new years (check of the analytic value)."""
    st, yr = mask['station'], mask['year']
    out = []
    for _ in range(draws):
        ys, A, B, S = [], [], [], []
        for _c in range(copies):
            y, a, b = e48.simulate(rng, st, yr, mask['p_station'], mu, sc['rho'], sc['tp'], sc['ts'], sc['tm'],
                                   sc['tc'], sc['phi'], sc.get('td', 0.0), sc.get('beta', 0.0))
            ys.append(y); A.append(a); B.append(b); S.append(st)
        y, S = np.concatenate(ys), np.concatenate(S)
        out.append(within_auc_scalar(y, np.concatenate(A), S) - within_auc_scalar(y, np.concatenate(B), S))
    return float(np.mean(out)), float(np.std(out, ddof=1) / np.sqrt(draws))


def interval(r):
    h = float(student_t.ppf(0.975, r.df)) * r.se_cr2
    return r.delta - h, r.delta + h


def run_cell(rng, mask, sc, delta, reps):
    st, yr = mask['station'], mask['year']
    ts, tm, tc = sc['ts'], sc['tm'], sc['tc']
    scale = np.sqrt(2 * (1 + ts ** 2 + tm ** 2 + tc ** 2))
    mu = (scale * e48.norm.ppf(0.66 + delta), scale * e48.norm.ppf(0.66))
    w_true = float(e48.true_auc(mu[0], ts, tm, tc) - e48.true_auc(mu[1], ts, tm, tc))
    if sc.get('td', 0.0) == 0 and sc.get('beta', 0.0) == 0:
        p_true, p_mcse = w_true, 0.0
    else:
        p_true, p_mcse = e48.true_delta_mc(rng, st, yr, mask['p_station'], mu, sc)
    truth = dict(pooled=p_true, within=w_true)
    keys = ('pooled', 'within')
    cov = {k: {'cr2_bm': 0, 'delong': 0} for k in keys}
    rej = {k: {'cr2_bm': 0, 'delong': 0} for k in keys}
    est, se2, df = {k: [] for k in keys}, {k: [] for k in keys}, {k: [] for k in keys}
    iu = iu_wrong = metric_dep = skipped = 0
    for _ in range(reps):
        y, sa, sb = e48.simulate(rng, st, yr, mask['p_station'], mu, sc['rho'], sc['tp'], ts, tm, tc, sc['phi'],
                                 sc.get('td', 0.0), sc.get('beta', 0.0))
        try:
            res = dict(pooled=cluster_robust_delta(y, sa, sb, yr),
                       within=cluster_robust_within_delta(y, sa, sb, st, yr))
        except ValueError:                                  # a station with a single class in this draw
            skipped += 1
            continue
        sides = {}
        for k in keys:
            r = res[k]
            lo, hi = interval(r)
            cov[k]['cr2_bm'] += lo <= truth[k] <= hi
            rej[k]['cr2_bm'] += (lo > 0) or (hi < 0)
            sides[k] = 1 if lo > 0 else (-1 if hi < 0 else 0)
            lo_d, hi_d = r.delta - 1.96 * r.se_iid, r.delta + 1.96 * r.se_iid
            cov[k]['delong'] += lo_d <= truth[k] <= hi_d
            rej[k]['delong'] += (lo_d > 0) or (hi_d < 0)
            est[k].append(r.delta); se2[k].append(r.se_cr2); df[k].append(r.df)
        if sides['pooled'] != 0 and sides['pooled'] == sides['within']:
            iu += 1
            # wrong sign: against the sign of a true difference beyond 0.001 on either metric (exact nulls: any)
            wrong = any((abs(truth[k]) < 1e-3) or (np.sign(truth[k]) != sides[k]) for k in keys)
            iu_wrong += wrong
        elif (sides['pooled'] != 0) != (sides['within'] != 0):    # exactly one metric resolves
            metric_dep += 1
    n = reps - skipped
    return dict(scenario=sc['name'], delta_design=delta, truth=truth, pooled_truth_mcse=p_mcse, reps=reps,
                used=n, skipped_single_class=skipped,
                coverage={k: {m: v / n for m, v in cov[k].items()} for k in keys},
                rejection={k: {m: v / n for m, v in rej[k].items()} for k in keys},
                iu_resolved=iu / n, iu_resolved_wrong_or_null=iu_wrong / n, metric_dependent=metric_dep / n,
                sd_estimate={k: float(np.std(est[k], ddof=1)) for k in keys},
                mean_se_cr2={k: float(np.mean(se2[k])) for k in keys},
                mean_df_bm={k: float(np.mean(df[k])) for k in keys},
                mc_se_coverage=float(np.sqrt(0.05 * 0.95 / n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=71)
    ap.add_argument('--mask', choices=['refit', 'archived'], default='refit')
    ap.add_argument('--check-reps', type=int, default=300, help='copies for the MC check of the within truth')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    rng = np.random.default_rng(a.seed)
    m = refit_mask() if a.mask == 'refit' else pd.read_csv(e48.META, parse_dates=['fecha'])
    mask = mask_dict(m)
    years = pd.to_datetime(m['fecha']).dt.year.values
    design = {s: dict(rows=int((m['ciudad'] == s).sum()), positives=int(m.loc[m['ciudad'] == s, 'y_te'].sum()),
                      years=int(np.unique(years[m['ciudad'].values == s]).size)) for s in sorted(m['ciudad'].unique())}
    sc_by = {s['name']: s for s in e48.SCENARIOS}
    t0 = time.time()
    dip = sc_by['dipole']
    ts_, tm_, tc_ = dip['ts'], dip['tm'], dip['tc']
    scale = np.sqrt(2 * (1 + ts_ ** 2 + tm_ ** 2 + tc_ ** 2))
    mu = (scale * e48.norm.ppf(0.68), scale * e48.norm.ppf(0.66))
    mc, mc_se = within_truth_mc(rng, mask, mu, dip, copies=a.check_reps)
    check = dict(scenario='dipole', delta_design=0.02, analytic=float(e48.true_auc(mu[0], ts_, tm_, tc_)
                                                                      - e48.true_auc(mu[1], ts_, tm_, tc_)),
                 monte_carlo=mc, mc_se=mc_se)
    print(f"within truth check (dipole, 0.02): analytic {check['analytic']:.4f} MC {mc:.4f} ({mc_se:.4f})", flush=True)
    rows = []
    for sc in e48.SCENARIOS:
        for d in (0.0, 0.02):
            ts = time.time()
            r = run_cell(rng, mask, sc, d, a.reps); rows.append(r)
            print(f"{sc['name']:26s} d={d:.2f} | cov pooled {r['coverage']['pooled']['cr2_bm']:.3f} "
                  f"within {r['coverage']['within']['cr2_bm']:.3f} (DeLong {r['coverage']['within']['delong']:.3f}) "
                  f"| IU {r['iu_resolved']:.3f} wrong/null {r['iu_resolved_wrong_or_null']:.3f} "
                  f"| df within {r['mean_df_bm']['within']:.1f} | {time.time() - ts:.0f}s", flush=True)
    out = dict(config=dict(vars(a), out=os.path.relpath(os.path.abspath(a.out), ROOT).replace(os.sep, '/')),
               design=dict(rows=int(len(m)), years=int(np.unique(years).size), stations=design),
               scenarios=e48.SCENARIOS, within_truth_check=check, rows=rows, minutes=(time.time() - t0) / 60)
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
