#!/usr/bin/env python3
"""
exp99_eupp_quantile_shape.py - does the primary EUPPBench score rank cases as each method's own distribution does?
==================================================================================================================
Not in the deposited plan (audit/plan_eupp.txt); added after the results (review, 2026-12-13). Part 1 reads the
forecasts of the 35,935 cold-season cases only. Part 2 also reads the labels that the single run of exp80 saved
(results/eupp/cases.csv.gz), as exp90 and exp96 do; no observation file is read and exp80 is not rerun.

The primary score is Phi((273.15 - m) / s), with m and s the mean and SD of a method's 51 values. If a method's 51
values are quantiles of one location-scale distribution F at fixed levels, v_k = mu + sigma * F^-1(tau_k), then
z_k = (v_k - m) / s is the same in every case, (273.15 - m) / s = a + b (273.15 - mu) / sigma with constants a and
b > 0, and the primary score is an increasing function of the method's own probability of frost, F((273.15 - mu) /
sigma). Both then order the cases in the same way, so the pooled and the within-station AUC are the same. This script
measures, for every method, how much z_k (sorted values) varies across cases: max over k of the SD of z_k. Near zero:
quantiles of one distribution shape at fixed levels; large: members, or quantiles whose shape changes from case to
case (DVQR, RC). It also reports the
correlation of the mean z_k with the normal quantiles at 1 %, ..., 99 % (equidistant), and the largest gap between
the mean z_k and the standardized normal quantiles at two sets of fixed levels (1 %, ..., 99 % and k / 52): near zero,
the values are quantiles of a normal distribution at those levels.

Part 2, each method's own distribution: the declared family (F1-F5) with every method scored by its own probability
of frost, the primary score for the files of one shape (identical ranks, part 1) and the share of the 51 values
below 273.15 K for the other files (their empirical distribution; ties count 1/2). Same weekly
clusters, DeLong floor and Holm on the joint p-value as the plan (exp80.family). As a check, the same function with
the primary score must reproduce the planned Holm-adjusted p-values of results/local_exp80_eupp_analysis.json.

  <python with xarray> code/local_experiments/exp99_eupp_quantile_shape.py
Output: results/local_exp99_eupp_quantile_shape.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eupp_common as ec  # noqa: E402

OUT = ec.ROOT / 'results' / 'local_exp99_eupp_quantile_shape.json'
TOL = 1e-3          # largest SD of z_k (in units of s) still read as one shape (float32 storage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f'{a.out} exists; refusing to overwrite (use --out)')
    df = ec.design()
    cold = df.cold.to_numpy()
    x = ec.forecasts(df)
    levels = np.linspace(0.01, 0.99, 51)
    zn = norm.ppf(levels)
    std = {}
    for name, lev in (('1..99 %', levels), ('k/52', np.arange(1, 52) / 52)):
        q = norm.ppf(lev)
        std[name] = (q - q.mean()) / q.std(ddof=1)
    res = {'n_cases': int(cold.sum()), 'tolerance': TOL, 'methods': {}}
    for k, v in x.items():
        v = np.sort(v[cold], axis=1)
        v = v[~np.isnan(v).any(1)]
        m, s = v.mean(1, keepdims=True), v.std(1, ddof=1, keepdims=True)
        ok = s[:, 0] > 0
        z = (v[ok] - m[ok]) / s[ok]
        sd = z.std(0)
        zbar = z.mean(0)
        res['methods'][k] = {'cases': int(ok.sum()), 'zero_spread_cases': int((~ok).sum()),
                             'max_sd_z': float(sd.max()), 'median_sd_z': float(np.median(sd)),
                             'same_shape_quantiles': bool(sd.max() < TOL),
                             'corr_with_normal_quantiles': float(np.corrcoef(zbar, zn)[0, 1]),
                             'max_gap_normal_levels': {n: float(np.abs(zbar - q).max()) for n, q in std.items()}}
        r = res['methods'][k]
        print(f"{k:8s} cases {r['cases']:6d} max SD(z_k) {r['max_sd_z']:.2e}  median {r['median_sd_z']:.2e}  "
              f"same shape {r['same_shape_quantiles']}  normal gap {r['max_gap_normal_levels']}")
    res['own_distribution'] = own_distribution(df, x, res['methods'])
    Path(a.out).write_text(json.dumps(res, indent=1), encoding='utf-8')


def own_distribution(df, x, shape):
    """Part 2: the declared family with each method's own probability of frost (see the module docstring)."""
    import pandas as pd

    import exp80_eupp_analysis as e80
    cold = df.cold.to_numpy()
    d = df[cold]
    saved = pd.read_csv(ec.ROOT / 'results' / 'eupp' / 'cases.csv.gz', usecols=['station', 'valid', 'week', 'frost'])
    assert np.array_equal(saved.station.to_numpy(), d.station.to_numpy())
    assert np.array_equal(pd.to_datetime(saved.valid).to_numpy(), d.valid.dt.normalize().to_numpy())
    assert np.array_equal(saved.week.to_numpy(), d.week.to_numpy())
    y, st, wk = saved.frost.to_numpy(), d.station.to_numpy(), d.week.to_numpy()
    use, _ = e80.two_class(y, st)
    cal = json.loads((ec.ROOT / 'results' / 'local_exp79_eupp_calibration.json').read_text(encoding='utf-8'))
    thr = cal['floor_threshold']
    sc = {k: ec.scores(v[cold]) for k, v in x.items() if k != 'AR-EMOS'}
    planned = json.loads((ec.ROOT / 'results' / 'local_exp80_eupp_analysis.json').read_text(encoding='utf-8'))['family']
    check = e80.family(y, {k: v['phi'] for k, v in sc.items()}, wk, st, use, thr)
    for f in e80.FAMILY:
        assert abs(check[f]['p_holm_joint'] - planned[f]['p_holm_joint']) < 1e-9, f
    own = {k: v['phi'] if shape[k]['same_shape_quantiles'] else v['share'] for k, v in sc.items()}
    fam = e80.family(y, own, wk, st, use, thr)
    out = {'score_used': {k: 'primary' if shape[k]['same_shape_quantiles'] else 'share' for k in sc}, 'family': {}}
    for f, (ma, mb) in e80.FAMILY.items():
        c = fam[f]
        out['family'][f] = {'pair': f'{ma}-{mb}', 'verdict': c['verdict'], 'sign': c['sign'],
                            'p_holm_joint': c['p_holm_joint'], 'resolved_after_holm': c['resolved_after_holm'],
                            'pooled': {k: c['pooled'][k] for k in ('delta', 'ci', 'p', 'floored')},
                            'within': {k: c['within'][k] for k in ('delta', 'ci', 'p', 'floored')},
                            'planned_verdict': planned[f]['verdict'],
                            'planned_resolved_after_holm': planned[f]['resolved_after_holm']}
        print(f, ma, '-', mb, c['verdict'], f"Holm p {c['p_holm_joint']:.3f}", 'after Holm', c['resolved_after_holm'],
              '| planned', planned[f]['verdict'], planned[f]['resolved_after_holm'])
    return out


if __name__ == '__main__':
    main()
