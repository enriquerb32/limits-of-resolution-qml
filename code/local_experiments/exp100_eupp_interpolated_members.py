#!/usr/bin/env python3
"""
exp100_eupp_interpolated_members.py - are the verdicts of the own-distribution variant (exp99) caused by ties?
=============================================================================================================
Not in the deposited plan (audit/plan_eupp.txt); added after the results (second round of a review, 2026-12-13).
Reads the forecasts of the 35,935 cold-season cases and the labels that the single run of exp80 saved
(results/eupp/cases.csv.gz), as exp90, exp96 and exp99 do; no observation file is read and exp80 is not rerun.

In the own-distribution variant of exp99, MBM, ANET and RAW-LR (51 members) are scored by the share of their values
below 273.15 K. That share is exactly 0 in about half of the cases, so many positive-negative pairs tie. Here the
same members give a continuous probability with no ties, so that what remains is each method's own distribution:

  * Interior. The sorted values x_(1) <= ... <= x_(51) sit at the plotting positions k / 52, and the distribution
    function is the linear interpolation between them (np.interp).
  * Tails. Below x_(1) the tail keeps the shape of a normal distribution with the members' mean m and SD s, scaled to
    meet the interior at x_(1): F(t) = (1/52) Phi((t - m)/s) / Phi((x_(1) - m)/s). Above x_(51), symmetrically:
    1 - F(t) = (1/52) Phi(-(t - m)/s) / Phi(-(x_(51) - m)/s). F is continuous, increasing and never 0 or 1.
  * The score is log F(273.15 K), computed with log_ndtr and log1p so that no case underflows; ranks, and so AUCs,
    are those of F itself.

EMOS and DRN keep the primary score, which orders their cases as their own normal distributions do (exp99). The
declared family F1-F5 is then analysed exactly as the plan does (exp80.family: weekly clusters, DeLong floor, Holm on
the joint p-value). Reading fixed before the run: if F4 and F5 recover the planned verdicts (resolved after Holm),
the changes of the own-distribution variant come from the ties; if not, they come from the probability model.

Also reported, per method of the family: the share of the frost cases and of the other cases whose share score is
exactly 0, the share of positive-negative pairs tied at 0 (their product) and the share of tied scores after
interpolation (expected 0).

  <python with xarray> code/local_experiments/exp100_eupp_interpolated_members.py
Output: results/local_exp100_eupp_interpolated_members.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eupp_common as ec  # noqa: E402

OUT = ec.ROOT / 'results' / 'local_exp100_eupp_interpolated_members.json'
MEMBERS = ('MBM', 'ANET', 'RAW-LR')
N = 51
POS = np.arange(1, N + 1) / (N + 1)            # plotting positions k / 52


def log_cdf_at_zero(v):
    """log F(273.15 K) of each case (row of v): interpolated members, normal-shaped tails (module docstring)."""
    x = np.sort(v, axis=1)
    m, s = x.mean(1), x.std(1, ddof=1)
    t = ec.ZERO
    out = np.empty(len(x))
    lo, hi = t < x[:, 0], t > x[:, -1]
    mid = ~(lo | hi)
    out[mid] = np.log([np.interp(t, row, POS) for row in x[mid]])
    z0, z1 = (t - m[lo]) / s[lo], (x[lo, 0] - m[lo]) / s[lo]
    out[lo] = np.log(POS[0]) + log_ndtr(z0) - log_ndtr(z1)
    zt, zn = -(t - m[hi]) / s[hi], -(x[hi, -1] - m[hi]) / s[hi]
    q = POS[0] * np.exp(log_ndtr(zt) - log_ndtr(zn))          # 1 - F, at most 1/52
    out[hi] = np.log1p(-q)
    assert np.isfinite(out).all()
    return out


def tie_shares(y, share, score):
    pos, neg = y == 1, y == 0
    zp, zn = float((share[pos] == 0).mean()), float((share[neg] == 0).mean())
    return {'frost_cases_share_zero': zp, 'other_cases_share_zero': zn, 'pairs_tied_at_zero': zp * zn,
            'tied_scores_after_interpolation': float(1 - np.unique(score).size / score.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f'{a.out} exists; refusing to overwrite (use --out)')
    import pandas as pd

    import exp80_eupp_analysis as e80
    df = ec.design()
    cold = df.cold.to_numpy()
    d = df[cold]
    x = {k: v[cold] for k, v in ec.forecasts(df).items() if k != 'AR-EMOS'}
    saved = pd.read_csv(ec.ROOT / 'results' / 'eupp' / 'cases.csv.gz', usecols=['station', 'valid', 'week', 'frost'])
    assert np.array_equal(saved.station.to_numpy(), d.station.to_numpy())
    assert np.array_equal(pd.to_datetime(saved.valid).to_numpy(), d.valid.dt.normalize().to_numpy())
    y, st, wk = saved.frost.to_numpy(), d.station.to_numpy(), d.week.to_numpy()
    use, _ = e80.two_class(y, st)
    thr = json.loads((ec.ROOT / 'results' / 'local_exp79_eupp_calibration.json').read_text(encoding='utf-8'))['floor_threshold']
    sc = {k: ec.scores(v) for k, v in x.items()}
    planned = json.loads((ec.ROOT / 'results' / 'local_exp80_eupp_analysis.json').read_text(encoding='utf-8'))['family']
    check = e80.family(y, {k: v['phi'] for k, v in sc.items()}, wk, st, use, thr)
    for f in e80.FAMILY:
        assert abs(check[f]['p_holm_joint'] - planned[f]['p_holm_joint']) < 1e-9, f
    S = {k: v['phi'] for k, v in sc.items()}
    ties = {}
    for k in MEMBERS:
        S[k] = log_cdf_at_zero(x[k])
        ties[k] = tie_shares(y, sc[k]['share'], S[k])
    for k in ('EMOS', 'DRN'):
        ties[k] = tie_shares(y, sc[k]['share'], sc[k]['phi'])
    fam = e80.family(y, S, wk, st, use, thr)
    res = {'n_cases': int(y.size), 'members_interpolated': list(MEMBERS), 'ties': ties, 'family': {}}
    for f, (ma, mb) in e80.FAMILY.items():
        c = fam[f]
        res['family'][f] = {'pair': f'{ma}-{mb}', 'verdict': c['verdict'], 'sign': c['sign'],
                            'p_joint': c['p_joint'], 'p_holm_joint': c['p_holm_joint'],
                            'resolved_after_holm': c['resolved_after_holm'],
                            'pooled': {q: c['pooled'][q] for q in ('delta', 'ci', 'p', 'floored')},
                            'within': {q: c['within'][q] for q in ('delta', 'ci', 'p', 'floored')},
                            'planned_verdict': planned[f]['verdict'],
                            'planned_resolved_after_holm': planned[f]['resolved_after_holm']}
        print(f, ma, '-', mb, c['verdict'], f"Holm p {c['p_holm_joint']:.3f}", 'after Holm', c['resolved_after_holm'],
              '| planned', planned[f]['verdict'], planned[f]['resolved_after_holm'],
              f"| pooled {c['pooled']['delta']:+.4f} within {c['within']['delta']:+.4f}")
    rec = all(res['family'][f]['resolved_after_holm'] for f in ('F4', 'F5'))
    res['reading'] = 'ties' if rec else 'probability model'
    print(json.dumps(ties, indent=1))
    print('reading:', res['reading'])
    Path(a.out).write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
