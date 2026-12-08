#!/usr/bin/env python3
"""
exp90_eupp_week_dependence.py - dependence between weeks in the EUPPBench frost case study
=========================================================================================
Not in the deposited plan (audit/plan_eupp.txt); added after the results. Reads only the saved output of the single run
of exp80 (results/eupp/cases.csv.gz: station, valid date, ISO week, label and scores); exp80 is not rerun.

1. Autocorrelation. For F1-F5 and both co-primary metrics, the weekly sums T_u of the influence values that enter CR2
   (benchres, as in exp80: phi scores, cold season, within-station AUC on stations with both classes), ordered in time
   within each cold season (2016/17, 2017/18, 2018/19). Lag-1 and lag-2 autocorrelation within season,
   r_k = sum_s sum_t T_t T_{t+k} / sum_s sum_t T_t^2 (the T sum to zero over all weeks), with the approximate 95 %
   interval +/- 1.96 / sqrt(number of lag-k pairs) of a white-noise series; and the mean over the ten series.
   The deltas and CR2 standard errors are checked against results/local_exp80_eupp_analysis.json.
2. Block calibration. The mechanism of benchres.calibrate_design on the EUPPBench layout (the 35,935 cases, 45 weeks
   ordered in time, prevalence the frost rate of each station in these cases, clipped to [0.005, 0.995]), with the
   scenario "AR(1), scorer-specific" of default_scenarios(rho=0.97) at phi = the estimated lag-1 autocorrelation, 0.2
   and 0.4, AUC 0.95 and true differences 0 and 0.01 (as in exp79). Each simulated test set is analysed with CR2 on
   clusters of 1, 2 and 4 consecutive weeks within a season (the blocks of exp80). Pooled AUC only.

  python code/local_experiments/exp90_eupp_week_dependence.py [--reps 2000]
Output: results/local_exp90_eupp_week_dependence.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_delta  # noqa: E402
from benchres.calibration import Scenario, _Design, default_scenarios  # noqa: E402
from benchres.resampling import _within_components  # noqa: E402
from scipy.stats import norm  # noqa: E402

CASES = os.path.join(ROOT, 'results', 'eupp', 'cases.csv.gz')
EXP80 = os.path.join(ROOT, 'results', 'local_exp80_eupp_analysis.json')
OUT = os.path.join(ROOT, 'results', 'local_exp90_eupp_week_dependence.json')
FAMILY = {'F1': ('EMOS', 'RAW-LR'), 'F2': ('MBM', 'EMOS'), 'F3': ('DRN', 'EMOS'), 'F4': ('ANET', 'EMOS'), 'F5': ('ANET', 'DRN')}


def load():
    """Cold-season cases in the order of exp80. Labels from the saved cases file; exact phi scores recomputed from the
    forecast files with eupp_common (the saved scores are rounded to 8 decimals, which creates ties)."""
    sys.path.insert(0, os.path.join(ROOT, 'code', 'local_experiments'))
    import eupp_common as ec
    saved = pd.read_csv(CASES, parse_dates=['valid'])
    df = ec.design()
    x = ec.forecasts(df)
    cold = df.cold.to_numpy()
    d = df[cold].reset_index(drop=True)
    assert len(d) == len(saved) and (d.station.to_numpy() == saved.station.to_numpy()).all()
    assert (pd.to_datetime(d.valid).to_numpy() == saved.valid.to_numpy()).all()
    d['frost'] = saved.frost.to_numpy()
    for k in {m for pair in FAMILY.values() for m in pair}:
        phi = ec.scores(x[k][cold])['phi']
        assert np.allclose(np.round(phi, 8), saved[f'{k}_phi'].to_numpy(), atol=1e-12, equal_nan=True), k
        d[f'{k}_phi'] = phi
    d['season'] = d.spell.to_numpy()
    return d


def blocks(d, k):
    """Clusters of k consecutive weeks within each cold season (as eupp_common.blocks within each spell)."""
    code = np.empty(len(d), dtype=np.int64)
    for s in np.unique(d.season):
        m = (d.season == s).to_numpy()
        wk = np.unique(d.week[m])
        code[m] = s * 1000 + np.searchsorted(wk, d.week[m]) // k
    return code


def influence(y, a, b, metric, stations, use):
    """Per-case influence values of A - B (benchres), zero for cases left out of the within-station AUC."""
    lab = y.astype(bool)
    if metric == 'pooled':
        from benchres.auc import delong_components
        ca, cb = delong_components(lab, a[None]).seed_mean(), delong_components(lab, b[None]).seed_mean()
        delta = float(ca.auc[0] - cb.auc[0])
        psi = np.empty(lab.size)
        n1, n0 = int(lab.sum()), int((~lab).sum())
        psi[lab] = (ca.v10[0] - cb.v10[0] - delta) / n1
        psi[~lab] = (ca.v01[0] - cb.v01[0] - delta) / n0
        return delta, psi
    psi = np.zeros(lab.size)
    wa, pa, _ = _within_components(lab[use], a[None, use], stations[use])
    wb, pb, _ = _within_components(lab[use], b[None, use], stations[use])
    psi[use] = pa - pb
    return float(wa - wb), psi


def autocorr(T_by_season, k):
    num = sum(float(np.dot(t[:-k], t[k:])) for t in T_by_season if t.size > k)
    den = sum(float(np.dot(t, t)) for t in T_by_season)
    pairs = sum(max(t.size - k, 0) for t in T_by_season)
    return num / den, pairs


def part1(d):
    e80 = json.load(open(EXP80, encoding='utf-8'))['family']
    y = d.frost.to_numpy().astype(int)
    st = d.station.to_numpy()
    rate = d.groupby('station').frost.transform('mean').to_numpy()
    use = (rate > 0) & (rate < 1)
    out = {}
    for f, (na, nb) in FAMILY.items():
        a, b = d[f'{na}_phi'].to_numpy(), d[f'{nb}_phi'].to_numpy()
        out[f] = {}
        for m in ('pooled', 'within'):
            delta, psi = influence(y, a, b, m, st, use)
            assert abs(delta - e80[f][m]['delta']) < 1e-9, (f, m)
            T = pd.Series(psi).groupby(d.week.to_numpy()).sum()
            assert abs(np.sqrt(len(T) / (len(T) - 1) * (T ** 2).sum()) - e80[f][m]['se_cr1']) < 1e-9, (f, m)
            seasons = d.groupby('week').season.first()
            Ts = [T[seasons.index[seasons == s]].sort_index().to_numpy() for s in sorted(seasons.unique())]
            row = {}
            for k in (1, 2):
                r, n = autocorr(Ts, k)
                row[f'r{k}'] = r
                row[f'n_pairs{k}'] = n
                row[f'ci{k}_white_noise'] = [-1.96 / np.sqrt(n), 1.96 / np.sqrt(n)]
            out[f][m] = row
    for k in (1, 2):
        v = [out[f][m][f'r{k}'] for f in FAMILY for m in ('pooled', 'within')]
        n = out['F1']['pooled'][f'n_pairs{k}']
        out[f'mean_r{k}'] = float(np.mean(v))
        out[f'range_r{k}'] = [float(min(v)), float(max(v))]
        out[f'ci{k}_white_noise'] = [-1.96 / np.sqrt(n), 1.96 / np.sqrt(n)]
    return out


def part2(d, phis, reps, seed=2026):
    y_obs = d.frost.to_numpy()
    prev = np.clip(d.groupby('station').frost.transform('mean').to_numpy(), 0.005, 0.995)
    order = {w: i for i, w in enumerate(sorted(d.week.unique()))}
    weeks = d.week.map(order).to_numpy()
    design = _Design(weeks, prev, None, None)
    clus = {1: weeks, 2: blocks(d, 2), 4: blocks(d, 4)}
    base = next(s for s in default_scenarios(ordered=True, rho=0.97) if s.name == 'AR(1), scorer-specific')
    rng = np.random.default_rng(seed)
    rows = []
    for phi in phis:
        sc = Scenario(f'AR(1), scorer-specific, phi={phi:.2f}', base.rho, base.tau_prevalence, base.tau_shared,
                      base.tau_specific, 0.0, float(phi))
        for delta in (0.0, 0.01):
            scale = float(np.sqrt(2.0)) * sc.score_sd
            mu = (scale * float(norm.ppf(0.95 + delta)), scale * float(norm.ppf(0.95)))
            cover = {k: [] for k in clus}
            t0, used = time.time(), 0
            while used < reps:
                yy, (a, b) = design.draw(rng, sc, mu)
                if not design.usable(yy):
                    continue
                used += 1
                for k, c in clus.items():
                    lo, hi = cluster_robust_delta(yy, a, b, c).ci(0.95)
                    cover[k].append(lo <= delta <= hi)
            rows.append(dict(phi=float(phi), delta=delta, reps=reps,
                             coverage={str(k): float(np.mean(v)) for k, v in cover.items()},
                             n_clusters={str(k): int(np.unique(c).size) for k, c in clus.items()},
                             mc_se=float(np.sqrt(0.95 * 0.05 / reps)), seconds=time.time() - t0))
            print(rows[-1], flush=True)
    return dict(n=int(y_obs.size), prevalence=float(y_obs.mean()), scenario_base=base.name, rho=base.rho,
                tau_prevalence=base.tau_prevalence, tau_shared=base.tau_shared, tau_specific=base.tau_specific,
                auc=0.95, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=2000)
    ap.add_argument('--part1-only', action='store_true')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out) and not a.part1_only:
        sys.exit(f'{a.out} exists; use a fresh path with --out')
    d = load()
    res = {'autocorrelation': part1(d)}
    print(json.dumps({k: v for k, v in res['autocorrelation'].items() if not k.startswith('F')}, indent=1))
    for f in FAMILY:
        print(f, {m: round(res['autocorrelation'][f][m]['r1'], 3) for m in ('pooled', 'within')})
    if a.part1_only:
        return
    phis = sorted({round(max(res['autocorrelation']['mean_r1'], 0.0), 2), 0.2, 0.4})
    res['calibration'] = part2(d, phis, a.reps)
    with open(a.out, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(res, fh, indent=1)


if __name__ == '__main__':
    main()
