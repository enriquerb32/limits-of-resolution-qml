#!/usr/bin/env python3
"""
exp96_review_checks.py - four checks asked by a statistics review (2026-12-12)
=============================================================================
Not in any deposited plan; added after the results. Reads saved outputs only: nothing is refitted or resimulated.

1. Monte Carlo bias on the semi-synthetic benchmark. For each scenario and contrast, the mean estimate over the 2,000
   small test sets minus the true difference (results/json/results_exp65_external_v2_score.json), in standard
   deviations of the estimate and in Monte Carlo standard errors (SD / sqrt(draws)). The estimator counts the
   positive-negative pairs within a cell, whereas the truth refers to an infinite population of cells.
2. Class-weighted leverage in CR2. The AUC weights a positive by 1/n1 and a negative by 1/n0 (within stations:
   n0_s/M and n1_s/M), so the share of cluster u in the statistic is h_u = (sum of these weights in u) / 2 rather than
   n_u/N. For the six contrasts of the two primary families of the precipitation benchmark (refit predictions, 15-seed
   means) and both co-primary metrics: SE_CR2 with h_u in place of n_u/N, against the package value.
3. Dependence between years. The yearly sums T_u of the same influence values, ordered 2008-2026: lag-1
   autocorrelation r = sum T_t T_{t+1} / sum T_t^2 (T centred), with the white-noise band +-1.96 / sqrt(K - 1).
4. Design effects for planning. ratio^2 (CR1 over DeLong; Table 7 of the paper) for the EUPPBench weeks and the
   precipitation years, and the implied within-cluster correlation rho = (deff - 1) / ((1 + CV^2) m - 1)
   (Eldridge et al. 2006), with m the mean and CV the coefficient of variation of the cluster sizes.

  python code/local_experiments/exp96_review_checks.py
Output: results/local_exp96_review_checks.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402
from benchres.resampling import _within_components  # noqa: E402

RES = os.path.join(ROOT, 'results')
REFIT = os.path.join(RES, 'refit_v3')
EXT = os.path.join(RES, 'json', 'results_exp65_external_v2_score.json')
EXP80 = os.path.join(RES, 'local_exp80_eupp_analysis.json')
CASES = os.path.join(RES, 'eupp', 'cases.csv.gz')
OUT = os.path.join(RES, 'local_exp96_review_checks.json')
# the two primary families, oriented as in the paper's table of paired comparisons
PAIRS = [('RF', 'XGB'), ('RF', 'PureLSTM'), ('XGB', 'PureLSTM'), ('RF', 'LSTM_QNN'), ('CTRL_LINEAR4D', 'LSTM_QNN'),
         ('PureLSTM', 'LSTM_QNN')]


def external_bias():
    d = json.load(open(EXT, encoding='utf-8'))
    out = {}
    for sc, v in d['scenarios'].items():
        for c, x in v['contrasts'].items():
            b = x['mean_estimate'] - x['true_difference']
            sd = x['sd_estimate']
            out[f'{sc}-{c}'] = {'bias': b, 'bias_sd': b / sd, 'bias_mcse': b / (sd / np.sqrt(v['n_draws'])),
                                'coverage_cr2': x['cr2']['coverage']}
    return out


def precipitation():
    with open(os.path.join(REFIT, 'test_rows.csv'), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(float(r['y_te'])) for r in rows]).astype(bool)
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    trees = np.load(os.path.join(REFIT, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    probs = {'RF': trees['train_only_RF_probs'], 'XGB': trees['train_only_XGB_probs']}
    for m in ('PureLSTM', 'LSTM_QNN', 'CTRL_LINEAR4D'):
        probs[m] = np.load(os.path.join(REFIT, f'final_{m}_probs.npz'))['test']
    uy = np.sort(np.unique(years))
    k = len(uy)
    n_u = np.array([(years == u).sum() for u in uy])
    h_raw = n_u / len(y)
    one = np.zeros(len(y), dtype=int)

    def weights(strata):
        """Row weights of the statistic: n0_s/M for a positive, n1_s/M for a negative (each class sums to 1)."""
        w, m_pairs = np.empty(len(y)), 0.0
        for s in np.unique(strata):
            idx = strata == s
            n1, n0 = (y & idx).sum(), (~y & idx).sum()
            w[idx & y], w[idx & ~y] = n0, n1
            m_pairs += n1 * n0
        return w / m_pairs

    out = {'years': [int(u) for u in uy], 'band': 1.96 / np.sqrt(k - 1), 'contrasts': {}}
    for metric, strata in (('pooled', one), ('within', stations)):
        w = weights(strata)
        h_w = np.array([w[years == u].sum() for u in uy]) / 2
        out[f'leverage_{metric}'] = {'raw': [float(h_raw.min()), float(h_raw.max())],
                                     'weighted': [float(h_w.min()), float(h_w.max())]}
        for a, b in PAIRS:
            _, psi_a, _ = _within_components(y, probs[a], strata)
            _, psi_b, _ = _within_components(y, probs[b], strata)
            t = np.array([(psi_a - psi_b)[years == u].sum() for u in uy])
            se_raw = float(np.sqrt(np.sum(t ** 2 / (1 - h_raw))))
            se_w = float(np.sqrt(np.sum(t ** 2 / (1 - h_w))))
            if metric == 'pooled':
                ref = cluster_robust_delta(y, probs[a], probs[b], years).se_cr2
            else:
                ref = cluster_robust_within_delta(y, probs[a], probs[b], stations, years).se_cr2
            assert abs(se_raw - ref) < 1e-12 * max(1.0, ref), (a, b, metric, se_raw, ref)
            tc = t - t.mean()
            r1 = float(np.sum(tc[1:] * tc[:-1]) / np.sum(tc ** 2))
            out['contrasts'].setdefault(f'{a}-{b}', {})[metric] = {
                'se_cr2': se_raw, 'se_cr2_class_weighted': se_w, 'relative_change': se_w / se_raw - 1, 'lag1': r1}
    return out, n_u


def design_effects(n_years):
    eupp = json.load(open(EXP80, encoding='utf-8'))
    refit = json.load(open(os.path.join(REFIT, 'analysis.json'), encoding='utf-8'))
    weeks = pd.read_csv(CASES, usecols=['week'])['week'].value_counts().to_numpy()
    ratios = {
        'eupp_weeks': [eupp['family'][f][m]['ratio_cr1_iid'] for f in eupp['family'] for m in ('pooled', 'within')],
        'precipitation_years': [v[m]['ratio_cr1_iid'] for fam in ('classical', 'hybrid')
                                for v in refit['families'][fam].values() for m in ('pooled', 'within')],
    }
    sizes = {'eupp_weeks': weeks, 'precipitation_years': n_years}
    out = {}
    for k, r in ratios.items():
        n = np.asarray(sizes[k], dtype=float)
        m, cv = n.mean(), n.std() / n.mean()
        deff = np.square(r)
        rho = (deff - 1) / ((1 + cv ** 2) * m - 1)
        out[k] = {'clusters': int(n.size), 'mean_size': float(m), 'cv_size': float(cv),
                  'ratio': [float(min(r)), float(max(r))], 'design_effect': [float(deff.min()), float(deff.max())],
                  'rho': [float(rho.min()), float(rho.max())]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; refusing to overwrite (use --out)')
    bias = external_bias()
    prec, n_years = precipitation()
    res = {'external_bias': bias, 'precipitation': prec, 'design_effects': design_effects(n_years)}
    b = [abs(v['bias_sd']) for v in bias.values()]
    m = [abs(v['bias_mcse']) for v in bias.values()]
    ch = [abs(c[x]['relative_change']) for c in prec['contrasts'].values() for x in ('pooled', 'within')]
    r1 = {x: [c[x]['lag1'] for c in prec['contrasts'].values()] for x in ('pooled', 'within')}
    res['summary'] = {'max_abs_bias_sd': max(b), 'max_abs_bias_mcse': max(m), 'max_abs_se_change': max(ch),
                      'lag1_mean': float(np.mean(r1['pooled'] + r1['within'])),
                      'lag1_range': [float(min(r1['pooled'] + r1['within'])), float(max(r1['pooled'] + r1['within']))]}
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res['summary'], indent=1))
    print(json.dumps(res['design_effects'], indent=1))


if __name__ == '__main__':
    main()
