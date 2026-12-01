#!/usr/bin/env python3
"""
exp76_sign_flip_conditional.py - cluster sign-flip test on the refit, and why CR2 undercovers when its SE is small
================================================================================================================
Not in the deposited plan. Two checks, from archived predictions only (no refit):

1. Sign-flip test over calendar years. For each contrast of the three declared families and each co-primary metric,
   the difference is the sum of 19 yearly contributions (the influence values of the CR2 procedure, uncentred:
   T_u + delta * n_u / N). Under a null in which these contributions are symmetric around zero, every one of the 2^19
   sign patterns is equally likely; the p-value is the share of patterns with |sum| >= |delta| (exhaustive). It uses
   the same linearisation as CR2 but no variance estimate and no t reference. Also given: the p-value of CR2 with its
   standard error floored at the DeLong one in every case (not only when the trigger of protocol item 1 fires).
2. Conditional coverage in normal theory. For a t interval with nu degrees of freedom, estimate and standard error
   independent, the coverage among samples whose standard error is at most c times its true value (numerical
   integration over the chi distribution). No clusters and no models are involved.

  python code/local_experiments/exp76_sign_flip_conditional.py
Output: results/local_exp76_sign_flip_conditional.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import integrate, stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import cluster_robust_delta, cluster_robust_within_delta  # noqa: E402
from qml_resolution.auc import delong_components  # noqa: E402
from qml_resolution.resampling import _within_components  # noqa: E402

RUN = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp76_sign_flip_conditional.json')
CUTS = (0.72, 0.59)


def load():
    with open(os.path.join(RUN, 'test_rows.csv'), encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r['y_te']) for r in rows])
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'] for r in rows])
    t = np.load(os.path.join(RUN, 'trees', 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(t['y_te'].astype(int), y)
    return y, years, stations, {'RF': t['train_only_RF_probs'], 'XGB': t['train_only_XGB_probs']}


def probs(name, cache):
    if name not in cache:
        z = np.load(os.path.join(RUN, f'final_{name}_probs.npz'))
        cache[name] = next(z[k] for k in z.files if z[k].ndim == 2 and z[k].shape[1] == 533)
    return cache[name]


def influence_pooled(y, a, b, delta):
    lab = y.astype(bool)
    ca, cb = delong_components(lab, a).seed_mean(), delong_components(lab, b).seed_mean()
    psi = np.empty(y.size)
    psi[lab] = (ca.v10[0] - cb.v10[0] - delta) / lab.sum()
    psi[~lab] = (ca.v01[0] - cb.v01[0] - delta) / (~lab).sum()
    return psi


def sign_flip(contrib):
    k = contrib.size
    signs = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) * 2 - 1
    return float(np.mean(np.abs(signs @ contrib) >= abs(contrib.sum()) - 1e-12))


def conditional_coverage(nu, c):
    q = stats.t.ppf(0.975, nu)
    chi = stats.chi(nu)
    num = integrate.quad(lambda s: (2 * stats.norm.cdf(q * s) - 1) * chi.pdf(s * np.sqrt(nu)) * np.sqrt(nu), 0, c)[0]
    return float(num / chi.cdf(c * np.sqrt(nu)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; use a fresh path with --out')
    y, years, stations, cache = load()
    with open(os.path.join(RUN, 'analysis.json'), encoding='utf-8') as fh:
        fam = json.load(fh)['families']
    inv = np.unique(years, return_inverse=True)[1]
    n_u = np.bincount(inv)
    res, seen = {'n_clusters': int(n_u.size), 'contrasts': {}}, set()
    for f, rows in fam.items():
        for key, arch in rows.items():
            if key in seen:
                continue
            seen.add(key)
            na, nb = key.split('-')
            a, b = probs(na, cache), probs(nb, cache)
            lab = y.astype(bool)
            rp = cluster_robust_delta(y, a, b, years)
            rw = cluster_robust_within_delta(y, a, b, stations, years)
            psi = {'pooled': influence_pooled(y, a, b, rp.delta),
                   'within': _within_components(lab, a, stations)[1] - _within_components(lab, b, stations)[1]}
            out = {'family': f}
            for m, r in (('pooled', rp), ('within', rw)):
                assert abs(r.delta - arch[m]['delta']) < 1e-9, key
                contrib = np.bincount(inv, weights=psi[m]) + r.delta * n_u / y.size
                se = max(r.se_cr2, r.se_iid)
                out[m] = {'delta': r.delta, 'p_cr2': arch[m]['p_cr2'], 'p_sign_flip': sign_flip(contrib),
                          'p_always_floored': float(2 * stats.t.sf(abs(r.delta) / se, r.df)),
                          'years_same_sign': int((np.sign(contrib) == np.sign(r.delta)).sum())}
            res['contrasts'][key] = out
            print(key, {m: (round(out[m]['p_cr2'], 4), round(out[m]['p_sign_flip'], 4),
                            round(out[m]['p_always_floored'], 4)) for m in ('pooled', 'within')}, flush=True)
    nu = float(rp.df)
    res['normal_theory'] = {'nu': nu, 'q05_se_ratio': float(np.sqrt(stats.chi2.ppf(0.05, nu) / nu)),
                            'coverage': {str(c): conditional_coverage(nu, c) for c in CUTS}}
    flip = [k for k, v in res['contrasts'].items() for m in ('pooled', 'within')
            if (v[m]['p_cr2'] < 0.05) != (v[m]['p_sign_flip'] < 0.05)]
    res['changed_by_sign_flip'] = flip
    res['changed_by_always_flooring'] = [f'{k}/{m}' for k, v in res['contrasts'].items() for m in ('pooled', 'within')
                                         if (v[m]['p_cr2'] < 0.05) != (v[m]['p_always_floored'] < 0.05)]
    res['max_abs_p_difference'] = max(abs(v[m]['p_cr2'] - v[m]['p_sign_flip'])
                                      for v in res['contrasts'].values() for m in ('pooled', 'within'))
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print({k: res[k] for k in ('normal_theory', 'changed_by_sign_flip', 'changed_by_always_flooring',
                               'max_abs_p_difference')})


if __name__ == '__main__':
    main()
