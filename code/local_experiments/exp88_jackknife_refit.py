#!/usr/bin/env python3
"""
exp88_jackknife_refit.py - delete-one-year jackknife for the declared contrasts of the refit
=============================================================================================
Not in the deposited plan; added after the results (reviewer question: do the verdicts depend on choosing CR2?).
From archived predictions only (no refit). For each contrast of the three declared families and each co-primary
metric, the difference of 15-seed mean AUCs is recomputed with each of the 19 test years left out. The jackknife
standard error is sqrt((G-1)/G * sum_g (theta_g - theta_bar)^2) and the p-value uses t with G-1 = 18 degrees of
freedom, as in the calibration simulations (Table S of the primary calibration) and exp87. The pooled AUC uses
benchres.jackknife_delta; the within-station AUC recomputes the package's point estimate
(cluster_robust_within_delta(...).delta) on the rows that remain, and the pooled replicates are checked against the
same recomputation.

  python code/local_experiments/exp88_jackknife_refit.py
Output: results/local_exp88_jackknife_refit.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from benchres import cluster_robust_delta, cluster_robust_within_delta, jackknife_delta  # noqa: E402

RUN = os.path.join(ROOT, 'results', 'refit_v3')
OUT = os.path.join(ROOT, 'results', 'local_exp88_jackknife_refit.json')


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


def cols(p, keep):
    p = np.asarray(p)
    return p[..., keep]


def jackknife(theta):
    g = theta.size
    return float(np.sqrt((g - 1) / g * np.sum((theta - theta.mean()) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f'{args.out} exists; use a fresh path with --out')
    y, years, stations, cache = load()
    with open(os.path.join(RUN, 'analysis.json'), encoding='utf-8') as fh:
        fam = json.load(fh)['families']
    uniq = np.unique(years)
    res, seen = {'n_clusters': int(uniq.size), 'df': int(uniq.size - 1), 'contrasts': {}}, set()
    for f, rows in fam.items():
        for key, arch in rows.items():
            if key in seen:
                continue
            seen.add(key)
            na, nb = key.split('-')
            a, b = probs(na, cache), probs(nb, cache)
            jk = jackknife_delta(y, a, b, years)
            reps = {'pooled': [], 'within': []}
            for g in uniq:
                keep = years != g
                reps['pooled'].append(cluster_robust_delta(y[keep], cols(a, keep), cols(b, keep), years[keep]).delta)
                reps['within'].append(cluster_robust_within_delta(
                    y[keep], cols(a, keep), cols(b, keep), stations[keep], years[keep]).delta)
            reps = {m: np.array(v) for m, v in reps.items()}
            assert np.allclose(reps['pooled'], jk.replicates, atol=1e-12), key
            out = {'family': f}
            for m in ('pooled', 'within'):
                delta = arch[m]['delta']
                se = jackknife(reps[m])
                p = float(2 * stats.t.sf(abs(delta) / se, uniq.size - 1))
                out[m] = {'delta': delta, 'se_jackknife': se, 'p_jackknife': p, 'p_cr2': arch[m]['p_cr2'],
                          'se_cr2': arch[m].get('se_cr2')}
            assert abs(jk.delta - out['pooled']['delta']) < 1e-9, key
            assert abs(jk.se - out['pooled']['se_jackknife']) < 1e-12, key
            res['contrasts'][key] = out
            print(key, {m: (round(out[m]['p_cr2'], 4), round(out[m]['p_jackknife'], 4)) for m in ('pooled', 'within')},
                  flush=True)
    res['changed_at_5pct'] = [f'{k}/{m}' for k, v in res['contrasts'].items() for m in ('pooled', 'within')
                              if (v[m]['p_cr2'] < 0.05) != (v[m]['p_jackknife'] < 0.05)]
    res['jackknife_larger_p'] = sum(v[m]['p_jackknife'] >= v[m]['p_cr2']
                                    for v in res['contrasts'].values() for m in ('pooled', 'within'))
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1)
    print({k: res[k] for k in ('changed_at_5pct', 'jackknife_larger_p')})


if __name__ == '__main__':
    main()
