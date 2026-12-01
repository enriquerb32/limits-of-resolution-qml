#!/usr/bin/env python3
"""
exp77_years_needed.py - how many test years would resolve a given AUC difference?
=====================================================================================================================
Not in the deposited plan; planning arithmetic on the archived refit, no refit and no simulation. For every declared
contrast and co-primary metric, the number K of test years at which the 80 %-power MDE of CR2 (5 % two-sided, one
metric, unadjusted) falls to a target:

    MDE(K) = (t_{0.975,nu(K)} + t_{0.80,nu(K)}) * SE * sqrt(K0 / K),   nu(K) = nu0 * (K - 1) / (K0 - 1)

with K0 = 19 years, SE and nu0 of the archived contrast. Assumes that added years are independent clusters with the
same mix of stations and months, that the dependence within years and the correlation between the models stay the same,
and that SE is the true standard error; the interval uses nu0 SE^2 / sigma^2 ~ chi^2_nu0.

  python code/local_experiments/exp77_years_needed.py
Output: results/local_exp77_years_needed.json (refuses to overwrite; use a fresh path with --out)
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import bell_mccaffrey_df  # noqa: E402
from qml_resolution.report import mde_t  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp77_years_needed.json')
TARGETS = (0.01, 0.02, 0.03)
K0 = 19


def years_needed(se, nu0, target):
    """Smallest K >= 3 with MDE(K) <= target."""
    k = 3
    while mde_t(se * np.sqrt(K0 / k), nu0 * (k - 1) / (K0 - 1)) > target:
        k += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists: write to a fresh path')
    with open(os.path.join(ROOT, 'results', 'refit_v3', 'analysis.json'), encoding='utf-8') as fh:
        fam = json.load(fh)['families']
    contrasts = {}
    for rows in fam.values():
        for key, v in rows.items():
            out = {}
            for m in ('pooled', 'within'):
                se, nu = v[m]['se_cr2'], NU
                lo, hi = (se * np.sqrt(nu / stats.chi2.ppf(q, nu)) for q in (0.975, 0.025))
                assert abs(mde_t(se, nu) - v[m]['mde_cr2']) < 1e-6, (key, m)
                out[m] = {'se_cr2': se, 'mde_19': v[m]['mde_cr2'],
                          'years': {str(t): {'point': years_needed(se, nu, t), 'low': years_needed(lo, nu, t),
                                             'high': years_needed(hi, nu, t)} for t in TARGETS}}
            contrasts[key] = out
            print(key, {m: {t: tuple(y.values()) for t, y in out[m]['years'].items()} for m in out}, flush=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump({'K0': K0, 'nu': NU, 'targets': TARGETS, 'contrasts': contrasts}, fh, indent=1)


def _nu():
    """Bell-McCaffrey degrees of freedom of the 19 year sizes."""
    with open(os.path.join(ROOT, 'results', 'refit_v3', 'test_rows.csv'), encoding='utf-8') as fh:
        sizes = Counter(r['year'] for r in csv.DictReader(fh))
    assert len(sizes) == K0
    return bell_mccaffrey_df(list(sizes.values()))


NU = _nu()

if __name__ == '__main__':
    main()
