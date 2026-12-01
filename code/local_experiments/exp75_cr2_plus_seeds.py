#!/usr/bin/env python3
"""
exp75_cr2_plus_seeds.py - CR2 with the seed variance added, for the contrasts of the refit
=====================================================================================================================
Not in the deposited plan. exp73 found that the years x seeds percentile interval is somewhat too narrow and that CR2
with the seed variance of both means added covers at 0.950-0.964 with independent years. This script computes that
second interval for the contrasts of the refit, from results/refit_v3/analysis.json only:
    SE^2 = SE_CR2^2 + s_A^2 / S + s_B^2 / S,   t quantile with the Bell-McCaffrey df of CR2,   S = 15 seeds,
with s the standard deviation of the seed AUCs of a model (no seed term for the climatology). The formula assumes that
the seeds of the two models are independent, so the pairs that share a fitted network per seed are left out.

  python code/local_experiments/exp75_cr2_plus_seeds.py
Output: results/local_exp75_cr2_plus_seeds.json
"""
import json
import os

import numpy as np
from scipy.stats import t as student_t

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'results', 'refit_v3', 'analysis.json')
OUT = os.path.join(ROOT, 'results', 'local_exp75_cr2_plus_seeds.json')
S = 15


def main():
    A = json.load(open(SRC, encoding='utf-8'))
    table = {k: v for f in A['families'].values() for k, v in f.items()}
    table.update(A['secondary']); table.update(A['vs_climatology'])
    out, skipped = {}, []
    for key, v in table.items():
        if v['shared_seeds']:
            skipped.append(key)
            continue
        a, b = key.split('-')
        row = {}
        for k in ('pooled', 'within'):
            m = v[k]
            var = sum(A['auc'][x][f'{k}_sd'] ** 2 / S for x in (a, b) if x != 'CLIM')
            h = float(student_t.ppf(0.975, m['df'])) * float(np.sqrt(m['se_cr2'] ** 2 + var))
            row[k] = dict(delta=m['delta'], ci_cr2=m['ci_cr2'], ci_years_seeds=m['ci_years_seeds'],
                          ci_cr2_seeds=[m['delta'] - h, m['delta'] + h])
        out[key] = row
    with open(OUT, 'w', newline='\n') as fh:
        json.dump(dict(config=dict(S=S, source='results/refit_v3/analysis.json'), shared_seeds_left_out=skipped, contrasts=out), fh, indent=2)
    print('wrote', OUT, len(out), 'contrasts; left out:', skipped)


if __name__ == '__main__':
    main()
