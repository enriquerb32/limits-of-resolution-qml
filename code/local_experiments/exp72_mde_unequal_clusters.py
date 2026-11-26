#!/usr/bin/env python3
"""
exp72_mde_unequal_clusters.py - why the a priori MDE of the external benchmark was optimistic (post hoc, exploratory)
=====================================================================================================================
Not in the deposited record (audit/prediction_external_v2.txt): added in revision (reviewer comment 3). The record
inflated the iid Hanley-McNeil MDE by sqrt(1 + (m - 1) rho), with m the MEDIAN cell size of the 39 test cells (27 rows)
and rho the ANOVA intraclass correlation of the influence values on the validation cells. The small tests draw cells
of 10-60 rows, so the design effect of unequal cluster sizes (Eldridge, Ashby & Kerry 2006),
1 + ((1 + cv^2) m_bar - 1) rho, is the first-order correction. This script recomputes the a priori MDE of every
declared contrast and scenario with (a) the record (median m), (b) the mean m and (c) the unequal-size design effect,
and compares each with the empirical MDE (2.80 x SD of the 2,000 small-test estimates). Both the recorded a priori and
the empirical MDE use the normal multiplier 2.80, so the t multiplier of CR2 does not enter this comparison.

  python code/local_experiments/exp72_mde_unequal_clusters.py
Reads results/local_exp65_external_v2.json, results/json/results_exp65_external_v2_score.json.
Output: results/local_exp72_mde_unequal_clusters.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import design_effect  # noqa: E402

TRUTH = os.path.join(ROOT, 'results', 'local_exp65_external_v2.json')
SCORE = os.path.join(ROOT, 'results', 'json', 'results_exp65_external_v2_score.json')
OUT = os.path.join(ROOT, 'results', 'local_exp72_mde_unequal_clusters.json')


def main():
    t, s = json.load(open(TRUTH)), json.load(open(SCORE))
    sizes = np.array(t['population']['block_rows'], dtype=float)
    m_med, m_bar = float(np.median(sizes)), float(sizes.mean())
    cv2 = float(sizes.var() / m_bar ** 2)
    rows = []
    for sc, v in t['scenarios'].items():
        for c, d in v['a_priori_mde'].items():
            rho, base = d['icc_influence'], d['mde_iid']
            emp = s['scenarios'][sc]['contrasts'][c]['empirical_mde']
            rec = base * np.sqrt(max(0.0, 1 + (m_med - 1) * rho))
            assert abs(rec - d['mde_a_priori']) < 1e-12, (sc, c)        # reproduces the recorded value
            mean_m = base * np.sqrt(design_effect(sizes, rho, unequal=False))
            uneq = base * np.sqrt(design_effect(sizes, rho, unequal=True))
            # decomposition: iid part (Hanley-McNeil against the median DeLong half-width of the small tests) and the
            # design effect the small tests actually had, with the icc it implies under the unequal-size formula
            iid_obs = 2.80 * s['scenarios'][sc]['contrasts'][c]['delong']['median_halfwidth'] / 1.959964
            de_obs = (emp / iid_obs) ** 2
            m_eff = m_bar * (1 + cv2)
            rows.append(dict(scenario=sc, contrast=c, icc=rho, mde_iid=base, empirical=emp,
                             recorded=rec, mean_m=mean_m, unequal=uneq,
                             ratio_recorded=rec / emp, ratio_mean_m=mean_m / emp, ratio_unequal=uneq / emp,
                             ratio_iid=base / emp, mde_iid_observed=iid_obs, ratio_hm_to_delong=base / iid_obs,
                             design_effect_observed=de_obs, icc_implied=(de_obs - 1) / (m_eff - 1)))
    rng = {k: [float(min(r[k] for r in rows)), float(max(r[k] for r in rows))]
           for k in ('ratio_iid', 'ratio_recorded', 'ratio_mean_m', 'ratio_unequal', 'ratio_hm_to_delong',
                     'design_effect_observed', 'icc_implied')}
    gain = [r['unequal'] / r['recorded'] for r in rows]
    pos = [r for r in rows if r['icc'] > 0]
    out = dict(sizes=dict(n=int(sizes.size), min=float(sizes.min()), max=float(sizes.max()), median=m_med, mean=m_bar,
                          cv2=cv2), rows=rows, ranges=rng,
               gain_unequal_over_recorded=[float(min(gain)), float(max(gain))],
               ratio_unequal_positive_icc=[float(min(r['ratio_unequal'] for r in pos)),
                                           float(max(r['ratio_unequal'] for r in pos))],
               median_ratio=dict(recorded=float(np.median([r['ratio_recorded'] for r in rows])),
                                 unequal=float(np.median([r['ratio_unequal'] for r in rows]))))
    for r in rows:
        print(f"{r['scenario']} {r['contrast']} icc {r['icc']:+.3f} emp {r['empirical']:.4f} | rec {r['ratio_recorded']:.2f}"
              f" mean-m {r['ratio_mean_m']:.2f} unequal {r['ratio_unequal']:.2f} iid {r['ratio_iid']:.2f}"
              f" | HM/DeLong {r['ratio_hm_to_delong']:.2f} DE obs {r['design_effect_observed']:.2f}"
              f" icc implied {r['icc_implied']:+.3f}")
    print('sizes', out['sizes'], 'ranges', rng, 'gain', out['gain_unequal_over_recorded'], 'median', out['median_ratio'])
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=2)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
