#!/usr/bin/env python3
"""
exp70_joint_holm.py - family-wise sensitivity of the co-primary decision rule (refit v3; not in the deposited plan)
================================================================================================================
The deposited rule applies Holm within each co-primary metric and calls a difference resolved after Holm when it passes
on both. That controls the error of each contrast (intersection-union), but the family-wise error of the joint claims
is only bounded by 2 alpha. This sensitivity analysis uses, for each contrast, the joint p-value
p_joint = max(p_pooled, p_within) when the two CR2 estimates have the same sign (1 otherwise), which is a valid
p-value for the null that the difference is not positive on both metrics, and applies Holm to the p_joint of each
declared family. It reads only results/refit_v3/analysis.json (no refit, no new predictions).

  python code/local_experiments/exp70_joint_holm.py
Output: results/local_exp70_joint_holm.json
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALPHA = 0.05


def holm(pvals: dict[str, float]) -> dict[str, bool]:
    order = sorted(pvals, key=pvals.get)
    out, m, stop = {}, len(order), False
    for i, k in enumerate(order):
        stop = stop or pvals[k] > ALPHA / (m - i)
        out[k] = not stop
    return out


def main():
    a3 = json.load(open(os.path.join(ROOT, 'results', 'refit_v3', 'analysis.json')))
    res = {'alpha': ALPHA, 'families': {}}
    for fam, rows in a3['families'].items():
        pj = {}
        for k, v in rows.items():
            p, w = v['pooled'], v['within']
            same = (p['delta'] > 0) == (w['delta'] > 0)
            pj[k] = max(p['p_cr2'], w['p_cr2']) if same else 1.0
        dec = holm(pj)
        res['families'][fam] = {
            k: {'p_joint': pj[k], 'same_sign': pj[k] < 1.0,
                'resolved_joint_unadjusted': pj[k] <= ALPHA,
                'resolved_joint_holm': dec[k],
                'resolved_holm_deposited': bool(v['pooled']['resolved_holm'] and v['within']['resolved_holm'])}
            for k, v in rows.items()}
    res['changed'] = sorted(k for f in res['families'].values() for k, v in f.items()
                            if v['resolved_joint_holm'] != v['resolved_holm_deposited'])
    out = os.path.join(ROOT, 'results', 'local_exp70_joint_holm.json')
    with open(out, 'w') as fh:
        json.dump(res, fh, indent=2)
    for fam, rows in res['families'].items():
        for k, v in sorted(rows.items(), key=lambda kv: kv[1]['p_joint']):
            print(f"{fam:10s} {k:28s} p_joint={v['p_joint']:.3f} holm={v['resolved_joint_holm']}")
    print('changed:', res['changed'], '->', out)


if __name__ == '__main__':
    main()
