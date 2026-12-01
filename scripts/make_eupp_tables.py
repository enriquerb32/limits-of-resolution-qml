#!/usr/bin/env python3
"""Rows of the supplement tables of the EUPPBench case study, from results/local_exp80_eupp_analysis.json (no statistic
is recomputed). Prints them; tests/manuscript/test_eupp.py checks that paper/supp.tex holds exactly these rows."""
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'results' / 'local_exp80_eupp_analysis.json'
LABEL = {'F1': 'F1 EMOS $-$ RAW-LR', 'F2': 'F2 MBM $-$ EMOS', 'F3': 'F3 DRN $-$ EMOS', 'F4': 'F4 ANET $-$ EMOS',
         'F5': 'F5 ANET $-$ DRN'}
SHORT = {'metric-dependent': 'MD', 'not resolved': '--'}
END = ' \\\\'


def pval(p):
    return '$<$0.001' if p < 0.0005 else f'{p:.3f}'


def diff(m, ci='ci'):
    return f"${m['delta']:+.4f}$ $[{m[ci][0]:+.4f},{m[ci][1]:+.4f}]$"


def letter(c):
    """R: resolved after Holm; (R): before Holm only; ^n: not equivalent within the margin."""
    v = SHORT.get(c['verdict']) or ('R' if c['resolved_after_holm'] else '(R)')
    return v if c['equivalent'] else v + '$^{n}$'


def methods(r):
    return [f"{k} & {v['pooled']:.4f} & {v['within']:.4f} & {v['brier_share']:.4f}{END}" for k, v in r['auc'].items()]


def details(r):
    out = []
    for f, c in r['family'].items():
        for i, m in enumerate(('pooled', 'within')):
            x = c[m]
            out.append(f"{LABEL[f] if i == 0 else ''} & {m} & {pval(x['p'])} & $[{x['ci_delong'][0]:+.4f},{x['ci_delong'][1]:+.4f}]$ & "
                       f"{x['ratio_cr1_iid']:.2f} & {x['mde']:.4f} $[{x['mde_ci'][0]:.4f},{x['mde_ci'][1]:.4f}]$ & "
                       f"{pval(x['p_tost'])} & {x['smallest_margin']:.4f}{END}")
    return out


def sensitivity(r):
    variants = [r['family'], r['score_sensitivity']['mean'], r['score_sensitivity']['share'],
                *(r['cluster_sensitivity'][k] for k in ('days', '2 weeks', '4 weeks')), r['full_year']]
    return [f'{LABEL[f]} & ' + ' & '.join(f"{letter(v[f])} {pval(v[f]['p_holm_joint'])}" for v in variants) + END for f in LABEL]


def secondary(r):
    rows = [(k.replace('-', ' $-$ ', 1), c) for k, c in r['secondary'].items()]
    rows += [('AR-EMOS $-$ EMOS, own cases', r['ar_emos']['own cases']), ('AR-EMOS $-$ EMOS, gaps filled', r['ar_emos']['filled with RAW-LR'])]
    out = []
    for name, c in rows:
        v = SHORT.get(c['verdict'], 'R') + ('' if c['equivalent'] else '$^{n}$')
        out.append(f"{name} & {diff(c['pooled'])} & {diff(c['within'])} & {v}{END}")
    return out


def brier(r):
    return [f"{LABEL[f]} & {diff(b)} & {pval(b['p'])}{END}" for f, b in r['brier'].items()]


BLOCKS = {'tab:eupp_methods': methods, 'tab:eupp_details': details, 'tab:eupp_sens': sensitivity, 'tab:eupp_secondary': secondary,
          'tab:eupp_brier': brier}


def blocks():
    r = json.loads(SRC.read_text(encoding='utf-8'))
    return {k: f(r) for k, f in BLOCKS.items()}


if __name__ == '__main__':
    for label, rows in blocks().items():
        print(f'% {label}')
        print('\n'.join(rows))
