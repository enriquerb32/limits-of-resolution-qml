#!/usr/bin/env python3
"""Rows of the EUPPBench tables, from results/local_exp80_eupp_analysis.json (no statistic is recomputed): the
sensitivity table tab:eupp_sens of the main text and the other tables of the supplement. Prints them;
tests/manuscript/test_eupp.py checks that paper/main.tex and paper/supp.tex hold exactly these rows."""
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
    """The verdict before Holm, with the three labels of Box 1 (R, MD, --). The correction is read from the
    Holm-adjusted p-value printed beside it; equivalence is stated in the captions (not_equivalent)."""
    return SHORT.get(c['verdict'], 'R')


def not_equivalent(r):
    """Contrasts that are not equivalent within the margin: (variant, contrast) in tab:eupp_sens and the names of
    tab:eupp_secondary, as the captions state them."""
    sens = [(i, f) for i, v in enumerate(_variants(r)) for f in LABEL if not v[f]['equivalent']]
    sec = [name for name, c in _secondary_rows(r) if not c['equivalent']]
    return sens, sec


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


def _variants(r):
    """Columns of tab:eupp_sens: planned, mean score, share score, daily, 2-week and 4-week clusters, full year."""
    return [r['family'], r['score_sensitivity']['mean'], r['score_sensitivity']['share'],
            *(r['cluster_sensitivity'][k] for k in ('days', '2 weeks', '4 weeks')), r['full_year']]


def sensitivity(r):
    return [f'{LABEL[f]} & ' + ' & '.join(f"{letter(v[f])} {pval(v[f]['p_holm_joint'])}" for v in _variants(r)) + END
            for f in LABEL]


def _secondary_rows(r):
    rows = [(k.replace('-', ' $-$ ', 1), c) for k, c in r['secondary'].items()]
    rows += [('AR-EMOS $-$ EMOS, own cases', r['ar_emos']['own cases']), ('AR-EMOS $-$ EMOS, gaps filled', r['ar_emos']['filled with RAW-LR'])]
    return rows


def secondary(r):
    return [f"{name} & {diff(c['pooled'])} & {diff(c['within'])} & {letter(c)}{END}" for name, c in _secondary_rows(r)]


def brier_cells(r):
    """Last column of tab:eupp (main text; moved there from a supplement table on 2026-12-13): Brier difference and
    its unadjusted CR2 interval, per contrast, the estimate above its interval (macro \\twoline of main.tex)."""
    return {f: f"\\twoline{{${b['delta']:+.4f}$}}{{$[{b['ci'][0]:+.4f},{b['ci'][1]:+.4f}]$}}" for f, b in r['brier'].items()}


BLOCKS = {'tab:eupp_methods': methods, 'tab:eupp_details': details, 'tab:eupp_sens': sensitivity, 'tab:eupp_secondary': secondary}


def blocks():
    r = json.loads(SRC.read_text(encoding='utf-8'))
    return {k: f(r) for k, f in BLOCKS.items()}


if __name__ == '__main__':
    for label, rows in blocks().items():
        print(f'% {label}')
        print('\n'.join(rows))
    print('% tab:eupp, Brier column')
    for f, cell in brier_cells(json.loads(SRC.read_text(encoding='utf-8'))).items():
        print(f'{LABEL[f]}: {cell}')
