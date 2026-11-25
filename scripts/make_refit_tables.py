#!/usr/bin/env python3
"""
make_refit_tables.py - LaTeX rows of the refit v3 tables of the supplement, from the archived JSON (no recomputation)
===================================================================================================================
Reads results/refit_v3/{analysis,search_*,final_*}.json, results/refit_v3/trees/v2_tuned_params.json and
results/local_exp69_archived_vs_refit_v3.json, and prints the body rows of tab:refit_search, tab:refit_models,
tab:refit_interface, tab:refit_secondary, tab:refit_clim and tab:refit_vs_archived, so that the printed numbers are
the archived ones (tests/manuscript/ checks them as well).

  python scripts/make_refit_tables.py > paper/refit_rows.txt
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R3 = os.path.join(ROOT, 'results', 'refit_v3')
NAME = {'RF': 'Random Forest', 'XGB': 'XGBoost', 'PureLSTM': 'Standalone LSTM', 'LSTM_QNN': 'LSTM+QNN',
        'QTL_FIXED': 'LSTM+QTL', 'CTRL_LINEAR4D': 'Linear-4D', 'FOURIER1': 'Fourier-1', 'FOURIER2': 'Fourier-2',
        'FOURIER3': 'Fourier-3', 'FOURIER4': 'Fourier-4', 'FOURIER_FULL1': 'Full Fourier-1',
        'FOURIER_FULL2': 'Full Fourier-2', 'FOURIER_FULL4': 'Full Fourier-4', 'FROZEN_RANDOM': 'Frozen random circuit',
        'FROZEN_IDENTITY': 'Frozen zero-angle circuit', 'QTL_CLASSICAL': 'QTL-classical',
        'QTL_TENSOR1': 'QTL tensor-81', 'CLIM': 'Climatology'}
VERD = {'resolved': 'R', 'metric-dependent': 'MD', 'not resolved': '--'}


def s(x, d=4):
    return f'{x:+.{d}f}'.replace('+', '$+$').replace('-', '$-$')


def p(x):
    return '$<0.001$' if x < 0.001 else f'{x:.3f}'


def ci(c):
    return f'$[{c[0]:+.3f},{c[1]:+.3f}]$'.replace('+-', '-')


def pair_label(k):
    a, b = k.split('-', 1)
    return f'{NAME[a]} $-$ {NAME[b]}'


def contrast_rows(rows):
    out = []
    for k, v in rows.items():
        for i, m in enumerate(('pooled', 'within')):
            x = v[m]
            lab = pair_label(k) if i == 0 else ''
            ver = (VERD[v['verdict']] + ('$^{\\mathrm{H}}$' if v.get('resolved_after_holm') else '')) if i == 0 else ''
            out.append(f"{lab} & {m} & ${x['delta']:+.4f}$ & {p(x['p_delong'])} & {ci(x['ci_cr2'])} ({p(x['p_cr2'])}) & "
                       f"{ci(x['ci_years_seeds'])} & {x['ratio_cr1_iid']:.2f} & {x['mde_cr2']:.3f} & "
                       f"{x['p_tost']:.3f} & {ver} \\\\")
    return out


def main():
    a = json.load(open(os.path.join(R3, 'analysis.json'), encoding='utf-8'))
    print('% tab:refit_search')
    for m in ['PureLSTM', 'LSTM_QNN', 'QTL_FIXED', 'CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2', 'FOURIER3', 'FOURIER4',
              'FOURIER_FULL1', 'FOURIER_FULL2', 'FOURIER_FULL4']:
        sr = json.load(open(os.path.join(R3, f'search_{m}.json'), encoding='utf-8'))
        fi = json.load(open(os.path.join(R3, f'final_{m}.json'), encoding='utf-8'))
        c = sr['selected']['params']
        ep = [f['starts'][f['start_chosen']]['epochs_run'] for f in fi['fits']]
        print(f"{NAME[m]} & {c['lr']:.4f} & {c['wd']:.1e} & {c['epochs']} & {c['patience']} & {c['batch']} & "
              f"{sr['selected']['mean_val_auc']:.3f} & {min(ep)}--{max(ep)} \\\\".replace('e-0', 'e-'))
    tp = json.load(open(os.path.join(R3, 'trees', 'v2_tuned_params.json'), encoding='utf-8'))
    print('% trees', json.dumps(tp))
    print('% tab:refit_models')
    order = ['CLIM', 'RF', 'XGB', 'PureLSTM', 'LSTM_QNN', 'QTL_FIXED', 'CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2',
             'FOURIER3', 'FOURIER4', 'FOURIER_FULL1', 'FOURIER_FULL2', 'FOURIER_FULL4', 'FROZEN_RANDOM',
             'FROZEN_IDENTITY', 'QTL_CLASSICAL', 'QTL_TENSOR1']
    for m in order:
        x = a['auc'][m]
        sd = (lambda v: '--' if m == 'CLIM' else f'{v:.4f}')
        print(f"{NAME[m]} & {x['pooled']:.4f} & {sd(x['pooled_sd'])} & {x['within']:.4f} & {sd(x['within_sd'])} & "
              f"${x['pooled'] - a['auc']['LSTM_QNN']['pooled']:+.4f}$ \\\\")
    print('% tab:refit_interface')
    print('\n'.join(contrast_rows(a['families']['interface'])))
    print('% tab:refit_secondary')
    print('\n'.join(contrast_rows(a['secondary'])))
    print('% tab:refit_clim')
    print('\n'.join(contrast_rows(a['vs_climatology'])))
    print('% brier')
    b = a['brier']
    print(f"Climatology & -- & {b['clim_raw']:.4f} & {b['clim_platt']:.4f} & 0 & -- \\\\")
    for m, x in b['models'].items():
        print(f"{NAME[m]} & {a['auc'][m]['pooled']:.4f} & {x['brier_raw']:.4f} & {x['brier_platt']:.4f} & "
              f"${x['bss_vs_platt_clim']:+.3f}$ & {ci(x['ci_cr2']).replace('.3f', '.4f')} ({p(x['p_cr2'])}) \\\\")
    print('% tab:refit_vs_archived')
    e = json.load(open(os.path.join(ROOT, 'results', 'local_exp69_archived_vs_refit_v3.json'), encoding='utf-8'))
    for m, x in e['models'].items():
        print(f"{NAME[m]} & {x['archived']:.4f} & {x['refit']:.4f} & ${x['delta']:+.4f}$ & {ci(x['ci95_year_block'])} \\\\")
    for k in e['families']['archived']:
        xa, xr = e['families']['archived'][k], e['families']['refit_v3'][k]
        print(f"{pair_label(k)} & ${xa['delta']:+.4f}$ ({p(xa['p_cr2'])}) & ${xr['delta']:+.4f}$ ({p(xr['p_cr2'])}) \\\\")
    np.seterr(all='ignore')


if __name__ == '__main__':
    main()
