#!/usr/bin/env python3
"""
make_validation_figs.py - Figures 4 and 5 of the main text (style of make_forest_v3.py)
======================================================================================
fig_external_coverage: coverage of the 95 % interval for the true difference on the semi-synthetic benchmark, by
    scenario (S0-S2), declared contrast (C1-C3) and procedure (DeLong, CR1 with a normal reference, CR2, delete-one-cell
    jackknife). Reads results/json/results_exp65_external_v2_score.json (DeLong, CR2; Table S26),
    results/local_exp86_external_cr1z.json (CR1-z; Table S27) and results/local_exp87_external_jackknife_wild.json
    (jackknife; Table S27). Band: 0.95 +/- 1.96 Monte Carlo standard errors for 2,000 test sets.
fig_eupp: EUPPBench frost forecasts, F1-F5, pooled and within-station AUC, 95 % DeLong and CR2 intervals from
    results/local_exp80_eupp_analysis.json (the single run of exp80; Table 3). [R]: resolved after Holm on the joint
    p-value; [MD]: metric-dependent.

  python scripts/make_validation_figs.py      # -> paper/figs/fig_external_coverage.pdf/.png, fig_eupp.pdf/.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, 'paper', 'figs')
MINUS = '−'
INK, MUTED, GRID, BAND = '#0b0b0b', '#52514e', '#e4e3df', '#f6ead2'
CR2, DELONG, CR1Z, JK = '#2a78d6', '#8a8985', '#c26a1b', '#1f8a70'   # palette validated (dataviz validator)
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': INK, 'pdf.fonttype': 42})


def load(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return json.load(fh)


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, f'{name}.pdf'), bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(os.path.join(FIGS, f'{name}.png'), dpi=200, bbox_inches='tight', metadata={'Software': None})
    print(f'wrote {name}.pdf/.png')


def external_coverage():
    e65 = load('results/json/results_exp65_external_v2_score.json')['scenarios']
    e86 = load('results/local_exp86_external_cr1z.json')['scenarios']
    e87 = load('results/local_exp87_external_jackknife_wild.json')['scenarios']
    procs = [('DeLong', DELONG, 'o', lambda s, c: e65[s]['contrasts'][c]['delong']['coverage']),
             ('CR1, normal reference', CR1Z, '^', lambda s, c: e86[s]['contrasts'][c]['cr1_z']['coverage']),
             ('CR2 (primary)', CR2, 's', lambda s, c: e65[s]['contrasts'][c]['cr2']['coverage']),
             ('Jackknife', JK, 'D', lambda s, c: e87[s]['contrasts'][c]['jackknife_t']['coverage'])]
    for s in e65:   # the replays reproduce the deposited CR2 coverage exactly
        for c in ('C1', 'C2', 'C3'):
            assert e86[s]['contrasts'][c]['cr2_t']['coverage'] == e65[s]['contrasts'][c]['cr2']['coverage']
    n = e65['S0']['n_draws']
    mc = 1.959964 * np.sqrt(0.95 * 0.05 / n)
    titles = {'S0': 'S0: no cell effects', 'S1': 'S1: moderate cell effects', 'S2': 'S2: strong cell effects'}
    # all four comparisons, C0 (two random forests on different label draws) included: its true difference is not
    # zero, so the main text reports it like the others (review of 2026-12-14)
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.0), sharey=True)
    for ax, s in zip(axes, ('S0', 'S1', 'S2')):
        ax.axhspan(0.95 - mc, 0.95 + mc, color=BAND, lw=0, zorder=0)
        ax.axhline(0.95, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for i, c in enumerate(('C1', 'C2', 'C3', 'C0')):
            for j, (_, col, mk, f) in enumerate(procs):
                ax.plot(i + (j - 1.5) * 0.17, f(s, c), marker=mk, ms=6 if j == 2 else 5.2, color=col, mec='#fcfcfb',
                        mew=0.7, ls='none', zorder=5)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['C1\nRF ' + MINUS + '\nLR', 'C2\nXGB ' + MINUS + '\nRF', 'C3\nMLP ' + MINUS + '\nRF',
                            'C0\nRF(A) ' + MINUS + '\nRF(B)'], fontsize=8)
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(titles[s], fontsize=10, color=INK)
        ax.grid(axis='y', color=GRID, lw=0.6, zorder=0.5)
        ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('Coverage of the true difference')
    axes[0].set_ylim(0.40, 1.0)
    handles = [plt.Line2D([], [], color=col, marker=mk, ms=5.5, ls='none', mec='#fcfcfb') for _, col, mk, _ in procs]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc=BAND, ec=MUTED, lw=0.6, ls=(0, (3, 2))))
    fig.legend(handles, [p[0] for p in procs] + ['0.95 ± Monte Carlo error'], loc='lower center',
               bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=8.5, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    save(fig, 'fig_external_coverage')


def eupp():
    fam = load('results/local_exp80_eupp_analysis.json')['family']
    names = {'F1': 'F1  EMOS ' + MINUS + ' RAW-LR', 'F2': 'F2  MBM ' + MINUS + ' EMOS', 'F3': 'F3  DRN ' + MINUS + ' EMOS',
             'F4': 'F4  ANET ' + MINUS + ' EMOS', 'F5': 'F5  ANET ' + MINUS + ' DRN'}
    fs = ['F1', 'F2', 'F3', 'F4', 'F5']
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True, sharex=True)
    for ax, m, title in zip(axes, ('pooled', 'within'), ('Pooled AUC', 'Within-station AUC')):
        ax.axvline(0, color=INK, lw=1.2, zorder=1)
        for i, f in enumerate(fs):
            r = fam[f][m]
            y = -i
            for off, ci, col, mk, lw in ((0.14, r['ci'], CR2, 's', 2.8), (-0.14, r['ci_delong'], DELONG, 'o', 1.4)):
                ax.plot(ci, [y + off] * 2, color=col, lw=lw, solid_capstyle='round', zorder=5)
                ax.plot(r['delta'], y + off, marker=mk, ms=5.2, color=col, mec='#fcfcfb', mew=0.7, zorder=6)
        ax.set_title(title, fontsize=10.5, color=INK)
        ax.grid(axis='x', color=GRID, lw=0.6, zorder=0.5)
        ax.set_axisbelow(True)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y', length=0)
    labels = []
    for f in fs:
        c = fam[f]
        mark = '  [R]' if c['resolved_after_holm'] else ('  [MD]' if c['verdict'] == 'metric-dependent' else '')
        labels.append(names[f] + mark)
    axes[0].set_yticks([-i for i in range(len(fs))])
    axes[0].set_yticklabels(labels)
    for t in axes[0].get_yticklabels():
        if t.get_text().endswith('[R]'):
            t.set_fontweight('bold')
    axes[0].set_ylim(-len(fs) + 0.45, 0.55)
    fig.supxlabel(f'Difference in AUC (A {MINUS} B)', x=0.62, fontsize=10, color=INK)
    handles = [plt.Line2D([], [], color=CR2, lw=2.6, marker='s', ms=4.5, mec='#fcfcfb'),
               plt.Line2D([], [], color=DELONG, lw=1.4, marker='o', ms=4.5, mec='#fcfcfb')]
    fig.legend(handles, ['CR2, week clusters (primary)', 'DeLong (independent cases)'], loc='lower center',
               bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig_eupp')


if __name__ == '__main__':
    external_coverage()
    eupp()
