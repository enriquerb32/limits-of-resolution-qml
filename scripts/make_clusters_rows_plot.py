#!/usr/bin/env python3
"""make_clusters_rows_plot.py - resolution against total rows and number of clusters (exp54)
============================================================================================
One panel per dependence pattern; x: total test rows N = K m, y: normal-approximation 80 %-power MDE of the design
based on the Monte Carlo SD, (z_0.975 + z_0.80) x SD of the estimated AUC difference over replications (at a true
difference of 0.02); one line per number of independent clusters K, its points at m = 12, 24, 48 and 96 rows per
cluster. At equal N, a lower line means that more, smaller clusters resolve more. Dotted: c N^{-1/2}, with c fitted
(on the log scale) to the panel with independent test cases, the same line in every panel.

  python scripts/make_clusters_rows_plot.py      # -> paper/figs/fig_clusters_rows.pdf and .png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'results', 'local_exp54_power_clusters_rows.json')
OUT = os.path.join(ROOT, 'paper', 'figs', 'fig_clusters_rows')
TITLES = {'iid': 'Independent test cases', 'specific': 'Scorer-specific year effects',
          'station_year': 'Year × station effects', 'specific_ar1': 'Year effects, AR(1) between years'}
# sequential blues, light to dark with K (dataviz sequential ramp); a marker per K as well, so that the lines can be
# told apart in greyscale (IOP accessibility guidance: colour is never the only means)
COLORS = ['#9ec5f0', '#5d9de6', '#2a78d6', '#164b8c']
MARKERS = ['o', 's', '^', 'D']
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def main():
    R = json.load(open(SRC, encoding='utf-8'))
    rows = [r for r in R['rows'] if r['delta'] == 0.02]
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'pdf.fonttype': 42})
    iid = np.array([(r['K'] * r['m'], r['mde_true']) for r in rows if r['scenario'] == 'iid'])
    c = np.exp(np.mean(np.log(iid[:, 1]) + 0.5 * np.log(iid[:, 0])))  # MDE = c N^{-1/2} on the log scale
    n_all = sorted({r['K'] * r['m'] for r in rows})
    n_ref = np.geomspace(n_all[0], n_all[-1], 50)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), sharex=True, sharey=True)
    for ax, (sc, title) in zip(axes.flat, TITLES.items()):
        ax.plot(n_ref, c / np.sqrt(n_ref), color=MUTED, lw=1.0, ls=(0, (1, 2)), zorder=2)
        for K, col, mk in zip(R['K_grid'], COLORS, MARKERS):
            pts = sorted((K * r['m'], r['mde_true']) for r in rows if r['scenario'] == sc and r['K'] == K)
            n, mde = np.array(pts).T
            ax.plot(n, mde, color=col, lw=1.8, marker=mk, ms=3.8, mec='white', mew=0.5, zorder=3, label=f'K = {K}')
        ax.set_title(title, fontsize=8.5, loc='left', color=INK)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xticks([100, 300, 1000, 3000]); ax.set_xticklabels(['100', '300', '1,000', '3,000'])
        ax.set_yticks([0.01, 0.02, 0.05, 0.1]); ax.set_yticklabels(['0.01', '0.02', '0.05', '0.1'])
        ax.minorticks_off()
        ax.grid(color=GRID, lw=0.5, zorder=0)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('Total test rows N = K m')
    fig.supylabel('Spread-based MDE (AUC)', fontsize=8, x=0.005)
    h, lab = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=MUTED, lw=1.0, ls=(0, (1, 2)))); lab.append('independent rows, $\\propto N^{-1/2}$')
    fig.legend(h, lab, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=8,
               title='independent clusters K (points: m = 12, 24, 48, 96 rows per cluster)', title_fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{OUT}.pdf', bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(f'{OUT}.png', dpi=200, bbox_inches='tight', metadata={'Software': None})
    print('wrote', OUT)


if __name__ == '__main__':
    main()
