#!/usr/bin/env python3
"""
make_power_planning_fig.py - Figure of the paper: power of the decision rule and a planning grid
==============================================================================================
Reads results/local_exp97_power_planning.json (code/local_experiments/exp97_power_planning.py; no recomputation).
(a) Share of simulated test sets in which the two-metric rule resolves a difference, against the true difference, on
    the 533-case design of the precipitation benchmark, for the four scenarios with independent years.
(b) Planning MDE of a CR2 decision against the number of clusters K, for rho = 0.01, 0.05 and 0.10 and m = 12 and 48
    rows per cluster on average (CV of cluster sizes 0.5; Sec. 7.2 of the paper).

  python scripts/make_power_planning_fig.py            # -> paper/figs/fig_power_planning.pdf and .png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'results', 'local_exp97_power_planning.json')
INK, MUTED, GRID, NEUTRAL = '#0b0b0b', '#52514e', '#e4e3df', '#8a8985'
RAMP = ['#5d9de6', '#2a78d6', '#164b8c']  # the blue ramp of the other figures, light to dark = more dependence
SCENARIOS = [('independent', 'none', NEUTRAL, 'o'),
             ('shared year effects', 'shared', RAMP[0], 's'),
             ('scorer-specific year effects', 'scorer-specific', RAMP[1], '^'),
             ('year x station effects', 'year$\\times$station', RAMP[2], 'D')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'paper', 'figs', 'fig_power_planning'))
    a = ap.parse_args()
    d = json.load(open(SRC, encoding='utf-8'))
    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'pdf.fonttype': 42})
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={'width_ratios': [1.25, 1, 1]})

    # (a) power of the two-metric rule
    for key, label, color, marker in SCENARIOS:
        pts = sorted((p['delta'], p['rule']) for p in d['power'] if p['scenario'] == key)
        ax1.plot([x for x, _ in pts], [y for _, y in pts], color=color, lw=1.6, marker=marker, ms=3.5, label=label,
                 zorder=3)
    for level, text in ((0.80, '80 %'), (0.05, '5 %')):
        ax1.axhline(level, color=MUTED, lw=0.7, ls=(0, (3, 3)), zorder=1)
        ax1.text(0.0805, level + 0.015, text, color=MUTED, fontsize=7, ha='right', va='bottom')
    ax1.set_xlim(-0.002, 0.082)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel('True difference in AUC (both metrics)', color=INK)
    ax1.set_ylabel('Share of test sets resolved', color=INK)
    ax1.set_title('a   Power of the rule, 533 cases', fontsize=8.5, loc='left', color=INK)
    ax1.legend(loc='lower right', frameon=False, fontsize=6.5, handlelength=1.8, title='year effects',
               title_fontsize=6.5, bbox_to_anchor=(1.0, 0.1))

    # (b, c) planning MDE against the number of clusters, one panel per mean cluster size m (shared vertical axis)
    top = max(g['mde'] for g in d['planning'] if g['m'] in (12, 48))
    for ax, m, tag in ((ax2, 12, 'b'), (ax3, 48, 'c')):
        # a line style per rho as well as a shade, so that the lines can be told apart in greyscale
        styles = ('-', (0, (5, 2)), (0, (1, 1.5)))
        for color, ls, rho in zip(RAMP[::-1], styles, (0.10, 0.05, 0.01), strict=True):
            pts = sorted((g['K'], g['mde']) for g in d['planning'] if g['m'] == m and g['rho'] == rho)
            ax.plot([k for k, _ in pts], [v for _, v in pts], color=color, lw=1.6, ls=ls, zorder=3,
                    label=f'$\\rho$ = {rho:.2f}')
        ax.set_xscale('log')
        ax.set_xticks([10, 20, 50, 100])
        ax.set_xticklabels(['10', '20', '50', '100'])
        ax.minorticks_off()
        ax.set_xlim(7.5, 110)
        ax.set_ylim(0, top * 1.05)
        ax.set_xlabel('Number of clusters K', color=INK)
        ax.set_title(f'{tag}   Planning, m = {m}', fontsize=8.5, loc='left', color=INK)
    ax2.set_ylabel('Planned MDE of a CR2 decision (AUC)', color=INK)
    ax2.legend(loc='upper right', frameon=False, fontsize=6.5, handlelength=2.0, title='within-cluster',
               title_fontsize=6.5)
    ax3.tick_params(labelleft=False)

    for ax in (ax1, ax2, ax3):
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out + '.pdf')
    fig.savefig(a.out + '.png', dpi=200)
    print(f'wrote {a.out}.pdf and .png')


if __name__ == '__main__':
    main()
