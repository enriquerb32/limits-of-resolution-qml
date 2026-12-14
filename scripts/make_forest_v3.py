#!/usr/bin/env python3
"""
make_forest_v3.py - forest plot of the paired comparisons of refit v3, both co-primary metrics side by side
=========================================================================================================
Reads results/refit_v3/analysis.json (exp68_refit_v3_analysis.py; no recomputation, so the figure matches the tables).
For each pair: the primary 95 % interval (CR2, Bell-McCaffrey df, calendar-year clusters) and the DeLong interval
(delta +/- 1.96 SE_iid), for the pooled AUC (left) and the within-station AUC (right). The years x seeds bootstrap
interval of the plan, which the simulations found somewhat too narrow, is no longer drawn (2026-12-14 review); it is in
the supplement (tab:paired_delong, tab:refit_interface). A pair is marked as resolved only when both CR2 intervals exclude zero with the same sign (plan v3, section 3).
Shaded: the equivalence margin of the plan, +/-0.01 AUC. The MDE is not drawn: it is not a threshold for a difference.

  python scripts/make_forest_v3.py          # -> paper/figs/fig_forest.pdf and .png
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'results', 'refit_v3', 'analysis.json')
MINUS = '−'
ROWS = [  # (group, label A - B, section of analysis.json, key)
    ('Classical models', 'RF - XGBoost', 'classical', 'RF-XGB'),
    ('Classical models', 'RF - LSTM', 'classical', 'RF-PureLSTM'),
    ('Classical models', 'XGBoost - LSTM', 'classical', 'XGB-PureLSTM'),
    ('Hybrid against classical pipelines', 'RF - LSTM+QNN', 'hybrid', 'RF-LSTM_QNN'),
    ('Hybrid against classical pipelines', 'LSTM - LSTM+QNN', 'hybrid', 'PureLSTM-LSTM_QNN'),
    ('Interface controls against the circuit', 'Linear-4D - LSTM+QNN', 'interface', 'CTRL_LINEAR4D-LSTM_QNN'),
    ('Interface controls against the circuit', 'Fourier-1 - LSTM+QNN', 'interface', 'FOURIER1-LSTM_QNN'),
    ('Interface controls against the circuit', 'Fourier-2 - LSTM+QNN', 'interface', 'FOURIER2-LSTM_QNN'),
    ('Interface controls against the circuit', 'Fourier-3 - LSTM+QNN', 'interface', 'FOURIER3-LSTM_QNN'),
    ('Interface controls against the circuit', 'Fourier-4 - LSTM+QNN', 'interface', 'FOURIER4-LSTM_QNN'),
    ('Interface controls against the circuit', 'Full Fourier-1 - LSTM+QNN', 'interface', 'FOURIER_FULL1-LSTM_QNN'),
    ('Interface controls against the circuit', 'Full Fourier-2 - LSTM+QNN', 'interface', 'FOURIER_FULL2-LSTM_QNN'),
    ('Interface controls against the circuit', 'Full Fourier-4 - LSTM+QNN', 'interface', 'FOURIER_FULL4-LSTM_QNN'),
    ('Trained against frozen circuit', 'LSTM+QNN - frozen random', 'secondary', 'LSTM_QNN-FROZEN_RANDOM'),
    ('Trained against frozen circuit', 'LSTM+QNN - frozen zero', 'secondary', 'LSTM_QNN-FROZEN_IDENTITY'),
]
PROC = [('CR2, Bell–McCaffrey df (primary)', '#2a78d6', 's'), ('DeLong (independence)', '#8a8985', 'o')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
MARGIN, BAND = 0.01, '#f6ead2'


def intervals(m):
    d, se = m['delta'], m['se_iid']
    return d, [m['ci_cr2'], [d - 1.959964 * se, d + 1.959964 * se]]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(ROOT, 'paper', 'figs', 'fig_forest'))
    a = ap.parse_args()
    res = json.load(open(SRC, encoding='utf-8'))
    table = {**{k: v for fam in res['families'].values() for k, v in fam.items()}, **res['secondary']}
    groups = list(dict.fromkeys(g for g, *_ in ROWS))
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED,
                         'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': INK, 'pdf.fonttype': 42})
    y, ticks, labels, heads, pos = 0.0, [], [], [], []
    for g in groups:
        heads.append((y, g)); y -= 0.9
        for gg, lab, _, key in ROWS:
            if gg == g:
                v = table[key]
                # verdict before Holm, in the notation of the tables (none is resolved after Holm)
                mark = '  [R]' if v['verdict'] == 'resolved' else ('  [MD]' if v['verdict'] == 'metric-dependent' else '')
                pos.append((y, v)); ticks.append(y); labels.append(lab.replace(' - ', f' {MINUS} ') + mark); y -= 1.0
        y -= 0.4
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.25 * (len(ROWS) + 2 * len(groups)) + 1.2), sharey=True,
                             sharex=True)
    for ax, metric, title in zip(axes, ('pooled', 'within'), ('Pooled AUC', 'Within-station AUC')):
        ax.axvspan(-MARGIN, MARGIN, color=BAND, lw=0, zorder=0)
        for edge in (-MARGIN, MARGIN):  # thin dashed edges, so the side of the margin is visible without zooming
            ax.axvline(edge, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axvline(0, color=INK, lw=1.2, zorder=1)
        for yy, v in pos:
            d, cis = intervals(v[metric])
            for j, ((_, col, mk), ci) in enumerate(zip(PROC, cis)):
                off, prim = (0.5 - j) * 0.3, j == 0
                ax.plot(ci, [yy + off] * 2, color=col, lw=2.8 if prim else 1.4, solid_capstyle='round', zorder=5 - j)
                ax.plot(d, yy + off, marker=mk, ms=5.2 if prim else 4.6, color=col, mec='#fcfcfb', mew=0.7, zorder=6 - j)
        ax.set_title(title, fontsize=10.5, color=INK)
        ax.grid(axis='x', color=GRID, lw=0.6, zorder=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis='y', length=0)
    fig.supxlabel(f'Difference of 15-seed means (A {MINUS} B)', x=0.69, fontsize=10, color=INK)
    axes[0].set_yticks(ticks + [yy for yy, _ in heads])
    axes[0].set_yticklabels(labels + [g for _, g in heads])
    for t in axes[0].get_yticklabels()[len(ticks):]:
        t.set_fontweight('bold')
    for t in axes[0].get_yticklabels()[:len(ticks)]:
        if t.get_text().endswith(('[R]', '[MD]')):
            t.set_fontweight('bold')
    axes[0].set_ylim(y + 0.4, 0.6)
    handles = [plt.Line2D([], [], color=c, lw=2, marker=m, ms=4.5, mec='#fcfcfb') for _, c, m in PROC]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc=BAND, ec=MUTED, lw=0.6, ls=(0, (3, 2))))
    fig.legend(handles, [p[0] for p in PROC] + ['Margin ±0.01'], loc='lower center', bbox_to_anchor=(0.52, 1.0), ncol=3, frameon=False,
               fontsize=9.5, handlelength=2.2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(f'{a.out}.pdf', bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(f'{a.out}.png', dpi=200, bbox_inches='tight', metadata={'Software': None})
    print(f'wrote {a.out}.pdf/.png with {len(ROWS)} pairs')


if __name__ == '__main__':
    main()
