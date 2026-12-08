#!/usr/bin/env python3
"""
exp93_external_nu_terciles.py - external benchmark v2: CR2 coverage by tercile of the Bell-McCaffrey df
======================================================================================================
Not in the deposited record (audit/prediction_external_v2.txt); added after the analysis (review, 2026-12-09), so it
is secondary. CR2 covered the true difference at 0.90 in two declared cells. The small test sets have 19 cells of
10-60 rows, so their effective degrees of freedom nu (Bell-McCaffrey, which here depend only on the cell sizes) vary
from draw to draw. Does CR2 undercover when nu is low, as with clusters of very different sizes
(MacKinnon & Webb 2017)?

It replays the 2,000 small test sets per scenario of exp65 --step score exactly, as exp86 and exp87 do (same
predictions, hash checked; generator seed 3002; same draws in the same order) and checks that the CR2 coverage of every
contrast equals the archived score file. For every test set it records nu and, per contrast, whether the 95 % CR2
interval covers the true difference. Terciles of nu are taken within each scenario (nu does not depend on the
contrast).

Pattern, fixed before the run: over the nine declared cells (three scenarios x C1-C3), the coverage in the lowest
tercile of nu is below that in the highest tercile in at least 7 of the 9 cells, and the pooled difference (highest
minus lowest, all nine cells) is at least 0.02. Only then does the main text get one sentence (and MacKinnon & Webb
2017); otherwise the table stays in the supplement and the main text is not changed.

  python code/local_experiments/exp93_external_nu_terciles.py   (writes results/local_exp93_external_nu_terciles.json)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from exp65_external_v2 import CONTRASTS, DECLARED, NPZ, SCORE, SMALL_K, TRUTH, draw_labels  # noqa: E402
from benchres import cluster_robust_delta  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp93_external_nu_terciles.json')


def main():
    if os.path.exists(OUT):
        raise SystemExit(f'{OUT} exists (no resume by design)')
    truth = json.load(open(TRUTH, encoding='utf-8'))
    if hashlib.sha256(open(NPZ, 'rb').read()).hexdigest() != truth['predictions_npz_sha256']:
        raise SystemExit('predictions npz does not match the hash recorded in the truth file')
    archived = json.load(open(SCORE, encoding='utf-8'))
    Z = np.load(NPZ)
    block_n, f_blk = Z['block_rows'], Z['f_blocks']
    starts = np.concatenate([[0], np.cumsum(block_n)[:-1]])
    out = dict(note=__doc__.split('\n', 3)[3].strip(), draws=2000, small_k=SMALL_K, scenarios={})
    t0 = time.time()
    for name, sc in truth['scenarios'].items():
        s = sc['s_u']
        P = {k.split('__', 1)[1]: Z[k] for k in Z.files if k.startswith(name + '__')}
        rng = np.random.default_rng(3002)  # as exp65 step_score, exp86 and exp87
        nus, rows_n, max_share = [], [], []
        cover = {c: [] for c in CONTRASTS}
        for _ in range(2000):
            pick = rng.integers(0, 39, SMALL_K)
            rows = np.concatenate([np.arange(starts[b], starts[b] + block_n[b]) for b in pick])
            cid = np.repeat(np.arange(SMALL_K), block_n[pick])
            y = draw_labels(f_blk[rows], cid, s, rng)
            if y.min() == y.max():
                continue
            nu = None
            for c, (a, b) in CONTRASTS.items():
                cr = cluster_robust_delta(y, P[a][:, rows], P[b][:, rows], cid)
                nu = cr.df if nu is None else nu
                assert abs(cr.df - nu) < 1e-9  # nu depends on the cell sizes only
                h = float(student_t.ppf(0.975, cr.df)) * cr.se_cr2
                td = sc['truth'][c]['true_difference']
                cover[c].append(cr.delta - h <= td <= cr.delta + h)
            nus.append(nu)
            rows_n.append(rows.size)
            max_share.append(block_n[pick].max() / rows.size)
        nus = np.array(nus)
        cut = np.quantile(nus, [1 / 3, 2 / 3])
        terc = np.digitize(nus, cut)  # 0, 1, 2 = lowest, middle, highest
        res = {}
        for c in CONTRASTS:
            cv = np.array(cover[c], dtype=float)
            want = archived['scenarios'][name]['contrasts'][c]['cr2']['coverage']
            if abs(cv.mean() - want) > 1e-12:
                raise SystemExit(f'replay differs from the archived score file: {name} {c}')
            res[c] = dict(declared=c in DECLARED, true_difference=sc['truth'][c]['true_difference'],
                          coverage=float(cv.mean()),
                          coverage_by_tercile=[float(cv[terc == k].mean()) for k in range(3)])
        out['scenarios'][name] = dict(
            s_u=s, n=int(nus.size), nu_median=float(np.median(nus)), nu_range=[float(nus.min()), float(nus.max())],
            nu_cuts=[float(x) for x in cut], n_by_tercile=[int((terc == k).sum()) for k in range(3)],
            nu_range_by_tercile=[[float(nus[terc == k].min()), float(nus[terc == k].max())] for k in range(3)],
            rows_median=float(np.median(rows_n)), max_cell_share_median=float(np.median(max_share)), contrasts=res)
        print(f"{name}: nu {nus.min():.1f}-{nus.max():.1f} (cuts {cut[0]:.1f}, {cut[1]:.1f}) | "
              + ' | '.join(f"{c} " + '/'.join(f'{x:.3f}' for x in v['coverage_by_tercile']) for c, v in res.items()),
              flush=True)
    cells = [(k, c) for k in out['scenarios'] for c in DECLARED]
    S = out['scenarios']
    low = [S[k]['contrasts'][c]['coverage_by_tercile'][0] for k, c in cells]
    high = [S[k]['contrasts'][c]['coverage_by_tercile'][2] for k, c in cells]
    n_low_below = int(sum(lo < hi for lo, hi in zip(low, high)))
    diff = float(np.mean(high) - np.mean(low))
    out['pattern'] = dict(cells=len(cells), lowest_below_highest=n_low_below, pooled_difference=diff,
                          coverage_lowest=float(np.mean(low)), coverage_highest=float(np.mean(high)),
                          appears=bool(n_low_below >= 7 and diff >= 0.02))
    out['replay_matches_archived_cr2'] = True
    out['minutes'] = (time.time() - t0) / 60
    with open(OUT, 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(out, fh, indent=2)
        fh.write('\n')
    print(json.dumps(out['pattern'], indent=2))
    print('wrote', OUT, f"({out['minutes']:.1f} min)")


if __name__ == '__main__':
    main()
