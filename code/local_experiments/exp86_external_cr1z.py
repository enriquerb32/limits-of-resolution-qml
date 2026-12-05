#!/usr/bin/env python3
"""
exp86_external_cr1z.py - external benchmark v2: CR1 with a normal reference, on the same small test sets
========================================================================================================
Not in the deposited record (audit/prediction_external_v2.txt); added after the results, at review, so it is
secondary. It answers whether the cluster-robust practice of earlier clustered-AUC work (CR1, the G/(G-1)
sandwich of Obuchowski 1997, with a normal reference, as in Obuchowski 1997 and Hong et al.) already suffices with
19 cells, or whether the small-sample correction of CR2 with Bell-McCaffrey degrees of freedom matters.

It replays the 2,000 small test sets per scenario of exp65 --step score exactly: same deposited predictions (hash
checked against the truth file), same generator seed (3002), same draws in the same order. For every test set it
scores, for each contrast:
  * CR2 with t(nu_BM)       - the primary procedure; its coverage must equal the archived score file (checked);
  * CR1 with z (1.96)       - the comparator asked for at review;
  * CR1 with t(K-1)         - the CR1 of the calibration simulations (supplement, fewclusters table), for context.

  python code/local_experiments/exp86_external_cr1z.py      (writes results/local_exp86_external_cr1z.json)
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

OUT = os.path.join(ROOT, 'results', 'local_exp86_external_cr1z.json')
Z95 = 1.959963984540054
METHODS = ('cr2_t', 'cr1_z', 'cr1_t')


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
    t_k1 = float(student_t.ppf(0.975, SMALL_K - 1))
    out = dict(note=__doc__.split('\n', 3)[3].strip(), draws=2000, small_k=SMALL_K, scenarios={})
    t0 = time.time()
    for name, sc in truth['scenarios'].items():
        s = sc['s_u']
        P = {k.split('__', 1)[1]: Z[k] for k in Z.files if k.startswith(name + '__')}
        rng = np.random.default_rng(3002)  # as exp65 step_score
        rec = {c: {m: ([], []) for m in METHODS} for c in CONTRASTS}
        for _ in range(2000):
            pick = rng.integers(0, 39, SMALL_K)
            rows = np.concatenate([np.arange(starts[b], starts[b] + block_n[b]) for b in pick])
            cid = np.repeat(np.arange(SMALL_K), block_n[pick])
            y = draw_labels(f_blk[rows], cid, s, rng)
            if y.min() == y.max():
                continue
            for c, (a, b) in CONTRASTS.items():
                cr = cluster_robust_delta(y, P[a][:, rows], P[b][:, rows], cid)
                half = {
                    'cr2_t': float(student_t.ppf(0.975, cr.df)) * cr.se_cr2,
                    'cr1_z': Z95 * cr.se_cr1,
                    'cr1_t': t_k1 * cr.se_cr1,
                }
                for m, h in half.items():
                    rec[c][m][0].append(cr.delta - h)
                    rec[c][m][1].append(cr.delta + h)
        res = {}
        for c in CONTRASTS:
            td = sc['truth'][c]['true_difference']
            sign = np.sign(td)
            row = dict(true_difference=td, declared=c in DECLARED)
            for m in METHODS:
                lo, hi = (np.array(v) for v in rec[c][m])
                resolved = (lo > 0) | (hi < 0)
                wrong = ((sign > 0) & (hi < 0)) | ((sign < 0) & (lo > 0))
                row[m] = dict(
                    coverage=float(((lo <= td) & (td <= hi)).mean()),
                    resolved=float(resolved.mean()),
                    wrong_sign=float(wrong.mean()),
                )
            want = archived['scenarios'][name]['contrasts'][c]['cr2']
            for k in ('coverage', 'resolved', 'wrong_sign'):
                if abs(row['cr2_t'][k] - want[k]) > 1e-12:
                    raise SystemExit(f'replay differs from the archived score file: {name} {c} {k}')
            res[c] = row
        out['scenarios'][name] = dict(s_u=s, contrasts=res)
        print(
            f'{name}: '
            + ' | '.join(
                f"{c} CR2 {v['cr2_t']['coverage']:.3f} CR1-z {v['cr1_z']['coverage']:.3f} "
                f"CR1-t {v['cr1_t']['coverage']:.3f}"
                for c, v in res.items()
            ),
            flush=True,
        )
    decl = [(k, c) for k in out['scenarios'] for c in DECLARED]
    S = out['scenarios']
    out['summary_declared'] = {
        m: dict(
            coverage_min=min(S[k]['contrasts'][c][m]['coverage'] for k, c in decl),
            coverage_max=max(S[k]['contrasts'][c][m]['coverage'] for k, c in decl),
            wrong_sign_max=max(S[k]['contrasts'][c][m]['wrong_sign'] for k, c in decl),
        )
        for m in METHODS
    }
    out['replay_matches_archived_cr2'] = True
    out['minutes'] = (time.time() - t0) / 60
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
        fh.write('\n')
    print(json.dumps(out['summary_declared'], indent=2))
    print('wrote', OUT, f"({out['minutes']:.1f} min)")


if __name__ == '__main__':
    main()
