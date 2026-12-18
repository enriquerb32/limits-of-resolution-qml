#!/usr/bin/env python3
"""
exp101_external_block_bootstrap.py - external benchmark v2: percentile cluster (cell) bootstrap, same small test sets
=====================================================================================================================
Not in the deposited record (audit/prediction_external_v2.txt); added after the results (2026-12-18), so it is
secondary. The calibration simulations on the precipitation design (exp48) found that the percentile year-block
bootstrap undercovers; this asks whether resampling whole cells does the same on the semi-synthetic benchmark, which
has real covariates and unequal cells.

It replays the 2,000 small test sets per scenario of exp65 --step score exactly, as exp86 and exp87 do: same deposited
predictions (hash checked against the truth file), same generator seed (3002), same draws in the same order. For every
test set and contrast it scores
  * CR2 with t(nu_BM) - the primary procedure; its coverage must equal the archived score file (checked);
  * the percentile cluster bootstrap: the K = 19 cells are resampled with replacement (B = 2,000), and the interval is
    the 2.5 and 97.5 percentiles of the resampled differences of seed-mean AUCs (as block_pct in exp48).
The resampled AUC is computed exactly from the matrix C[u, v] of seed-averaged concordant positive-negative pairs
(ties 1/2) with the positive in cell u and the negative in cell v: with w the multiplicities of the cells in a
resample, AUC* = w'Cw / ((w'n1)(w'n0)), which counts every pair of the resampled data, including pairs between copies
of a cell (checked against a direct computation on the first test set). Resamples with a single class are dropped.
The bootstrap weights come from a separate generator (seed 101), so the test-set draws are those of exp65.

  python code/local_experiments/exp101_external_block_bootstrap.py   (writes results/local_exp101_external_block_bootstrap.json)
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import rankdata
from scipy.stats import t as student_t

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from exp65_external_v2 import CONTRASTS, DECLARED, NPZ, SCORE, SMALL_K, TRUTH, draw_labels  # noqa: E402
from benchres import cluster_robust_delta  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp101_external_block_bootstrap.json')
METHODS = ('cr2_t', 'cluster_boot_pct')
B = 2000


def concordance(y, p, cid, k):
    """Seed-averaged K x K matrix of concordant (positive in u, negative in v) pairs, ties counted 1/2."""
    pos = y == 1
    cp, cn = cid[pos], cid[~pos]
    C = np.zeros((k, k))
    for s in range(p.shape[0]):
        a, b = p[s, pos][:, None], p[s, ~pos][None, :]
        m = (a > b) + 0.5 * (a == b)
        C += np.bincount((cp[:, None] * k + cn[None, :]).ravel(), weights=m.ravel(), minlength=k * k).reshape(k, k)
    return C / p.shape[0]


def seed_mean_auc(y, p):
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float(np.mean([(rankdata(p[s])[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) for s in range(p.shape[0])]))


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
    out = dict(note=__doc__.split('\n', 3)[3].strip(), draws=2000, small_k=SMALL_K, B=B, scenarios={})
    t0 = time.time()
    boot_rng = np.random.default_rng(101)
    checked = False
    for name, sc in truth['scenarios'].items():
        s = sc['s_u']
        P = {k.split('__', 1)[1]: Z[k] for k in Z.files if k.startswith(name + '__')}
        rng = np.random.default_rng(3002)  # as exp65 step_score, exp86 and exp87
        rec = {c: {m: ([], []) for m in METHODS} for c in CONTRASTS}
        for _ in range(2000):
            pick = rng.integers(0, 39, SMALL_K)
            rows = np.concatenate([np.arange(starts[b], starts[b] + block_n[b]) for b in pick])
            cid = np.repeat(np.arange(SMALL_K), block_n[pick])
            y = draw_labels(f_blk[rows], cid, s, rng)
            if y.min() == y.max():
                continue
            n1 = np.bincount(cid, weights=(y == 1), minlength=SMALL_K)
            n0 = np.bincount(cid, weights=(y == 0), minlength=SMALL_K)
            W = np.stack([np.bincount(boot_rng.integers(0, SMALL_K, SMALL_K), minlength=SMALL_K) for _ in range(B)])
            W = W.astype(float)
            den = (W @ n1) * (W @ n0)
            ok = den > 0
            for c, (a, b) in CONTRASTS.items():
                pa, pb = P[a][:, rows], P[b][:, rows]
                cr = cluster_robust_delta(y, pa, pb, cid)
                h = float(student_t.ppf(0.975, cr.df)) * cr.se_cr2
                rec[c]['cr2_t'][0].append(cr.delta - h)
                rec[c]['cr2_t'][1].append(cr.delta + h)
                D = concordance(y, pa, cid, SMALL_K) - concordance(y, pb, cid, SMALL_K)
                if not checked:  # the matrix form reproduces the AUC difference and a resampled one
                    full = np.ones(SMALL_K) @ D @ np.ones(SMALL_K) / (n1.sum() * n0.sum())
                    assert abs(full - cr.delta) < 1e-10, (full, cr.delta)
                    w = W[np.flatnonzero(ok)[0]]
                    idx = np.concatenate([np.flatnonzero(cid == u) for u in range(SMALL_K) for _ in range(int(w[u]))])
                    direct = seed_mean_auc(y[idx], pa[:, idx]) - seed_mean_auc(y[idx], pb[:, idx])
                    assert abs(direct - (w @ D @ w) / ((w @ n1) * (w @ n0))) < 1e-10
                    checked = True
                d_star = np.einsum('bu,uv,bv->b', W[ok], D, W[ok]) / den[ok]
                lo, hi = np.percentile(d_star, [2.5, 97.5])
                rec[c]['cluster_boot_pct'][0].append(lo)
                rec[c]['cluster_boot_pct'][1].append(hi)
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
                    n=int(lo.size),
                    coverage=float(((lo <= td) & (td <= hi)).mean()),
                    resolved=float(resolved.mean()),
                    wrong_sign=float(wrong.mean()),
                    median_width=float(np.median(hi - lo)),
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
                f"{c} CR2 {v['cr2_t']['coverage']:.3f} boot {v['cluster_boot_pct']['coverage']:.3f}"
                for c, v in res.items()
            ),
            flush=True,
        )
    S = out['scenarios']
    for label, keys in (('summary_declared', DECLARED), ('summary_all', tuple(CONTRASTS))):
        cells = [(k, c) for k in S for c in keys]
        out[label] = {
            m: dict(
                coverage_min=min(S[k]['contrasts'][c][m]['coverage'] for k, c in cells),
                coverage_max=max(S[k]['contrasts'][c][m]['coverage'] for k, c in cells),
                wrong_sign_max=max(S[k]['contrasts'][c][m]['wrong_sign'] for k, c in cells),
            )
            for m in METHODS
        }
    out['replay_matches_archived_cr2'] = True
    out['minutes'] = (time.time() - t0) / 60
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
        fh.write('\n')
    print(json.dumps(out['summary_all'], indent=2))
    print('wrote', OUT, f"({out['minutes']:.1f} min)")


if __name__ == '__main__':
    main()
