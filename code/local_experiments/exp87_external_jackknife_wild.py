#!/usr/bin/env python3
"""
exp87_external_jackknife_wild.py - external benchmark v2: jackknife and wild cluster bootstrap, same small test sets
====================================================================================================================
Not in the deposited record (audit/prediction_external_v2.txt); added after the analysis, so it is secondary. The
primary CR2 interval covered the true difference at 0.90 in the main external contrasts. This asks whether the two
other small-sample procedures of the calibration simulations (supplement, primary calibration table) do better on the
same test sets.

It replays the 2,000 small test sets per scenario of exp65 --step score exactly, as exp86 does: same deposited
predictions (hash checked against the truth file), same generator seed (3002), same draws in the same order. For every
test set it scores, for each contrast:
  * CR2 with t(nu_BM)        - the primary procedure; its coverage must equal the archived score file (checked);
  * delete-one-cell jackknife with t(K-1) (benchres.jackknife_delta);
  * studentized wild cluster bootstrap with Webb weights and CR1 studentization, null imposed, 999 draws, interval
    delta +/- q * SE_CR1 with q the 95 % quantile of |t*| (as exp48_primary_calibration.py).
The Webb weights come from a separate generator (seed 87), so the test-set draws are those of exp65 and exp86.
A jackknife that would leave a single class when one cell is deleted is counted, not scored.

  python code/local_experiments/exp87_external_jackknife_wild.py   (writes results/local_exp87_external_jackknife_wild.json)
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
from benchres import cluster_robust_delta, jackknife_delta  # noqa: E402
from benchres.auc import delong_components  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'local_exp87_external_jackknife_wild.json')
METHODS = ('cr2_t', 'jackknife_t', 'wild_webb')
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])
N_WILD = 999


def cluster_sums(y, pa, pb, cid):
    """Per-cell sums of the influence values of the difference of seed-mean AUCs (as benchres.cluster_robust_delta)."""
    lab = y.astype(bool)
    ca, cb = delong_components(lab, pa).seed_mean(), delong_components(lab, pb).seed_mean()
    d = float(ca.auc[0] - cb.auc[0])
    psi = np.empty(lab.size)
    psi[lab] = (ca.v10[0] - cb.v10[0] - d) / lab.sum()
    psi[~lab] = (ca.v01[0] - cb.v01[0] - d) / (~lab).sum()
    return np.bincount(cid, weights=psi)


def wild_q(s, rng):
    """95 % quantile of |t*| of the studentized wild cluster bootstrap (Webb weights, null imposed)."""
    k = s.size
    ws = WEBB[rng.integers(0, 6, size=(N_WILD, k))] * s
    t_star = ws.sum(1) / np.sqrt(k / (k - 1) * ((ws - ws.mean(1, keepdims=True)) ** 2).sum(1))
    return float(np.quantile(np.abs(t_star), 0.95))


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
    out = dict(note=__doc__.split('\n', 3)[3].strip(), draws=2000, small_k=SMALL_K, n_wild=N_WILD, scenarios={})
    t0 = time.time()
    wild_rng = np.random.default_rng(87)
    for name, sc in truth['scenarios'].items():
        s = sc['s_u']
        P = {k.split('__', 1)[1]: Z[k] for k in Z.files if k.startswith(name + '__')}
        rng = np.random.default_rng(3002)  # as exp65 step_score and exp86
        rec = {c: {m: ([], []) for m in METHODS} for c in CONTRASTS}
        jk_single_class = {c: 0 for c in CONTRASTS}
        for _ in range(2000):
            pick = rng.integers(0, 39, SMALL_K)
            rows = np.concatenate([np.arange(starts[b], starts[b] + block_n[b]) for b in pick])
            cid = np.repeat(np.arange(SMALL_K), block_n[pick])
            y = draw_labels(f_blk[rows], cid, s, rng)
            if y.min() == y.max():
                continue
            for c, (a, b) in CONTRASTS.items():
                pa, pb = P[a][:, rows], P[b][:, rows]
                cr = cluster_robust_delta(y, pa, pb, cid)
                h = float(student_t.ppf(0.975, cr.df)) * cr.se_cr2
                rec[c]['cr2_t'][0].append(cr.delta - h)
                rec[c]['cr2_t'][1].append(cr.delta + h)
                try:
                    jk = jackknife_delta(y, pa, pb, cid)
                    rec[c]['jackknife_t'][0].append(jk.delta - t_k1 * jk.se)
                    rec[c]['jackknife_t'][1].append(jk.delta + t_k1 * jk.se)
                except ValueError:
                    jk_single_class[c] += 1
                q = wild_q(cluster_sums(y, pa, pb, cid), wild_rng)
                rec[c]['wild_webb'][0].append(cr.delta - q * cr.se_cr1)
                rec[c]['wild_webb'][1].append(cr.delta + q * cr.se_cr1)
        res = {}
        for c in CONTRASTS:
            td = sc['truth'][c]['true_difference']
            sign = np.sign(td)
            row = dict(true_difference=td, declared=c in DECLARED, jackknife_single_class=jk_single_class[c])
            for m in METHODS:
                lo, hi = (np.array(v) for v in rec[c][m])
                resolved = (lo > 0) | (hi < 0)
                wrong = ((sign > 0) & (hi < 0)) | ((sign < 0) & (lo > 0))
                row[m] = dict(
                    n=int(lo.size),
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
                f"{c} CR2 {v['cr2_t']['coverage']:.3f} JK {v['jackknife_t']['coverage']:.3f} "
                f"wild {v['wild_webb']['coverage']:.3f}"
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
