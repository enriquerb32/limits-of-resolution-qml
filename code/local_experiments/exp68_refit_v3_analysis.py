#!/usr/bin/env python3
"""
exp68_refit_v3_analysis.py - refit v3, section 3: inference on the first panel with the two co-primary metrics
=============================================================================================================
Plan: audit/refit_plan_v3.txt (commit adfcd21, doi:10.5281/zenodo.24466944), section 3. Reads only outputs of this
run (results/refit_v3/final_*, the refit's results_rerun_train_only_canonical_probs.npz and v2_tuned_params.json; see TREES) and the
input data; run in the clean worktree with LOR_DATASET=v2 V2_CAUSAL=1 (refit_v3_run.py --phase analysis).

  * Co-primary metrics: the pooled AUC and the within-station AUC (pairs of the same station; per-station AUCs
    weighted by n_pos x n_neg). Inference for both: CR2, Bell-McCaffrey df, calendar-year clusters, 15-seed means
    (qml_resolution.cluster_robust_delta / cluster_robust_within_delta).
  * Decision (intersection-union): resolved only if BOTH CR2 intervals exclude zero with the same sign; one metric
    only: metric-dependent. Holm within each metric and family; resolved after Holm only if both metrics pass.
  * Families: classical (RF, XGBoost, LSTM), hybrid (LSTM+QNN against RF, Linear-4D, LSTM) and, for the claim of a
    quantum contribution (plan, section 4), the interface family: LSTM+QNN against Linear-4D, Fourier-1..4 and Full
    Fourier-1, -2, -4 (Holm over these 8 contrasts, both metrics).
  * TOST with CR2 and margin 0.01 on both metrics; equivalence only if both pass.
  * Sensitivity, as in v2: the CR2 standard error floored at the DeLong one when CR1/iid <= 0.71; clusters of two and
    three consecutive years. Years x seeds bootstrap (B = 2,000) for statements about the training procedure.
  * References: month x station climatology fitted on the training partition (both metrics); Brier score after the
    same validation-fitted Platt map for models and climatology (CR2 on the Brier difference). The trees did not store
    validation probabilities, so RF and XGBoost are refitted here with the tuned parameters of this run and the same
    seeds; their test probabilities must reproduce the stored ones exactly.
Output: results/refit_v3/analysis.json
"""
import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from qml_resolution import (cluster_bootstrap_aucs, cluster_bootstrap_delta, cluster_robust_brier_delta,  # noqa: E402
                            cluster_robust_delta, cluster_robust_within_delta, delong_covariance, paired_delong,
                            percentile_ci, rank_auc, within_auc)
from scipy.stats import norm  # noqa: E402

OUT = os.path.join(ROOT, 'results', 'refit_v3')
RAW_CSV = os.path.join(HERE, 'datos_limpios_multiestacion.csv')
NEURAL = ['PureLSTM', 'LSTM_QNN', 'QTL_FIXED', 'CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2', 'FOURIER3', 'FOURIER4',
          'FOURIER_FULL1', 'FOURIER_FULL2', 'FOURIER_FULL4', 'FROZEN_RANDOM', 'FROZEN_IDENTITY', 'QTL_CLASSICAL',
          'QTL_TENSOR1']
SHARED = {'PureLSTM', 'QTL_FIXED', 'QTL_CLASSICAL', 'QTL_TENSOR1'}     # heads on the frozen LSTM of the same seed
FAMILIES = {'classical': [('RF', 'XGB'), ('RF', 'PureLSTM'), ('XGB', 'PureLSTM')],
            'hybrid': [('RF', 'LSTM_QNN'), ('CTRL_LINEAR4D', 'LSTM_QNN'), ('PureLSTM', 'LSTM_QNN')],
            'interface': [(c, 'LSTM_QNN') for c in ('CTRL_LINEAR4D', 'FOURIER1', 'FOURIER2', 'FOURIER3', 'FOURIER4',
                                                    'FOURIER_FULL1', 'FOURIER_FULL2', 'FOURIER_FULL4')]}
SECONDARY = [('LSTM_QNN', 'FROZEN_RANDOM'), ('LSTM_QNN', 'FROZEN_IDENTITY'), ('QTL_CLASSICAL', 'QTL_FIXED'),
             ('QTL_TENSOR1', 'QTL_FIXED'), ('RF', 'QTL_FIXED'), ('PureLSTM', 'QTL_FIXED'), ('XGB', 'LSTM_QNN')]
ALPHA, MARGIN, FLOOR_TRIGGER, B = 0.05, 0.01, 0.71, 2000
# Tree predictions and tuned parameters of the refit. In the clean run worktree the trees phase wrote them to
# results/json; in the repository they are archived in results/refit_v3/trees (results/json holds the archived
# pipeline's trees, on 529 rows).
TREES = os.path.join(OUT, 'trees') if os.path.isdir(os.path.join(OUT, 'trees')) else os.path.join(ROOT, 'results', 'json')


def load():
    from trainonly_dataset import build_dataset
    _, ds = build_dataset(RAW_CSV, train_only=True, fix_et0_verano=True)
    y = ds.y_te.numpy().astype(int)
    P, V = {}, {}
    for m in NEURAL:
        z = np.load(os.path.join(OUT, f'final_{m}_probs.npz'))
        assert np.array_equal(z['y_te'], y), m
        P[m], V[m] = z['test'], z['val']
    t = np.load(os.path.join(TREES, 'results_rerun_train_only_canonical_probs.npz'))
    assert np.array_equal(t['y_te'].astype(int), y)
    P['RF'], P['XGB'] = t['train_only_RF_probs'], t['train_only_XGB_probs']
    V['RF'], V['XGB'] = tree_val_probs(ds, P['RF'], P['XGB'])
    from exp28_labels_recalibration import climatology
    clim_va, clim_te = climatology(ds)
    import pandas as pd
    years = pd.to_datetime(pd.Series(ds.meta_te['fecha'])).dt.year.values
    stations = np.asarray(ds.meta_te['ciudad']).astype(str)
    return ds, y, ds.y_va.numpy().astype(int), P, V, clim_va, clim_te, years, stations


def tree_val_probs(ds, rf_te, xgb_te):
    """Validation probabilities of the stored trees: refit with the same seeds; the test probabilities must match."""
    import dataset_v2
    dataset_v2.TUNED = os.path.join(TREES, 'v2_tuned_params.json')
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy='mean').fit(ds.X_sk)
    Xt, Xv, Xe = imp.transform(ds.X_sk), imp.transform(ds.X_va.numpy()), imp.transform(ds.X_te.numpy())
    yt, yv = ds.y_sk.astype(int), ds.y_va.numpy().astype(int)
    rv, xv = [], []
    for s in range(rf_te.shape[0]):
        rf = dataset_v2.rf_v2(s).fit(Xt, yt)
        xg = dataset_v2.xgb_fit_v2(s, Xt, yt, Xv, yv)
        assert np.allclose(rf.predict_proba(Xe)[:, 1], rf_te[s], atol=1e-12), f'RF seed {s} not reproduced'
        assert np.allclose(xg.predict_proba(Xe)[:, 1], xgb_te[s], atol=1e-7), f'XGB seed {s} not reproduced'
        rv.append(rf.predict_proba(Xv)[:, 1]); xv.append(xg.predict_proba(Xv)[:, 1])
    return np.array(rv), np.array(xv)


def noise_budget(y, P, years, auc):
    """SE of one pooled AUC (DeLong; calendar-year block bootstrap, B = 500) and seed share, over all 15 seeds.

    The run of 23 November 2026 computed the block SE on the first five seeds only; the stored block fields were
    replaced after the run by this all-seed computation (Supplement, deviation ix). The year resamples do not depend
    on the number of seeds, so the first five seeds give the values of the run.
    """
    out = {}
    for m in ('RF', 'XGB', 'PureLSTM', 'LSTM_QNN', 'QTL_FIXED'):
        se_iid = float(np.mean([delong_covariance(y, s)[1][0, 0] ** 0.5 for s in P[m]]))
        se_blk = float(np.mean(cluster_bootstrap_aucs(y, P[m], years, n_boot=500, random_state=1).std(0, ddof=1)))
        sd = auc[m]['pooled_sd']
        out[m] = dict(mean=auc[m]['pooled'], sd_seed=sd, se_iid=se_iid, se_block=se_blk,
                      share_iid=sd ** 2 / (sd ** 2 + se_iid ** 2), share_block=sd ** 2 / (sd ** 2 + se_blk ** 2))
    return out


def tost(r, margin=MARGIN):
    lo = student_t.sf((r.delta + margin) / r.se_cr2, r.df)        # H0: delta <= -margin
    hi = student_t.cdf((r.delta - margin) / r.se_cr2, r.df)       # H0: delta >= +margin
    lo90, hi90 = r.ci(0.90)
    return dict(p_tost=float(max(lo, hi)), smallest_margin=float(max(abs(lo90), abs(hi90))))


def mde(se, df, alpha=ALPHA):
    return float((student_t.ppf(1 - alpha / 2, df) + student_t.ppf(0.80, df)) * se)


def summarise(r, r2, r3, delong_p):
    lo, hi = r.ci()
    ratio = r.se_cr1 / r.se_iid
    se_f = max(r.se_cr2, r.se_iid) if ratio <= FLOOR_TRIGGER else r.se_cr2
    p_f = float(2 * student_t.sf(abs(r.delta) / se_f, r.df))
    return dict(delta=r.delta, se_iid=r.se_iid, p_delong=delong_p, se_cr2=r.se_cr2, df=r.df, ci_cr2=[lo, hi],
                p_cr2=r.p_value, resolved=bool(lo > 0 or hi < 0), ratio_cr1_iid=ratio, mde_cr2=mde(r.se_cr2, r.df),
                mde_cr2_holm3=mde(r.se_cr2, r.df, ALPHA / 3), mde_delong=2.8016 * r.se_iid,
                floor_triggered=bool(ratio <= FLOOR_TRIGGER), p_floored=p_f, mde_floored=mde(se_f, r.df),
                p_cr2_2yr=r2.p_value, p_cr2_3yr=r3.p_value, **tost(r))


def within_two_way(y, a, b, years, stations, shared, n_boot=B, seed=0):
    rng = np.random.default_rng(seed)
    G = np.unique(years); rows = [np.flatnonzero(years == g) for g in G]
    out = []
    while len(out) < n_boot:
        pick = np.concatenate([rows[i] for i in rng.integers(0, G.size, G.size)])
        yy, st = y[pick], stations[pick]
        if any(yy[st == s].min() == yy[st == s].max() for s in np.unique(st)):
            continue
        wa, wb = within_auc(yy, a[:, pick], st), within_auc(yy, b[:, pick], st)
        sa = rng.integers(0, a.shape[0], a.shape[0])
        sb = sa if shared else rng.integers(0, b.shape[0], b.shape[0])
        out.append(wa[sa].mean() - wb[sb].mean())
    return np.array(out)


def contrast(y, P, a, b, years, stations):
    pa, pb = P[a], P[b]
    shared = a in SHARED and b in SHARED
    blk = lambda k: (years - years.min()) // k  # noqa: E731
    pooled = summarise(cluster_robust_delta(y, pa, pb, years), cluster_robust_delta(y, pa, pb, blk(2)),
                       cluster_robust_delta(y, pa, pb, blk(3)), paired_delong(y, pa, pb).p_value)
    reps = cluster_bootstrap_delta(y, pa, pb, years, n_boot=B, random_state=0, resample_seeds=True,
                                   shared_seeds=shared)
    pooled['ci_years_seeds'] = list(percentile_ci(reps))
    rw = cluster_robust_within_delta(y, pa, pb, stations, years)
    within = summarise(rw, cluster_robust_within_delta(y, pa, pb, stations, blk(2)),
                       cluster_robust_within_delta(y, pa, pb, stations, blk(3)),
                       float(2 * norm.sf(abs(rw.delta) / rw.se_iid)))
    within['ci_years_seeds'] = list(percentile_ci(within_two_way(y, pa, pb, years, stations, shared)))
    both = pooled['resolved'] and within['resolved'] and np.sign(pooled['delta']) == np.sign(within['delta'])
    one = pooled['resolved'] != within['resolved']
    return dict(pooled=pooled, within=within, shared_seeds=shared,
                verdict='resolved' if both else ('metric-dependent' if one or pooled['resolved'] else 'not resolved'),
                equivalent=bool(pooled['p_tost'] < ALPHA and within['p_tost'] < ALPHA),
                procedure_resolved=bool(both and all(m['ci_years_seeds'][0] > 0 or m['ci_years_seeds'][1] < 0
                                                     for m in (pooled, within))))


def holm(p):
    order = np.argsort(p); m = len(p); rej = [False] * m
    for k, i in enumerate(order):
        if p[i] < ALPHA / (m - k):
            rej[i] = True
        else:
            break
    return rej


def platt(pv, yv, pt):
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    return LogisticRegression(C=1e6).fit(lg(pv)[:, None], yv).predict_proba(lg(pt)[:, None])[:, 1]


def main():
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('set LOR_DATASET=v2 and V2_CAUSAL=1')
    out_p = os.path.join(OUT, 'analysis.json')
    if os.path.exists(out_p):
        print('done already (this run):', out_p); return
    ds, y, yv, P, V, clim_va, clim_te, years, stations = load()
    P['CLIM'] = clim_te[None]
    res = dict(plan='audit/refit_plan_v3.txt (commit adfcd21; doi:10.5281/zenodo.24466944), section 3',
               n_test=int(y.size), n_pos=int(y.sum()), n_years=int(np.unique(years).size),
               stations={s: dict(n=int((stations == s).sum()), pos=int(y[stations == s].sum()))
                         for s in np.unique(stations)},
               settings={m: json.load(open(os.path.join(OUT, f'final_{m}.json'), encoding='utf-8'))['setting']
                         for m in NEURAL})
    # 1. AUCs of every model on both metrics
    res['auc'] = {}
    for m, p in P.items():
        pa, wa = rank_auc(y, p), within_auc(y, p, stations)
        res['auc'][m] = dict(pooled=float(pa.mean()), pooled_sd=float(pa.std(ddof=1)) if pa.size > 1 else 0.0,
                             within=float(wa.mean()), within_sd=float(wa.std(ddof=1)) if wa.size > 1 else 0.0)
        print(f"{m:16s} pooled {pa.mean():.4f} (sd {res['auc'][m]['pooled_sd']:.4f})  within {wa.mean():.4f}",
              flush=True)
    # 2. noise budget for one AUC
    res['noise_budget'] = noise_budget(y, P, years, res['auc'])
    # 3. families with Holm per metric, intersection-union verdicts
    res['families'] = {}
    for fam, pairs in FAMILIES.items():
        rows = {f'{a}-{b}': contrast(y, P, a, b, years, stations) for a, b in pairs}
        for metric in ('pooled', 'within'):
            for (k, v), r in zip(rows.items(), holm([v[metric]['p_cr2'] for v in rows.values()])):
                v[metric]['resolved_holm'] = bool(r)
        for v in rows.values():
            v['resolved_after_holm'] = bool(v['verdict'] == 'resolved' and v['pooled']['resolved_holm']
                                            and v['within']['resolved_holm'])
        res['families'][fam] = rows
        for k, v in rows.items():
            print(f"{fam:9s} {k:28s} pooled {v['pooled']['delta']:+.4f} p {v['pooled']['p_cr2']:.3f} | within "
                  f"{v['within']['delta']:+.4f} p {v['within']['p_cr2']:.3f} | {v['verdict']}"
                  f"{' (Holm)' if v['resolved_after_holm'] else ''}", flush=True)
    inter = res['families']['interface']
    res['quantum_contribution_claimed'] = bool(all(v['resolved_after_holm'] and v['pooled']['delta'] < 0
                                                   for v in inter.values()))
    res['secondary'] = {f'{a}-{b}': contrast(y, P, a, b, years, stations) for a, b in SECONDARY}
    res['vs_climatology'] = {f'{m}-CLIM': contrast(y, P, m, 'CLIM', years, stations)
                             for m in ('RF', 'XGB', 'PureLSTM', 'CTRL_LINEAR4D', 'LSTM_QNN', 'QTL_FIXED')}
    for k, v in {**res['secondary'], **res['vs_climatology']}.items():
        print(f"secondary {k:28s} pooled {v['pooled']['delta']:+.4f} p {v['pooled']['p_cr2']:.3f} | within "
              f"{v['within']['delta']:+.4f} p {v['within']['p_cr2']:.3f} | {v['verdict']}", flush=True)
    # 4. Brier score after the same Platt map, against the recalibrated climatology
    cr = platt(clim_va, yv, clim_te)
    b_clim_raw, b_clim = float(((clim_te - y) ** 2).mean()), float(((cr - y) ** 2).mean())
    res['brier'] = dict(clim_raw=b_clim_raw, clim_platt=b_clim, models={})
    for m in ('RF', 'XGB', 'PureLSTM', 'CTRL_LINEAR4D', 'LSTM_QNN', 'QTL_FIXED'):
        rc = np.array([platt(V[m][s], yv, P[m][s]) for s in range(P[m].shape[0])])
        b = ((rc - y) ** 2).mean(1)
        r = cluster_robust_brier_delta(y, rc, cr, years); lo, hi = r.ci()
        ratio = r.se_cr1 / r.se_iid
        se_f = max(r.se_cr2, r.se_iid) if ratio <= FLOOR_TRIGGER else r.se_cr2
        res['brier']['models'][m] = dict(brier_raw=float(((P[m] - y) ** 2).mean()), brier_platt=float(b.mean()),
                                         bss_vs_platt_clim=float((1 - b / b_clim).mean()),
                                         bss_range=[float((1 - b / b_clim).min()), float((1 - b / b_clim).max())],
                                         delta=r.delta, ci_cr2=[lo, hi], p_cr2=r.p_value, ratio_cr1_iid=ratio,
                                         p_floored=float(2 * student_t.sf(abs(r.delta) / se_f, r.df)))
        print(f"Brier {m:14s} Platt {b.mean():.4f} vs clim {b_clim:.4f}  BSS {(1 - b / b_clim).mean():+.3f}  "
              f"CR2 p {r.p_value:.3f}", flush=True)
    json.dump(res, open(out_p, 'w', encoding='utf-8'), indent=1, default=float)
    print('wrote', out_p, '| quantum contribution claimed:', res['quantum_contribution_claimed'])


if __name__ == '__main__':
    main()
