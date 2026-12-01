#!/usr/bin/env python3
"""
exp80_eupp_analysis.py - step C of audit/plan_eupp.txt: the EUPPBench frost case study
=====================================================================================================================
Two modes. --synthetic SEED draws labels from a random mixture of the forecasts (test observations are not read) and
writes to a scratch file: used to test the script. --real reads the observed labels and runs ONCE: it refuses to run if
its output exists, if results/local_exp79_eupp_calibration.json (step B) is not committed, or if this script or
eupp_common.py differ from the committed versions.

Clarifications, fixed here before the run: when the floor applies, the DeLong standard error is used with the
Bell-McCaffrey degrees of freedom; the floor is applied in the primary analysis and in S1, S2 and the secondary
contrasts (week clusters, cold season), not with other clusters or the full year, for which no threshold was simulated;
the within-station AUC leaves out stations with a single class.

  python code/local_experiments/exp80_eupp_analysis.py --synthetic 1 --out <scratch>.json
  python code/local_experiments/exp80_eupp_analysis.py --real
Output of --real: results/local_exp80_eupp_analysis.json, results/eupp/cases.csv.gz (station, valid date, label and
scores; no temperature).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import eupp_common as ec  # noqa: E402
from qml_resolution import (  # noqa: E402
    __version__,
    cluster_robust_brier_delta,
    cluster_robust_delta,
    cluster_robust_within_delta,
    rank_auc,
    within_auc,
)
from qml_resolution.report import holm, mde_t  # noqa: E402

OUT = ec.ROOT / 'results' / 'local_exp80_eupp_analysis.json'
CAL = ec.ROOT / 'results' / 'local_exp79_eupp_calibration.json'
FAMILY = {'F1': ('EMOS', 'RAW-LR'), 'F2': ('MBM', 'EMOS'), 'F3': ('DRN', 'EMOS'), 'F4': ('ANET', 'EMOS'), 'F5': ('ANET', 'DRN')}
SECONDARY = [('EMOS', 'RAW'), ('ASRE', 'EMOS'), ('DVQR', 'EMOS'), ('RC', 'EMOS')]
MARGIN, Z = 0.01, float(norm.ppf(0.975))


def one_metric(r, threshold=None):
    """CR2 result of one metric as a dict; with a threshold, the floor of protocol item 1."""
    ratio = r.se_cr1 / r.se_iid
    floored = threshold is not None and ratio <= threshold and r.se_iid > r.se_cr2
    se = r.se_iid if floored else r.se_cr2
    q, q90 = student_t.ppf(0.975, r.df), student_t.ppf(0.95, r.df)
    m = mde_t(se, r.df)
    return dict(delta=r.delta, se_iid=r.se_iid, se_cr1=r.se_cr1, se_cr2=r.se_cr2, df=r.df, ratio_cr1_iid=ratio,
                ratio_cr2_iid=r.se_cr2 / r.se_iid, floored=floored, se_used=se, ci=[r.delta - q * se, r.delta + q * se],
                p=float(2 * student_t.sf(abs(r.delta) / se, r.df)), p_cr2_unfloored=r.p_value,
                ci_delong=[r.delta - Z * r.se_iid, r.delta + Z * r.se_iid], p_delong=float(2 * norm.sf(abs(r.delta) / r.se_iid)),
                mde=m, mde_ci=[m * float(np.sqrt(r.df / chi2.ppf(0.975, r.df))), m * float(np.sqrt(r.df / chi2.ppf(0.025, r.df)))],
                ci90=[r.delta - q90 * se, r.delta + q90 * se],
                p_tost=float(max(student_t.sf((r.delta + MARGIN) / se, r.df), student_t.sf((MARGIN - r.delta) / se, r.df))),
                smallest_margin=float(abs(r.delta) + q90 * se))


def excl(ci):
    return int(ci[0] > 0) - int(ci[1] < 0)


def contrast(y, a, b, clusters, stations, use, thr=None):
    """Both co-primary metrics of A - B; ``use`` marks the cases of stations with both classes."""
    p = one_metric(cluster_robust_delta(y, a, b, clusters), thr and thr['pooled'])
    w = one_metric(cluster_robust_within_delta(y[use], a[use], b[use], stations[use], clusters[use]), thr and thr['within'])
    sp, sw = excl(p['ci']), excl(w['ci'])
    verdict = 'resolved' if sp * sw > 0 else 'metric-dependent' if sp or sw else 'not resolved'
    same = p['delta'] * w['delta'] > 0
    return dict(pooled=p, within=w, verdict=verdict, sign=sp if verdict == 'resolved' else 0,
                p_joint=max(p['p'], w['p']) if same else 1.0,
                delong_both=excl(p['ci_delong']) * excl(w['ci_delong']) > 0,
                equivalent=max(p['p_tost'], w['p_tost']) < 0.05)


def two_class(y, stations):
    st, inv = np.unique(stations, return_inverse=True)
    n1, n = np.bincount(inv, weights=y), np.bincount(inv)
    ok = (n1 > 0) & (n1 < n)
    return ok[inv], [int(s) for s in st[~ok]]


def family(y, S, clusters, stations, use, thr=None):
    out = {f: contrast(y, S[a], S[b], clusters, stations, use, thr) for f, (a, b) in FAMILY.items()}
    adj = holm([out[f]['p_joint'] for f in FAMILY])
    for f, p in zip(FAMILY, adj):
        out[f]['p_holm_joint'] = p
        out[f]['resolved_after_holm'] = bool(p < 0.05)
    return out


def analyse(df, y, x, cal):
    """The whole plan for one label vector on the rows of df (full year; the cold season is selected inside)."""
    sc = {k: ec.scores(v) for k, v in x.items()}
    cold = df.cold.to_numpy()
    d = df[cold]
    yc, st, wk = y[cold], d.station.to_numpy(), d.week.to_numpy()
    use, dropped = two_class(yc, st)
    thr = cal['floor_threshold']
    P = {q: {k: v[q][cold] for k, v in sc.items()} for q in ('phi', 'mean', 'share')}
    S = P['phi']
    res = dict(n=int(yc.size), positives=int(yc.sum()), weeks=int(np.unique(wk).size), stations=int(np.unique(st).size),
               stations_without_both_classes=dropped, calibrated=cal['calibrated'], floor_threshold=thr)
    methods = [k for k in x if k != 'AR-EMOS']
    res['auc'] = {k: dict(pooled=float(rank_auc(yc, S[k])[0]), within=float(within_auc(yc[use], S[k][use], st[use])[0]),
                          brier_share=float(np.mean((P['share'][k] - yc) ** 2))) for k in methods}
    res['family'] = family(yc, S, wk, st, use, thr)
    res['secondary'] = {f'{a}-{b}': contrast(yc, S[a], S[b], wk, st, use, thr) for a, b in SECONDARY}
    res['score_sensitivity'] = {q: family(yc, P[q], wk, st, use, thr) for q in ('mean', 'share')}
    day = d.day.to_numpy()
    res['cluster_sensitivity'] = {nm: family(yc, S, c, st, use) for nm, c in
                                  (('2 weeks', ec.blocks(d, 2)), ('4 weeks', ec.blocks(d, 4)), ('days', day))}
    res['n_clusters'] = {'2 weeks': int(np.unique(ec.blocks(d, 2)).size), '4 weeks': int(np.unique(ec.blocks(d, 4)).size), 'days': int(np.unique(day).size)}
    sta, wka = df.station.to_numpy(), df.week.to_numpy()
    use_all, _ = two_class(y, sta)
    res['full_year'] = family(y, {k: v['phi'] for k, v in sc.items()}, wka, sta, use_all)
    res['brier'] = {}
    for f, (a, b) in FAMILY.items():
        r = cluster_robust_brier_delta(yc, P['share'][a], P['share'][b], wk)
        q = student_t.ppf(0.975, r.df)
        res['brier'][f] = dict(delta=r.delta, se_cr2=r.se_cr2, ci=[r.delta - q * r.se_cr2, r.delta + q * r.se_cr2], p=r.p_value)
    # AR-EMOS: on its own cases, and with its gaps filled with RAW-LR
    ar = x['AR-EMOS'][cold]
    has = ~np.isnan(ar).any(1)
    fill = np.where(has[:, None], ar, x['RAW-LR'][cold])
    sub, _ = two_class(yc[has], st[has])
    res['ar_emos'] = {'own cases': dict(n=int(has.sum()), **contrast(yc[has], S['AR-EMOS'][has], S['EMOS'][has], wk[has], st[has], sub)),
                      'filled with RAW-LR': contrast(yc, ec.scores(fill)['phi'], S['EMOS'], wk, st, use)}
    # labels of the plan for each family contrast
    for f, c in res['family'].items():
        alt = [res['score_sensitivity'][q][f] for q in ('mean', 'share')]
        blk = [res['cluster_sensitivity'][k][f] for k in ('2 weeks', '4 weeks')]
        c['score_dependent'] = any((a['verdict'], a['sign']) != (c['verdict'], c['sign']) for a in alt)
        c['exploratory'] = (not cal['calibrated']) or (c['verdict'] == 'resolved' and any(b['verdict'] != 'resolved' for b in blk))
    F = res['family']
    med = lambda q: float(np.median([F[f]['pooled'][q] for f in F]))  # noqa: E731
    res['predictions'] = {
        'P1': dict(value=med('ratio_cr2_iid'), held=med('ratio_cr2_iid') > 1.5),
        'P2': dict(value=med('mde'), held=0.001 <= med('mde') <= 0.01),
        'P3': dict(value=sum(F[f]['verdict'] == 'metric-dependent' for f in F), held=any(F[f]['verdict'] == 'metric-dependent' for f in F)),
        'P4': dict(value=[f for f in F if F[f]['delong_both'] and F[f]['verdict'] != 'resolved'],
                   held=any(F[f]['delong_both'] and F[f]['verdict'] != 'resolved' for f in F)),
        'P5': dict(value=cal['calibrated'], held=cal['calibrated']),
        'E1 (not counted)': dict(held=F['F1']['resolved_after_holm'] and F['F1']['pooled']['delta'] > 0),
        'E2 (not counted)': dict(held=not F['F5']['resolved_after_holm'])}
    res['emos_auc_outside_0.90_0.99'] = not 0.90 <= res['auc']['EMOS']['pooled'] <= 0.99
    return res


def synthetic_labels(df, x, seed):
    """Labels from a smoothed random mixture of methods plus week and station effects; no observation is read."""
    rng = np.random.default_rng(seed)
    m = np.mean([x[k].mean(1) for k in rng.choice(['EMOS', 'MBM', 'DRN', 'DVQR', 'ASRE'], 2, replace=False)], axis=0)
    wk = np.unique(df.week, return_inverse=True)[1]
    st = np.unique(df.station, return_inverse=True)[1]
    t = m + 0.7 * rng.standard_normal(wk.max() + 1)[wk] + 0.5 * rng.standard_normal(st.max() + 1)[st] + 1.8 * rng.standard_normal(len(df))
    return (t < ec.ZERO).astype(int)


def committed(*paths):
    for p in paths:
        rel = Path(p).resolve().relative_to(ec.ROOT).as_posix()
        if subprocess.run(['git', 'cat-file', '-e', f'HEAD:{rel}'], cwd=ec.ROOT, capture_output=True).returncode:
            raise SystemExit(f'{rel} is not committed')
        if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', rel], cwd=ec.ROOT).returncode:
            raise SystemExit(f'{rel} differs from the committed version')


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--real', action='store_true')
    g.add_argument('--synthetic', type=int)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = OUT if a.real else Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists')
    if a.real:
        committed(__file__, ec.__file__, CAL, ec.ROOT / 'audit' / 'plan_eupp.txt')
    if CAL.exists():
        cal = json.loads(CAL.read_text(encoding='utf-8'))
    else:
        assert not a.real
        cal = dict(calibrated=True, floor_threshold=dict(pooled=0.8, within=0.8))
    df = ec.design()
    x = ec.forecasts(df)
    y = ec.labels(df) if a.real else synthetic_labels(df, x, a.synthetic)
    res = analyse(df, y, x, cal)
    res['version'] = __version__
    res['mode'] = 'real' if a.real else f'synthetic {a.synthetic}'
    if a.real:
        res['commit'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ec.ROOT, capture_output=True, text=True).stdout.strip()
    out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    if a.real:
        c = df[df.cold][['station', 'valid', 'week']].copy()
        c['frost'] = y[df.cold.to_numpy()]
        for k, v in x.items():
            s = ec.scores(v[df.cold.to_numpy()])
            c[f'{k}_phi'], c[f'{k}_share'] = np.round(s['phi'], 8), np.round(s['share'], 6)
        dest = ec.ROOT / 'results' / 'eupp'
        dest.mkdir(exist_ok=True)
        c.to_csv(dest / 'cases.csv.gz', index=False)
    print({k: res[k] for k in ('n', 'positives', 'weeks', 'stations', 'stations_without_both_classes')})
    print({k: {m: round(v, 4) for m, v in r.items()} for k, r in res['auc'].items()})
    for f, c in res['family'].items():
        for m in ('pooled', 'within'):
            r = c[m]
            print(f, '-'.join(FAMILY[f]), m, f"d={r['delta']:+.4f} CI [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}] p={r['p']:.4f} DeLong p={r['p_delong']:.4f}"
                  f" CR2/iid {r['ratio_cr2_iid']:.2f} MDE {r['mde']:.4f} floored {r['floored']}")
        print('   ', c['verdict'], 'Holm joint', round(c['p_holm_joint'], 4), 'score-dependent', c['score_dependent'], 'exploratory', c['exploratory'], 'equivalent', c['equivalent'])
    print(json.dumps(res['predictions']))


if __name__ == '__main__':
    main()
