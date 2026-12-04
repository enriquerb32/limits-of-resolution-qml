#!/usr/bin/env python3
"""
exp85_trees_30_trials.py - sensitivity of protocol item 6: the trees re-tuned with the neural models' budget
===========================================================================================================
Not in the deposited plan (audit/refit_plan_v3.txt); added after the results (Supplement, deviations table).
In the refit the tree ensembles were tuned with 50 Optuna trials each (exp40_v2_tune.py --trials 50), the neural
models with 30. This script repeats the tree search with 30 trials and otherwise identical settings (same objective,
search space, TPE sampler seed 0, model seed 0, mean imputation fitted on the training rows, validation AUC), refits
the 15 final seeds (0-14) as exp41_v2_classical.py does, and recomputes every contrast of the refit that involves a
tree model with the functions of exp68_refit_v3_analysis.py (CR2, Bell-McCaffrey df, calendar-year clusters, both
co-primary metrics) and the joint Holm test of the paper within each declared family.

It writes only to its own outputs and never to results/json, results/refit_v3 or the archived tree files:
  results/exp85_trees_30/v2_tuned_params.json, results/exp85_trees_30/tree_probs.npz,
  results/local_exp85_trees_30_trials.json
Run (about 3 min on a desktop CPU, in the v2 environment .venv-v2):
  LOR_DATASET=v2 V2_CAUSAL=1 PYTHONHASHSEED=0 python code/local_experiments/exp85_trees_30_trials.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))

OUT_DIR = os.path.join(ROOT, 'results', 'exp85_trees_30')
OUT_JSON = os.path.join(ROOT, 'results', 'local_exp85_trees_30_trials.json')
REFIT_TUNED = os.path.join(ROOT, 'results', 'refit_v3', 'trees', 'v2_tuned_params.json')
TRIALS, SEEDS, ALPHA = 30, 15, 0.05


def tune(X_tr, y_tr, X_va, y_va):
    """The search of exp40_v2_tune.py, verbatim, with 30 trials."""
    import optuna
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def rf_obj(t):
        p = dict(n_estimators=t.suggest_int('n_estimators', 100, 500, step=50), max_depth=t.suggest_int('max_depth', 3, 16),
                 min_samples_split=t.suggest_int('min_samples_split', 2, 20),
                 min_samples_leaf=t.suggest_int('min_samples_leaf', 1, 10),
                 max_features=t.suggest_categorical('max_features', ['sqrt', 'log2', 0.5]))
        m = RandomForestClassifier(**p, class_weight='balanced', random_state=0, n_jobs=-1).fit(X_tr, y_tr)
        return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

    def xgb_obj(t):
        p = dict(learning_rate=t.suggest_float('learning_rate', 0.01, 0.3, log=True), max_depth=t.suggest_int('max_depth', 2, 8),
                 min_child_weight=t.suggest_float('min_child_weight', 1, 20, log=True),
                 subsample=t.suggest_float('subsample', 0.5, 1.0), colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0),
                 reg_lambda=t.suggest_float('reg_lambda', 1e-3, 10, log=True), gamma=t.suggest_float('gamma', 0, 5))
        n_neg, n_pos = (y_tr == 0).sum(), (y_tr == 1).sum()
        m = XGBClassifier(**p, n_estimators=2000, early_stopping_rounds=50, eval_metric='auc', tree_method='hist',
                          scale_pos_weight=n_neg / max(n_pos, 1), random_state=0, n_jobs=-1)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        t.set_user_attr('best_iteration', int(m.best_iteration))
        return roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

    out = {}
    for name, obj in [('RF', rf_obj), ('XGB', xgb_obj)]:
        st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=0))
        st.optimize(obj, n_trials=TRIALS)
        out[name] = dict(params=st.best_params, best_val_auc=float(st.best_value), n_trials=TRIALS, sampler='TPE(seed=0)',
                         best_iteration=st.best_trial.user_attrs.get('best_iteration'))
        print(f'{name}: {st.best_params} | validation AUC {st.best_value:.4f}', flush=True)
    import optuna as o, sklearn, xgboost
    out['versions'] = dict(sklearn=sklearn.__version__, xgboost=xgboost.__version__, optuna=o.__version__)
    return out


def joint_p(v):
    """Joint p-value of the two-metric rule: max of the two CR2 p-values if the estimates agree in sign, else 1."""
    same = np.sign(v['pooled']['delta']) == np.sign(v['within']['delta'])
    return float(max(v['pooled']['p_cr2'], v['within']['p_cr2'])) if same else 1.0


def holm_adjusted(p):
    p = np.asarray(p, float); m = p.size; order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def main():
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('set LOR_DATASET=v2 and V2_CAUSAL=1')
    if os.path.exists(OUT_JSON):
        raise SystemExit(f'{OUT_JSON} exists: move it away to rerun')
    import dataset_v2
    import exp68_refit_v3_analysis as a68
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score

    # data, neural predictions and climatology of the refit; load() also checks that the archived refit trees are
    # reproduced from their stored parameters, so the environment matches the run
    ds, y, yv, P, V, clim_va, clim_te, years, stations = a68.load()
    P['CLIM'] = clim_te[None]
    imp = SimpleImputer(strategy='mean').fit(ds.X_sk)
    Xt, Xv, Xe = imp.transform(ds.X_sk), imp.transform(ds.X_va.numpy()), imp.transform(ds.X_te.numpy())
    yt, yva = ds.y_sk.astype(int), ds.y_va.numpy().astype(int)

    tuned = tune(Xt, yt, Xv, yva)
    os.makedirs(OUT_DIR, exist_ok=True)
    tuned_path = os.path.join(OUT_DIR, 'v2_tuned_params.json')
    json.dump(tuned, open(tuned_path, 'w'), indent=2)
    refit = json.load(open(REFIT_TUNED))

    dataset_v2.TUNED = tuned_path
    new = {'RF': [], 'XGB': []}
    for s in range(SEEDS):
        new['RF'].append(dataset_v2.rf_v2(s).fit(Xt, yt).predict_proba(Xe)[:, 1])
        new['XGB'].append(dataset_v2.xgb_fit_v2(s, Xt, yt, Xv, yva).predict_proba(Xe)[:, 1])
        print(f'seed {s:2d} RF {roc_auc_score(y, new["RF"][-1]):.4f} XGB {roc_auc_score(y, new["XGB"][-1]):.4f}', flush=True)
    new = {k: np.asarray(v) for k, v in new.items()}
    np.savez_compressed(os.path.join(OUT_DIR, 'tree_probs.npz'), RF=new['RF'], XGB=new['XGB'], y_te=y)

    old = {k: P[k] for k in ('RF', 'XGB')}
    res = dict(trials=TRIALS, seeds=SEEDS, n_test=int(y.size), tuned_30=tuned,
               tuned_50={k: refit[k] for k in ('RF', 'XGB')},
               same_setting={k: tuned[k]['params'] == refit[k]['params'] for k in ('RF', 'XGB')},
               auc={}, families={}, vs_climatology={})
    from qml_resolution import rank_auc, within_auc
    for k in ('RF', 'XGB'):
        res['auc'][k] = {lab: dict(pooled=float(rank_auc(y, p).mean()), within=float(within_auc(y, p, stations).mean()))
                         for lab, p in (('trials_50', old[k]), ('trials_30', new[k]))}
    P.update(new)
    fam_pairs = {f: a68.FAMILIES[f] for f in ('classical', 'hybrid')}
    for fam, pairs in fam_pairs.items():
        rows = {f'{a}-{b}': a68.contrast(y, P, a, b, years, stations) for a, b in pairs}
        pj = [joint_p(v) for v in rows.values()]
        for (k, v), p, adj in zip(rows.items(), pj, holm_adjusted(pj)):
            v['p_joint'], v['p_joint_holm'] = p, float(adj)
            v['resolved_after_joint_holm'] = bool(adj < ALPHA)
        res['families'][fam] = rows
    res['vs_climatology'] = {f'{m}-CLIM': a68.contrast(y, P, m, 'CLIM', years, stations) for m in ('RF', 'XGB')}
    res['any_resolved_after_joint_holm'] = any(v['resolved_after_joint_holm']
                                               for f in res['families'].values() for v in f.values())
    for fam, rows in res['families'].items():
        for k, v in rows.items():
            print(f"{fam:9s} {k:20s} pooled {v['pooled']['delta']:+.4f} p {v['pooled']['p_cr2']:.3f} | within "
                  f"{v['within']['delta']:+.4f} p {v['within']['p_cr2']:.3f} | {v['verdict']} | joint Holm "
                  f"{v['p_joint_holm']:.3f}", flush=True)
    for k, v in res['vs_climatology'].items():
        print(f"clim      {k:20s} pooled {v['pooled']['delta']:+.4f} p {v['pooled']['p_cr2']:.3f} | within "
              f"{v['within']['delta']:+.4f} p {v['within']['p_cr2']:.3f} | {v['verdict']}", flush=True)
    json.dump(res, open(OUT_JSON, 'w', encoding='utf-8'), indent=1, default=float)
    print('wrote', OUT_JSON)


if __name__ == '__main__':
    main()
