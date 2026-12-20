"""Trees re-tuned with 30 trials (exp85, not in the plan): same settings and predictions as the 50-trial refit."""

from __future__ import annotations

import numpy as np
from _archive import MAIN_TEXT, RES, SUPP_TEXT, in_text, load

E = load("local_exp85_trees_30_trials.json")


def test_same_settings_and_predictions() -> None:
    assert E["trials"] == 30 and E["seeds"] == 15
    assert E["same_setting"] == {"RF": True, "XGB": True}
    new = np.load(RES / "exp85_trees_30" / "tree_probs.npz")
    old = np.load(RES / "refit_v3" / "trees" / "results_rerun_train_only_canonical_probs.npz")
    assert np.abs(new["RF"] - old["train_only_RF_probs"]).max() < 1e-15
    assert np.abs(new["XGB"] - old["train_only_XGB_probs"]).max() < 1e-15


def test_verdicts_unchanged() -> None:
    a3 = load("refit_v3/analysis.json")
    for fam in ("classical", "hybrid"):
        for k, v in E["families"][fam].items():
            ref = a3["families"][fam][k]
            assert v["verdict"] == ref["verdict"], k
            for m in ("pooled", "within"):
                assert abs(v[m]["p_cr2"] - ref[m]["p_cr2"]) < 1e-12, (k, m)
    assert not E["any_resolved_after_joint_holm"]


def test_text() -> None:
    in_text(
        SUPP_TEXT,
        "selects the same settings for both trees, because the best trial of each 50-trial search lies among its first 30",
    )
    # 2026-12-12: post-hoc analyses carry a dagger in the main text; Table S6 lists them
    in_text(
        MAIN_TEXT,
        "30 Optuna trials for every neural model (50 for the trees; a 30-trial search$^\\dagger$ selects the same settings)",
    )
    in_text(SUPP_TEXT, "Trees re-tuned with 30 trials, the budget of the neural models")
