"""benchres.decide, run on the paper's data, gives the verdict columns of the paper's tables.

decide adds no test: its protocol labels (before and after Holm) and Holm-adjusted joint p-values must be those
printed in tab:paired_ci, computed from the archived predictions, and in tab:eupp, computed from the unrounded CR2
results of the deposited EUPPBench analysis (exp80, run once; not rerun here).
"""

from __future__ import annotations

import csv
import re

import numpy as np
from _archive import RES, TEX, load
from _latex import _read, _strip, table_rows  # type: ignore[attr-defined]

from benchres import cluster_robust_delta, cluster_robust_within_delta, decide
from benchres.resampling import ClusterRobustResult

TAG = {"resolved": "R", "metric-dependent": "MD", "not resolved": "--"}


def _paired_ci_tags() -> dict[str, tuple[str, str]]:
    """First cell -> (before Holm, after Holm with p_J) of the first line of each comparison of tab:paired_ci."""
    text = _read(TEX)
    pos = text.index("\\label{tab:paired_ci}")
    body = text[text.index("\\midrule", pos) : text.index("\\bottomrule", pos)]
    out = {}
    for line in body.splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
        if len(cells) == 7 and _strip(cells[0]):
            out[_strip(cells[0])] = (cells[5], cells[6])
    return out


def test_decide_gives_the_paired_table() -> None:
    v3 = RES / "refit_v3"
    with (v3 / "test_rows.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(float(r["y_te"])) for r in rows])
    years = np.array([int(r["year"]) for r in rows])
    stations = np.array([r["ciudad"] for r in rows])
    trees = np.load(v3 / "trees" / "results_rerun_train_only_canonical_probs.npz")
    probs = {"RF": trees["train_only_RF_probs"], "XGBoost": trees["train_only_XGB_probs"]}
    for name, key in (("LSTM", "PureLSTM"), ("LSTM+QNN", "LSTM_QNN"), ("Linear-4D", "CTRL_LINEAR4D")):
        probs[name] = np.load(v3 / f"final_{key}_probs.npz")["test"]
    families = [
        [("RF", "XGBoost"), ("RF", "LSTM"), ("XGBoost", "LSTM")],
        [("RF", "LSTM+QNN"), ("Linear-4D", "LSTM+QNN"), ("LSTM", "LSTM+QNN")],
    ]
    printed = _paired_ci_tags()
    seen = 0
    for pairs in families:
        family = {
            (a, b): {
                "pooled": cluster_robust_delta(y, probs[a], probs[b], years),
                "within": cluster_robust_within_delta(y, probs[a], probs[b], stations, years),
            }
            for a, b in pairs
        }
        for (a, b), v in decide(family).items():
            before, after = printed[f"{a} - {b}"]
            assert before == TAG[v.before_holm], (a, b, before, v.before_holm)
            assert after == f"{TAG[v.after_holm]} ({v.p_holm:.3f})", (a, b, after, v.p_holm)
            seen += 1
    assert seen == len(printed) == 6


def test_decide_gives_the_eupp_table() -> None:
    fam = load("local_exp80_eupp_analysis.json")["family"]
    assert not any(c[m]["floored"] for c in fam.values() for m in ("pooled", "within"))
    family = {
        (f, ""): {
            m: ClusterRobustResult(c[m]["delta"], c[m]["se_iid"], c[m]["se_cr1"], c[m]["se_cr2"], c[m]["df"])
            for m in ("pooled", "within")
        }
        for f, c in fam.items()
    }
    rows = {k.split()[0]: cells for k, cells in table_rows(TEX, "tab:eupp").items() if k[:1] == "F"}
    verdicts = decide(family, margin=0.01)  # the plan's equivalence margin, +/-0.01 AUC
    for (f, _), v in verdicts.items():
        cells = rows[f]
        assert cells[3] == f"{v.p_holm:.3f}", (f, cells[3])
        assert (cells[5], cells[6]) == (TAG[v.before_holm], TAG[v.after_holm]), f
    # F1, F4 and F5: resolved, and the gain is smaller than the margin; F2 and F3: metric-dependent, not resolved
    assert [f for (f, _), v in verdicts.items() if v.outcome == "better"] == ["F1", "F4", "F5"]
    assert all("negligible" in verdicts[(f, "")].codes for f in ("F1", "F4", "F5"))
    assert all(verdicts[(f, "")].before_holm == "metric-dependent" for f in ("F2", "F3"))
