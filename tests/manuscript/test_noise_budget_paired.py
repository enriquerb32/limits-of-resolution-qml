"""Noise budget of one model and of the paired difference (exp89; not in the plan, added after the results).

The decomposition does not count a seed's own case-level errors twice: V_int = S/(S-1)(SE1^2 - SES^2),
V_shared = (S SES^2 - SE1^2)/(S-1); seed share s2/(s2 + V_shared) for one run and (s2/S)/(s2/S + V_shared) for S seeds.
"""

from __future__ import annotations

import re

import numpy as np
from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load
from _latex import numbers

R = load("local_exp89_noise_budget_paired.json")
A3 = load("refit_v3/analysis.json")
E75 = load("local_exp75_cr2_plus_seeds.json")["contrasts"]
S = 15
NAMES = {
    "RF": "RF",
    "XGB": "XGBoost",
    "PureLSTM": "LSTM",
    "LSTM_QNN": "LSTM+QNN",
    "CTRL_LINEAR4D": "Linear-4D",
    "FOURIER1": "Fourier-1",
    "FOURIER2": "Fourier-2",
    "FOURIER3": "Fourier-3",
    "FOURIER4": "Fourier-4",
    "FOURIER_FULL1": "Full Fourier-1",
    "FOURIER_FULL2": "Full Fourier-2",
    "FOURIER_FULL4": "Full Fourier-4",
}
DECLARED = {k for f in A3["families"].values() for k in f}


def _panel(start: str) -> list[tuple[str, str, list[str]]]:
    text = SUPP_ONLY_TEXT[SUPP_ONLY_TEXT.index(start) :]
    text = text[: text.index("\\bottomrule")]
    rows, name = [], ""
    for line in text.splitlines():
        if "&" not in line or "\\textbf{Difference}" in line or "multicolumn" in line or "\\textbf{Quantity}" in line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
        name = cells[0].replace("$-$", "-") or name
        rows.append((name, cells[1], cells[2:]))
    return rows


def test_decomposition_identities() -> None:
    for c in R["paired"].values():
        for m in ("pooled", "within"):
            r = c[m]
            assert np.isclose(r["v_int"], S / (S - 1) * (r["se1_sq"] - r["ses_sq"]))
            assert np.isclose(r["v_shared_raw"], (S * r["ses_sq"] - r["se1_sq"]) / (S - 1))
            assert np.isclose(r["v_shared_raw"] + r["v_int"] / S, r["ses_sq"])  # SES^2 = V_shared + V_int / S
            assert r["v_shared"] == max(r["v_shared_raw"], 0.0) and r["v_shared_floored"] == (r["v_shared_raw"] < 0)
            assert np.isclose(r["share_1"], r["s2"] / (r["s2"] + r["v_shared"]))
            assert np.isclose(r["share_S"], (r["s2"] / S) / (r["s2"] / S + r["v_shared"]))


def test_panel_b() -> None:
    assert set(R["paired"]) >= DECLARED and len(DECLARED) == 13
    rows = _panel("(b) Paired difference (CR2)")
    assert len(rows) == 26
    for name, metric, cells in rows:
        key = next(k for k in DECLARED if "{} - {}".format(*(NAMES[x] for x in k.split("-"))) == name)
        r = R["paired"][key][metric]
        expected = [
            np.sqrt(r["skill"]),
            np.sqrt(max(r["v_int"], 0)),
            np.sqrt(r["v_shared"]),
            100 * r["share_1"],
            100 * r["share_S"],
        ]
        got = [n for c in cells for n in numbers(c)]
        assert len(got) == len(expected), (name, metric, cells)
        for n, e in zip(got, expected, strict=True):
            assert n.matches(e), (name, metric, n, e)
        assert ("$^{\\ast}$" in cells[2]) == r["v_shared_floored"], (name, metric)
    floored = {k for k, c in R["paired"].items() for m in ("pooled", "within") if c[m]["v_shared_floored"]}
    assert floored == {"FOURIER_FULL4-LSTM_QNN", "LSTM_QNN-FROZEN_IDENTITY", "LSTM_QNN-FROZEN_RANDOM"}


def test_panel_a() -> None:
    A = R["single_model"]
    order = ("RF", "XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED")
    for m in order:
        assert not A[m]["iid"]["v_shared_floored"] and not A[m]["block"]["v_shared_floored"]
        assert np.isclose(A[m]["mean"], A3["auc"][m]["pooled"])
    text = SUPP_ONLY_TEXT[SUPP_ONLY_TEXT.index("(a) Single model") :]
    line = next(x for x in text.splitlines() if x.startswith("\\textbf{Seed share, one run"))
    got = numbers(line)
    expected = [100 * A[m][k]["share_1"] for m in order for k in ("iid", "block")]
    assert all(n.matches(e) for n, e in zip(got, expected, strict=True)), (got, expected)


def test_claims_in_main_text() -> None:
    A = R["single_model"]
    others = [100 * A[m][k]["share_1"] for m in ("XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED") for k in ("iid", "block")]
    assert round(100 * A["RF"]["iid"]["share_1"]) == 2 and (round(min(others)), round(max(others))) == (12, 27)
    rest = [R["paired"][k]["pooled"] for k in DECLARED if k != "FOURIER_FULL4-LSTM_QNN"]
    assert (round(100 * min(r["share_1"] for r in rest)), round(100 * max(r["share_1"] for r in rest))) == (57, 96)
    assert (round(100 * min(r["share_S"] for r in rest)), round(100 * max(r["share_S"] for r in rest))) == (8, 60)
    assert R["paired"]["FOURIER_FULL4-LSTM_QNN"]["pooled"]["v_shared_floored"]
    # 2026-12-19 review (MLST fit): Sec. 6.3 moved to S (before tab:budget); the main text keeps the paired shares
    assert "the seed share is 2\\,\\% for random forest and 12--27\\,\\% for the other models" in SUPP_ONLY_TEXT
    assert "the seeds account for 57--96\\,\\% of the variance of the difference in pooled AUC" in MAIN_TEXT
    # 2026-12-14 review: Full Fourier-4 (all of the variance, shared error floored at 0) is named;
    # 2026-12-17 review: as the exception, with the reason (6,561 features for 2,332 training cases); the floored
    # shared error is explained in S (tab:budget)
    assert "averaging 15 seeds lowers this to 8--60\\,\\%" in MAIN_TEXT
    assert (
        "The exception is \\texttt{Full Fourier-4}, with 6{,}561 features for 2{,}332 training cases: each seed "
        "fits a different function, so the seeds dominate even after averaging."
    ) in SUPP_ONLY_TEXT
    assert R["paired"]["FOURIER_FULL4-LSTM_QNN"]["pooled"]["share_S"] > 0.99
    assert "no shared sampling error is detectable" in SUPP_ONLY_TEXT


def test_cr2_plus_seeds_is_conservative() -> None:
    """CR2 + seeds as used (exp75) against the decomposition: widening and the two verdicts it would change."""
    widen = [1 / c[m]["width_ratio"] - 1 for c in R["cr2_plus_seeds"].values() for m in ("pooled", "within")]
    assert all(w >= 0 for w in widen)
    assert (round(100 * min(widen), 1), round(100 * max(widen))) == (0.2, 36)
    assert sorted(R["cr2_plus_seeds_verdict_changes"]) == ["FOURIER4-LSTM_QNN/within", "RF-XGB/within"]
    for key, c in R["cr2_plus_seeds"].items():
        for m in ("pooled", "within"):
            assert c[m]["ci_used"] == E75[key][m]["ci_cr2_seeds"]
    assert "the overlap widens it by 0.2--36\\,\\%" in SUPP_ONLY_TEXT
    assert (
        "random forest against XGBoost and Fourier-4 against \\texttt{LSTM+QNN}, both within stations" in SUPP_ONLY_TEXT
    )
