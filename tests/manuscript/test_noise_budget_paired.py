"""Noise budget of the paired difference (exp89; not in the plan, added after the results): printed numbers follow the archive."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load
from _latex import numbers

R = load("local_exp89_noise_budget_paired.json")
A3 = load("refit_v3/analysis.json")
E75 = load("local_exp75_cr2_plus_seeds.json")["contrasts"]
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
CLASSICAL_HYBRID = ("RF-XGB", "RF-PureLSTM", "XGB-PureLSTM", "RF-LSTM_QNN", "CTRL_LINEAR4D-LSTM_QNN", "PureLSTM-LSTM_QNN")


def _panel_b() -> list[tuple[str, str, list[str]]]:
    text = SUPP_ONLY_TEXT[SUPP_ONLY_TEXT.index("(b) Paired difference") :]
    text = text[: text.index("\\bottomrule")]
    rows, name = [], ""
    for line in text.splitlines():
        if "&" not in line or "\\textbf" in line or "multicolumn" in line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
        name = cells[0].replace("$-$", "-") or name
        rows.append((name, cells[1], cells[2:]))
    return rows


def test_panel_b() -> None:
    declared = {k for f in A3["families"].values() for k in f}
    assert set(R["contrasts"]) == declared and len(declared) == 13
    rows = _panel_b()
    assert len(rows) == 26
    for name, metric, cells in rows:
        key = next(k for k in R["contrasts"] if "{} - {}".format(*(NAMES[x] for x in k.split("-"))) == name)
        r = R["contrasts"][key][metric]
        got = [n for c in cells for n in numbers(c)]
        expected = [r["se_cr2_1"], r["se_cr2_15"], r["sd_seed_1"], r["sd_seed_15"], 100 * r["share_1"], 100 * r["share_15"]]
        assert len(got) == len(expected), (name, metric)
        for n, e in zip(got, expected, strict=True):
            assert n.matches(e), (name, metric, n, e)


def test_check_against_cr2_plus_seeds() -> None:
    """With the same t quantile, the 15-seed share is 1 - (width CR2 / width CR2 + seeds)^2 of Table S23."""
    for key, c in R["contrasts"].items():
        for m in ("pooled", "within"):
            lo, hi = E75[key][m]["ci_cr2"]
            lo2, hi2 = E75[key][m]["ci_cr2_seeds"]
            assert abs(1 - ((hi - lo) / (hi2 - lo2)) ** 2 - c[m]["share_15"]) < 1e-6, (key, m)


def test_claims_in_main_text() -> None:
    lo1, hi1 = R["range_pooled_share_1"]
    ch = [R["contrasts"][k]["pooled"]["share_15"] for k in CLASSICAL_HYBRID]
    fourier = [c["pooled"]["share_15"] for k, c in R["contrasts"].items() if k.startswith("FOURIER")]
    assert (round(100 * lo1), round(100 * hi1)) == (36, 51)
    assert (round(100 * min(ch)), round(100 * max(ch))) == (8, 37)
    assert (round(100 * min(fourier)), round(100 * max(fourier))) == (26, 55)
    assert "the seeds account for 36--51\\,\\% of the variance of the difference in pooled AUC" in MAIN_TEXT
    assert "Averaging 15 seeds lowers this to 8--37\\,\\% in the classical and hybrid families" in MAIN_TEXT
    assert "but leaves 26--55\\,\\% against the Fourier controls" in MAIN_TEXT
