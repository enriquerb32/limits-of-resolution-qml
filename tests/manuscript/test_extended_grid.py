"""Calibration outside the simulated range (exp91; not in the plan, added after the results): Table S19 (b) and text."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load

R = load("local_exp91_extended_grid.json")["rows"]
LABELS = {
    "K = 5": "5 clusters",
    "K = 8": "8 clusters",
    "prevalence 0.05": "Prevalence 0.05",
    "prevalence 0.10": "Prevalence 0.10",
    "20 % of clusters without positives": "20\\,\\% of clusters without positives",
    "AUC 0.965": "AUC 0.965 (true differences 0 and 0.005)",
}


def _panel_b() -> dict[str, list[str]]:
    text = SUPP_ONLY_TEXT[SUPP_ONLY_TEXT.index("(b) Outside the simulated range") :]
    text = text[: text.index("\\bottomrule")]
    out = {}
    for line in text.splitlines():
        if "&" in line and "Settings" not in line and "multicolumn" not in line:
            cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
            out[cells[0]] = cells[1:]
    return out


def test_design() -> None:
    assert len(R) == 24 and all(r["reps"] == 4000 for r in R)
    assert {r["scenario"] for r in R} == {"independent clusters", "cluster effects"}


def test_panel_b() -> None:
    rows = _panel_b()
    assert set(rows) == set(LABELS.values())
    for setting, label in LABELS.items():
        rr = [r for r in R if r["setting"] == setting]
        assert len(rr) == 4
        expected = []
        for q in ("delong", "cr1", "cr2", "jackknife"):
            v = [r[f"coverage_{q}"] for r in rr]
            expected += [min(v), max(v)]
        expected.append(max(r["resolved_cr2"] for r in rr if r["delta"] == 0))
        expected.append(max(r["wrong_sign_cr2"] for r in rr if r["delta"] > 0))
        got = [float(x) for c in rows[label] for x in re.findall(r"\d+\.\d+", c)]  # "0.951--0.956" is a range
        assert len(got) == len(expected), label
        for n, e in zip(got, expected, strict=True):
            assert abs(n - e) <= 0.0005 + 1e-12, (label, n, e)


def test_claims() -> None:
    cr2 = [r["coverage_cr2"] for r in R]
    few = [r["coverage_cr2"] for r in R if r["K"] in (5, 8)]
    delong = [r["coverage_delong"] for r in R if r["scenario"] == "cluster effects"]
    assert (round(min(cr2), 3), round(max(cr2), 3)) == (0.941, 0.957)
    assert (round(min(few), 3), round(max(few), 3)) == (0.951, 0.956)
    assert (round(min(delong), 3), round(max(delong), 3)) == (0.901, 0.943)
    assert round(100 * max(r["resolved_cr2"] for r in R if r["delta"] == 0), 1) == 5.9
    assert round(100 * max(r["wrong_sign_cr2"] for r in R if r["delta"] > 0), 1) == 0.5
    assert sorted({round(r["bm_df"], 1) for r in R if r["K"] in (5, 8)}) == [3.5, 6.2]
    # 2026-12-12: the numbers moved to S; the main text points to Table S19b and keeps the caution
    assert "Checks with rare positives, AUCs near 0.97 or only 5--8 clusters" in MAIN_TEXT
    assert "0.941--0.957" not in MAIN_TEXT
    assert "CR2 covered at 0.941--0.957 in every setting, and at 0.951--0.956 with 5 or 8 clusters" in SUPP_ONLY_TEXT
    assert "DeLong undercovered whenever clusters had effects (0.901--0.943)" in SUPP_ONLY_TEXT
