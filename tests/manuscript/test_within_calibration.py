"""Calibration of the within-station AUC and the intersection-union rule (exp71): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_TEXT, in_text, load
from _latex import numbers, table_rows

R = load("local_exp71_within_calibration.json")
CELLS = {(x["scenario"], x["delta_design"]): x for x in R["rows"]}
NAMES = {
    "Independent cases": "iid",
    "Shared year effects": "shared",
    "Scorer-specific year effects": "specific",
    "Year times station effects": "station_year",
    "Prevalence dipole, base-rate scorer": "dipole",
    "AR(1), scorer-specific": "specific_ar1",
    "AR(1), year times station": "station_year_specific_ar1",
}


def _key(label: str) -> str:
    return label.replace("\\times", " times ").replace("  ", " ").strip()


def test_design_is_the_refit_mask() -> None:
    d = R["design"]
    assert d["rows"] == 533 and d["years"] == 19
    assert d["stations"]["San_Javier"] == {"rows": 39, "positives": 15, "years": 4}
    assert d["stations"]["Valencia"] == {"rows": 53, "positives": 29, "years": 5}
    assert all(x["reps"] == 4000 and x["skipped_single_class"] == 0 for x in R["rows"])


def test_table() -> None:
    rows = {_key(k): v for k, v in table_rows(SUPP, "tab:within_cal").items() if k != "Scenario"}
    assert set(rows) == set(NAMES), set(rows) ^ set(NAMES)
    for label, sc in NAMES.items():
        a, b = CELLS[(sc, 0.0)], CELLS[(sc, 0.02)]
        expected = [
            a["coverage"]["pooled"]["cr2_bm"],
            b["coverage"]["pooled"]["cr2_bm"],
            a["coverage"]["within"]["cr2_bm"],
            b["coverage"]["within"]["cr2_bm"],
            a["coverage"]["within"]["delong"],
            b["coverage"]["within"]["delong"],
            a["iu_resolved_wrong_or_null"],
            b["iu_resolved"],
            b["rejection"]["pooled"]["cr2_bm"],
        ]
        printed = [n for c in rows[label] for n in numbers(c)]
        assert len(printed) == len(expected), label
        for p, e in zip(printed, expected, strict=True):
            assert p.matches(e), (label, p.value, e)


def test_ranges_in_text() -> None:
    w = [x["coverage"]["within"]["cr2_bm"] for x in R["rows"]]
    iu0 = [x["iu_resolved_wrong_or_null"] for x in R["rows"] if x["delta_design"] == 0]
    assert round(min(w), 3) == 0.943 and round(max(w), 3) == 0.961
    assert round(min(iu0), 3) == 0.018 and round(max(iu0), 3) == 0.031
    in_text(MAIN_TEXT, "covers the within-station difference at 0.943--0.961 in all 14 settings", "at most 3.1\\,\\%")
    in_text(SUPP_TEXT, "in only 1.8--3.1\\,\\% of replications")
    same = [
        x for x in R["rows"] if x["delta_design"] == 0.02 and x["scenario"] != "dipole"
    ]  # equal truth on both metrics
    iu, pooled = [x["iu_resolved"] for x in same], [x["rejection"]["pooled"]["cr2_bm"] for x in same]
    assert [round(100 * f(v)) for v in (iu, pooled) for f in (min, max)] == [11, 20, 19, 29]
    # 2026-12-16 review: the main text shows the single-metric alternative and its cost
    assert "The pooled AUC alone would resolve it in 19--29\\,\\%, but it would also credit a model" in MAIN_TEXT
    in_text(MAIN_TEXT, "is resolved in only 11--20\\,\\% of test sets")
    st = load("refit_v3/analysis.json")["stations"]
    w = {k: v["pos"] * (v["n"] - v["pos"]) for k, v in st.items()}
    share = [round(100 * w[k] / sum(w.values())) for k in ("Barcelona", "Alicante", "Valencia", "San_Javier")]
    assert share == [53, 42, 3, 2]
    in_text(
        SUPP_TEXT,
        "Barcelona and Alicante carry 53\\,\\% and 42\\,\\% of the weight, Valencia 3\\,\\% and San Javier 2\\,\\%",
    )
    in_text(
        SUPP_TEXT,
        "The price is power: 0.11--0.20 at a design difference of 0.02. The pooled AUC alone reaches 0.19--0.29",
    )
    se = [x["mean_se_cr2"]["pooled"] for x in same]
    fam = [v["pooled"]["se_cr2"] for f in load("refit_v3/analysis.json")["families"].values() for v in f.values()]
    assert [round(f(v), 3) for v in (se, fam) for f in (min, max)] == [0.013, 0.018, 0.003, 0.009]
    in_text(SUPP_TEXT, "have a paired standard error on the pooled AUC of 0.013--0.018")
    in_text(SUPP_TEXT, "The fitted models of the refit have 0.003--0.009")
    c = R["within_truth_check"]
    assert round(c["monte_carlo"], 4) == 0.0196 and round(c["mc_se"], 4) == 0.0003
    in_text(SUPP_TEXT, "gives 0.0196 (standard error 0.0003) for an analytic 0.0200")
