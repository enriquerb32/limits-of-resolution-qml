"""EUPPBench case study (exp80, exp81): the printed table and claims follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, TEX, load
from _latex import numbers, table_rows

R = load("local_exp80_eupp_analysis.json")
C = load("local_exp81_eupp_classification.json")["contrasts"]
CAL = load("local_exp79_eupp_calibration.json")
NAMES = {
    "F1": "F1 EMOS - RAW-LR",
    "F2": "F2 MBM - EMOS",
    "F3": "F3 DRN - EMOS",
    "F4": "F4 ANET - EMOS",
    "F5": "F5 ANET - DRN",
}
VERDICT = {"resolved": "R", "metric-dependent": "MD"}


def test_table() -> None:
    rows = table_rows(TEX, "tab:eupp")
    for f, name in NAMES.items():
        c, cells = R["family"][f], rows[name]
        p, w = c["pooled"], c["within"]
        expected = [
            [p["delta"], *p["ci"]],
            [w["delta"], *w["ci"]],
            [p["ratio_cr2_iid"], w["ratio_cr2_iid"]],
            [p["mde"], w["mde"]],
            [c["p_holm_joint"]],
        ]
        for cell, e in zip(cells[:5], expected, strict=True):
            printed = numbers(cell)
            assert len(printed) == len(e), (f, cell)
            assert all(n.matches(v) for n, v in zip(printed, e, strict=True)), (f, cell, e)
        k = C[f]
        label = VERDICT[k["verdict"]] + (", E" if k["exploratory"] else ", robust" if k["verdict"] == "resolved" else "")
        assert cells[5].replace("$^{\\ast}$", "") == label and ("ast" in cells[5]) == k["score_dependent"], f


def test_claims() -> None:
    fam = R["family"].values()
    assert (R["n"], R["weeks"], R["stations"]) == (35935, 45, 120)
    assert all(c["delong_both"] and c["equivalent"] for c in fam)
    ratios = [c[m]["ratio_cr2_iid"] for c in fam for m in ("pooled", "within")]
    assert (round(min(ratios), 1), round(max(ratios), 1)) == (1.8, 2.7) and "1.8--2.7 times smaller" in MAIN_TEXT
    assert [round(C[f]["blocks"]["4 weeks"]["p_holm_joint"], 3) for f in ("F1", "F4")] == [0.065, 0.065]
    assert C["F2"]["blocks"]["4 weeks"]["verdict"] == "not resolved"
    assert [f for f in C if C[f]["exploratory"]] == ["F1", "F2", "F4"]
    assert [f for f in C if C[f]["score_dependent"]] == ["F1", "F2", "F3", "F4"]
    cov = {
        ar: [r[q] for r in CAL["rows"] if r["scenario"].startswith("AR(1)") == ar for q in ("coverage_cr2", "coverage_cr2_within")]
        for ar in (False, True)
    }
    assert (min(cov[False]), max(cov[False])) == (0.930, 0.960) and "0.930--0.960 with independent weeks" in MAIN_TEXT
    assert (round(min(cov[True]), 2), round(max(cov[True]), 2)) == (0.87, 0.91) and "0.87--0.91 with AR(1) weeks" in MAIN_TEXT
    pred = R["predictions"]
    assert all(pred[f"P{i}"]["held"] for i in range(1, 6))
    assert pred["E1 (not counted)"]["held"] and not pred["E2 (not counted)"]["held"]
    assert "\nD1 &" in SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
