"""Calibration function of the package (exp78): it reproduces the archived calibrations, and the text follows."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, in_text, load

R = load("local_exp78_package_calibration.json")
E71 = load("local_exp71_within_calibration.json")["rows"]
E48 = load("local_exp48_primary_calibration.json")["rows"]


def _pairs_refit() -> list[tuple[float, float]]:
    out = []
    for r in R["refit"]["rows"]:
        a = next(x for x in E71 if x["scenario"] == r["scenario"] and x["delta_design"] == r["delta"])
        cov = a["coverage"]
        out += [
            (r["coverage_cr2"], cov["pooled"]["cr2_bm"]),
            (r["coverage_delong"], cov["pooled"]["delong"]),
            (r["coverage_cr2_within"], cov["within"]["cr2_bm"]),
            (r["coverage_delong_within"], cov["within"]["delong"]),
            (r["resolved_both"], a["iu_resolved"]),
        ]
    return out


def _z(p: float, q: float, n: int, m: int) -> float:
    c = (p + q) / 2
    return abs(p - q) / (c * (1 - c) * (1 / n + 1 / m)) ** 0.5


def test_agrees_with_exp71_and_exp48() -> None:
    pairs = _pairs_refit()
    z = [_z(p, q, 4000, 4000) for p, q in pairs]
    assert len(pairs) == 60 and sum(x > 1.96 for x in z) == 4 and max(z) < 3
    assert max(abs(p - q) for p, q in pairs) <= 0.013
    in_text(
        SUPP_TEXT, "by at most 0.013 (60 comparisons, of which 4 differ by more than 1.96 Monte Carlo standard errors"
    )
    for r in R["pooled"]["rows"]:
        b = next(x for x in E48 if x["mask"] == "real" and x["scenario"] == r["scenario"] and x["delta"] == r["delta"])
        assert _z(r["coverage_cr2"], b["coverage"]["cr2_bm"], 4000, 600) < 3
        assert _z(r["coverage_delong"], b["coverage"]["delong"], 4000, 600) < 3


def test_claims() -> None:
    iid = [r for r in R["pooled"]["rows"] if r["scenario"] == "iid"]
    assert [round(r["ratio_q05"], 2) for r in iid] == [0.71, 0.71]
    t = R["timing_s"]
    assert (t["default_cells"], t["strata_cells"]) == (6, 12)
    assert (round(t["default"]), round(t["with_strata"])) == (7, 49)
    in_text(SUPP_TEXT, "in each of 6 settings took 7\\,s without strata, and in each of 12 settings 49\\,s with them")
    two = load("local_exp48_primary_calibration_2yr.json")["rows"]
    one = [r for r in E48 if r["mask"] == "real"]
    power = [
        next(r["rejection"]["cr2_bm"] for r in rows if r["delta"] == 0.02 and r["scenario"] == "iid")
        for rows in (one, two)
    ]
    assert [round(p, 2) for p in power] == [0.28, 0.22]
    in_text(SUPP_TEXT, "the power at a difference of 0.02 with independent years falls from 0.28 to 0.22")
    for label in ("app:fewclusters", "tab:years_needed"):
        assert label in SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
