"""Calibration with highly correlated scorers (exp74): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_TEXT, in_text, load
from _latex import numbers, table_rows

R = load("local_exp74_high_correlation_calibration.json")["rows"]
AR = ("specific_ar1", "station_year_specific_ar1")
GROUPS = {
    "Independent years": [x for x in R if x["scenario"] not in AR],
    "AR(1), scorer-specific": [x for x in R if x["scenario"] == AR[0]],
    "AR(1), year times station": [x for x in R if x["scenario"] == AR[1]],
}


def _cov(cells: list[dict], metric: str, method: str = "cr2_bm") -> list[float]:
    return [x["coverage"][metric][method] for x in cells]


def test_design() -> None:
    assert len(R) == 42 and all(x["reps"] == 4000 and x["skipped_single_class"] == 0 for x in R)
    assert sorted({x["rho"] for x in R}) == [0.93, 0.97, 0.99]


def test_table() -> None:
    rows = table_rows(SUPP, "tab:hc_cal")
    for label, cells in GROUPS.items():
        for rho in (0.93, 0.97, 0.99):
            c = [x for x in cells if x["rho"] == rho]
            want = f"{label}, rho = {rho}".split()
            key = next(
                k
                for k in rows
                if k.replace("$", "")
                .replace("\\times", " times ")
                .replace("\\rho", " rho ")
                .replace("=", " = ")
                .split()
                == want
            )
            se = [x["mean_se_cr2"]["pooled"] for x in c]
            iu = [x["iu_resolved_wrong_or_null"] for x in c if x["delta_design"] == 0]
            expected = [(f(se), 4) for f in (min, max)]
            for v in (_cov(c, "pooled"), _cov(c, "within"), _cov(c, "pooled", "delong"), iu):
                expected += [(f(v), 3) for f in (min, max)]
            printed = [n for cell in rows[key] for n in numbers(cell)]
            assert len(printed) == len(expected), want
            for p, (e, nd) in zip(printed, expected, strict=True):
                assert round(e, nd) == abs(p.value), (want, p.value, e)


def test_claims() -> None:
    ind = GROUPS["Independent years"]
    ranges = [round(f(v), 3) for v in (_cov(ind, "pooled"), _cov(ind, "within")) for f in (min, max)]
    assert ranges == [0.946, 0.959, 0.952, 0.966]
    se = [x["mean_se_cr2"]["pooled"] for x in R]
    assert (round(min(se), 4), round(max(se), 3)) == (0.0035, 0.013)
    iu = [x["iu_resolved_wrong_or_null"] for x in R if x["delta_design"] == 0]
    assert round(100 * max(iu), 1) == 3.0
    bad = _cov(GROUPS["AR(1), year times station"], "pooled")
    assert (round(min(bad), 3), round(max(bad), 3)) == (0.898, 0.912)
    in_text(MAIN_TEXT, "CR2 covers at 0.946--0.959 on the pooled and 0.952--0.966 on the within-station AUC")
    in_text(SUPP_TEXT, "in 1.6--3.0\\,\\% of replications")
    se_ind = [x["mean_se_cr2"]["pooled"] for x in ind]
    assert (round(min(se_ind), 4), round(max(se_ind), 3)) == (0.0035, 0.012)
    assert "until their paired standard error is 0.0035--0.012 with independent years" in SUPP_TEXT
    # 2026-12-16 review: the robustness to correlated scorers is stated in S only
    assert "The exception is the same as before: with AR(1) years and year$\\times$station effects" in SUPP_TEXT
    in_text(SUPP_TEXT, "0.898--0.912")
