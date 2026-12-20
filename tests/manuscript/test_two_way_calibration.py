"""Calibration of the years x seeds bootstrap (exp73): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_TEXT, in_text, load
from _latex import numbers, table_rows

R = load("local_exp73_two_way_calibration.json")
GROUPS = {
    "Independent years (18 settings)": ("iid", "specific", "station_year"),
    "AR(1), scorer-specific (6 settings)": ("specific_ar1",),
    "AR(1), year times station (6 settings)": ("station_year_specific_ar1",),
}
METHODS = ("years_seeds", "years_only", "cr2", "cr2_plus_seeds")


def _cells(names: tuple[str, ...]) -> list[dict]:
    return [x for x in R["rows"] if x["scenario"] in names]


def test_design() -> None:
    assert len(R["rows"]) == 30 and all(x["used"] == x["reps"] == 4000 and x["B"] == 999 for x in R["rows"])
    assert {x["seed_sd_design"] for x in R["rows"]} == {0.0, 0.01, 0.02}


def test_table() -> None:
    rows = table_rows(SUPP, "tab:two_way_cal")
    for label, names in GROUPS.items():
        for metric in ("pooled", "within"):
            want = f"{label}, {metric}".split()
            key = next(k for k in rows if k.replace("$", "").replace("\\times", " times ").split() == want)
            expected = [f(x["coverage"][metric][q] for x in _cells(names)) for q in METHODS for f in (min, max)]
            printed = [n for c in rows[key] for n in numbers(c)]
            assert len(printed) == len(expected), want
            for p, e in zip(printed, expected, strict=True):
                assert round(e, 3) == abs(p.value), (want, p.value, e)


def test_claims_in_text() -> None:
    ind = _cells(GROUPS["Independent years (18 settings)"])
    both = ("pooled", "within")
    ys = [x["coverage"][m]["years_seeds"] for x in ind for m in both]
    plus = [x["coverage"][m]["cr2_plus_seeds"] for x in ind for m in both]
    assert (round(min(ys), 3), round(max(ys), 3)) == (0.922, 0.943)
    assert (round(min(plus), 3), round(max(plus), 3)) == (0.950, 0.964)
    null = [100 * x["rejection"][m]["years_seeds"] for x in ind if x["delta"] == 0 for m in both]
    assert (round(min(null)), round(max(null))) == (6, 8)
    in_text(SUPP_TEXT, "percentile interval covers at 0.922--0.943 on the two metrics", "covers at 0.950--0.964")
    in_text(SUPP_TEXT, "It is somewhat too narrow, like the year-block percentile bootstrap on which it builds")
    # 2026-12-16 review: why it is conservative is explained in S only
    assert "so this interval counts them twice and is conservative" in SUPP_TEXT
    # 2026-12-14 review: the simulated coverage of CR2 + seeds is now in the main text too
    assert "covered at 0.950--0.964 in simulations with 15 seeds and independent years" in MAIN_TEXT
    in_text(SUPP_TEXT, "rejects a null difference in 6--8\\,\\% of replications")
