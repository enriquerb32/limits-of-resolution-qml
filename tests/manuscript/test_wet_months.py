"""How often P60 is exceeded at each station (exp95): the sentence of Sec. 6.1 follows the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load

R = load("local_exp95_wet_months.json")
LEVANTE = ("Alicante", "San_Javier", "Valencia")
SEASONS = {"winter": (12, 1, 2), "spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11)}


def test_threshold_and_counts() -> None:
    assert R["n_labeled_months"] == 2847 and round(R["p60_mm"], 1) == R["threshold_mm"] == 29.9
    assert {k: v["n_months"] for k, v in R["stations"].items()} == {
        "Alicante": 699,
        "Barcelona": 809,
        "San_Javier": 629,
        "Valencia": 710,
    }  # as in Sec. S1 (thresholds)


def test_wet_months_sentence() -> None:
    per_year = {k: v["wet_months_per_year"] for k, v in R["stations"].items()}
    lev = [per_year[k] for k in LEVANTE]
    assert (round(min(lev), 1), round(max(lev), 1)) == (3.5, 4.7)
    assert round(per_year["Barcelona"], 1) == 6.6
    # "most often in autumn": at every station the autumn months exceed P60 more often than those of any other season
    for k, v in R["stations"].items():
        share = {int(m): s for m, s in v["share_wet_by_calendar_month"].items()}
        by_season = {s: sum(share[m] for m in months) for s, months in SEASONS.items()}
        assert max(by_season, key=by_season.get) == "autumn", (k, by_season)
    # 2026-12-18 cuts: the sentence moved from Sec. 6.1 to S (one threshold for all stations)
    assert (
        "$P_{60}$ is exceeded in about four months a year at Alicante, San Javier and Valencia "
        "(3.5--4.7 in 1938--1996, against 6.6 at Barcelona), most often in autumn." in SUPP_ONLY_TEXT
    )
    assert "most often in autumn" not in MAIN_TEXT
