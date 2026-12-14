"""Limitations: the white-noise band of a lag-1 correlation over the 19 test years (2026-12-12)."""

from __future__ import annotations

from _archive import MAIN_TEXT, load

REFIT = load("refit_v3/analysis.json")


def test_band_of_19_years() -> None:
    n_years = REFIT["n_years"]
    assert n_years == 19
    # consecutive test years give n_years - 1 pairs; the 95 % band of an estimated autocorrelation
    # with no true correlation is +-1.96/sqrt(pairs), as in the EUPPBench check (tab:eupp_weeks)
    band = 1.96 / (n_years - 1) ** 0.5
    assert round(band, 2) == 0.46
    assert (
        "with 19 years, an estimated correlation between consecutive years scatters by about $\\pm0.46$ "
        "even when there is none" in MAIN_TEXT
    )
