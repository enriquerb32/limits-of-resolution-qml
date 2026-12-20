"""MLST-fit review (2026-12-19): four consistency fixes and a substantive reason for CR2 over the jackknife."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT


def test_comparison_count_explained_in_table_two_cases() -> None:
    # Table 4 says "0 of 14"; the supplement also speaks of 13 distinct comparisons
    assert "0 of 14$^\\dagger$" in MAIN_TEXT
    assert "(14 comparisons, 13 distinct, because \\texttt{Linear-4D} enters two)" in MAIN_TEXT


def test_stricter_reading_names_why_f2_changes() -> None:
    # F2 was never resolved; under the stricter reading it changes because it is no longer metric-dependent
    # (four-week blocks: MD -> not resolved, Table S eupp_sens)
    assert "By the stricter reading F1, F2 and F4 would be exploratory" not in SUPP_ONLY_TEXT
    assert (
        "By the stricter reading F1 and F4 (no longer resolved after Holm) and F2 (no longer metric-dependent) "
        "would be exploratory"
    ) in SUPP_ONLY_TEXT


def test_cr2_over_jackknife_has_a_substantive_reason() -> None:
    # the supplement (external replay) gives 0.902 vs 0.905 and fewer resolved differences for the jackknife
    assert (
        "the jackknife lifted the lowest coverage only from 0.902 to 0.905 and resolved fewer differences" in MAIN_TEXT
    )
    assert "Its extra width barely lifts the lowest coverage (0.905 against 0.902)" in SUPP_ONLY_TEXT
    assert "CR2 remains primary because both analysis plans prespecified it" not in MAIN_TEXT
