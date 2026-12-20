"""Label completeness of the 533 refit targets (exp83): the supplement's claim covers the primary test set."""

from __future__ import annotations

from _archive import SUPP_TEXT, in_text, load

R = load("local_exp83_label_completeness_533.json")


def test_all_533_targets_complete() -> None:
    assert R["n"] == 533 and R["all_label_ok"]
    assert R["missing_days_hist"] == {"0": 533} and R["test_rows_incomplete"] == 0
    # 2026-12-12: scripts live in tab:scripts; the dagger marks the post-hoc check and points to tab:deviations
    in_text(SUPP_TEXT, "all 529 test targets of the archived pipeline and all 533 of the refit$^\\dagger$")
    table = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "Label completeness of the 533 test targets of the refit" in table
    scripts = SUPP_TEXT.split("\\label{tab:scripts}")[1].split("\\end{table}")[0]
    assert "exp83_label_completeness_533.py" in scripts
