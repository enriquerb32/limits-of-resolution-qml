"""Label completeness of the 533 refit targets (exp83): the supplement's claim covers the primary test set."""

from __future__ import annotations

from _archive import SUPP_TEXT, in_text, load

R = load("local_exp83_label_completeness_533.json")


def test_all_533_targets_complete() -> None:
    assert R["n"] == 533 and R["all_label_ok"]
    assert R["missing_days_hist"] == {"0": 533} and R["test_rows_incomplete"] == 0
    in_text(
        SUPP_TEXT,
        "all 529 test targets of the archived pipeline (\\path{exp47_truncation_audit.py}) and all 533 "
        "of the refit (\\path{exp83_label_completeness_533.py}, checked after the results)",
    )
    table = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "exp83_label_completeness_533.py" in table
