"""Post hoc decomposition of the a priori MDE of the external benchmark (exp72): printed numbers follow the archive."""

from __future__ import annotations

import re

from _archive import SUPP, SUPP_TEXT, in_text, load
from _latex import numbers, table_rows

R = load("local_exp72_mde_unequal_clusters.json")
SHORT = {"C1": "RF - LR", "C2": "XGB - RF", "C3": "MLP - RF"}


def _body(label: str) -> list[tuple[str, list[str]]]:
    """(first cell, other cells) of every body line, keeping lines whose first cell repeats."""
    text = SUPP.read_text(encoding="utf-8")
    pos = text.index(f"\\label{{{label}}}")
    lines = text[text.index("\\midrule", pos) : text.index("\\bottomrule", pos)].splitlines()
    out = []
    for line in lines:
        if "&" in line:
            cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
            out.append((cells[0], cells[1:]))
    return out


def test_table() -> None:
    assert table_rows(SUPP, "tab:mde_decomp")  # the table exists
    body = _body("tab:mde_decomp")
    assert len(body) == len(R["rows"]) == 9
    for (sc, cells), r in zip(body, R["rows"], strict=True):
        assert sc == r["scenario"] and cells[0].replace("$-$", "-").strip() == SHORT[r["contrast"]]
        printed = [n for c in cells[1:] for n in numbers(c)]
        expected = [r["icc"], r["icc_implied"], r["ratio_hm_to_delong"], r["ratio_recorded"], r["ratio_unequal"]]
        assert len(printed) == len(expected), sc
        for p, e in zip(printed, expected, strict=True):
            assert p.matches(e), (sc, r["contrast"], p.value, e)


def test_text_ranges() -> None:
    pos = [r for r in R["rows"] if r["icc"] > 0]
    gain = [r["unequal"] / r["recorded"] for r in pos]
    assert (round(min(gain) - 1, 2), round(max(gain) - 1, 2)) == (0.06, 0.16)
    lo, hi = R["ratio_unequal_positive_icc"]
    assert (round(lo, 2), round(hi, 2)) == (0.65, 1.01)
    assert sum(r["icc_implied"] > r["icc"] for r in R["rows"]) == 7
    assert round(R["sizes"]["cv2"], 2) == 0.26 and R["sizes"]["mean"] == 30.0
    in_text(
        SUPP_TEXT,
        "the a priori MDE rises by 6--16\\,\\% wherever $\\rho>0$, and the ratio to the empirical MDE "
        "becomes 0.65--1.01",
        "in 7 of the 9 cases",
    )
    in_text(SUPP_TEXT, "$\\mathrm{CV}^2=0.26$", "implies $\\rho$ of 0.016--0.198")
    imp = [r["icc_implied"] for r in R["rows"]]
    assert (round(min(imp), 3), round(max(imp), 3)) == (0.016, 0.198)
