"""Structure (2026-12-12 review): few pointers to the supplement, and the evidence for each central claim in the
main text itself (the forest plot of every family and the EUPPBench sensitivity table moved from S to the main text)."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT

BODY = MAIN_TEXT.split("\\section*{Author Contributions}")[0]
FLOAT = re.compile(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", re.S)
S_REF = re.compile(r"\\[Cc]ref\{[^}]*S-[^}]*\}")


def _by_subsection(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    parts = re.split(r"\\(?:sub)?section\{([^}]*)\}", text)
    out["Introduction and abstract"] = len(S_REF.findall(parts[0]))
    for title, chunk in zip(parts[1::2], parts[2::2], strict=True):
        out[title] = out.get(title, 0) + len(S_REF.findall(chunk))
    return out


def test_few_pointers_to_the_supplement() -> None:
    text = FLOAT.sub("", BODY)
    floats = "".join(m.group(0) for m in FLOAT.finditer(BODY))
    per = _by_subsection(text)
    # at most one pointer per subsection, two where a subsection makes two separate claims (was 75 in all);
    # 2026-12-12 statistics review: +2 (the table of checks in Sec. 3.3, the yearly autocorrelation in Sec. 7.3)
    assert sum(per.values()) <= 24, per
    assert max(per.values()) <= 2, per
    assert len(S_REF.findall(floats)) <= 6


def test_central_evidence_in_the_main_text() -> None:
    for label in ("fig:paired_ci", "tab:eupp_sens"):
        assert f"\\label{{{label}}}" in MAIN_TEXT and f"\\label{{{label}}}" not in SUPP_ONLY_TEXT, label
    # the circuit claim and the 'every sensitivity variant' claim of the abstract point to main-text floats
    assert "in either direction (\\Cref{fig:paired_ci})" in MAIN_TEXT
    assert "keeps its verdict in every variant (\\Cref{tab:eupp_sens})" in MAIN_TEXT
    assert "\\Cref{M-fig:paired_ci}" in SUPP_ONLY_TEXT and "\\Cref{M-tab:eupp_sens}" in SUPP_ONLY_TEXT
