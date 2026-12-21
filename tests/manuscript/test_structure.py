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
    # 2026-12-17 review: the sensitivity table went back to S9 (it read as over-engineering in Sec. 5); the main
    # text lists the variants in words and points to the table once
    label = "tab:eupp_sens"
    assert f"\\label{{{label}}}" in SUPP_ONLY_TEXT and f"\\label{{{label}}}" not in MAIN_TEXT, label
    assert (
        "keeps its verdict in every variant that changes one choice of the plan: two other ranking scores applied "
        "to both methods, daily, two- and four-week clusters, and the full year instead of the cold seasons "
        "(\\Cref{S-tab:eupp_sens})"
    ) in MAIN_TEXT
    assert "M-tab:eupp_sens" not in SUPP_ONLY_TEXT


def test_precipitation_case_without_the_qml_apparatus() -> None:
    """2026-12-14, option B of the cut (seventh review round): the precipitation case keeps data, seeds, resolution
    and climatology; the interface controls, Fourier emulation, planted signals and the forest plot are in S, and the
    circuit's contribution is one bold-led paragraph of Sec. 6.4."""
    assert "\\label{fig:paired_ci}" in SUPP_ONLY_TEXT and "\\label{fig:paired_ci}" not in MAIN_TEXT
    assert "in either direction (\\Cref{fig:paired_ci})" in SUPP_ONLY_TEXT and "M-fig:paired_ci" not in SUPP_ONLY_TEXT
    assert "\\subsection{Contribution of the Circuit}" not in MAIN_TEXT
    assert "\\textbf{Nor is the circuit resolved against its interface controls.}" in MAIN_TEXT
    # 2026-12-21 review: one sentence keeps the failed positive control visible in the main text
    assert "(\\Cref{S-fig:paired_ci,S-sec:planted})" in MAIN_TEXT
    assert MAIN_TEXT.count("labels planted") == 1
    for gone in (
        "positive control",
        "Fourier expansion",
        "\\texttt{Fourier-1} to",
        "reusable template",
        "climate modeling",
        "random-Fourier-feature",
    ):
        assert gone not in BODY, gone
    for key in ("bowles2024", "landman2023", "wang2021noise", "schwabe2025op", "sun2014"):
        assert key not in MAIN_TEXT, key
    arch = SUPP_ONLY_TEXT.split("\\label{app:architectures}")[1].split("\\label{app:emulation}")[0]
    assert "The eight \\emph{interface controls} therefore keep everything in \\texttt{LSTM+QNN}" in arch
    assert "random-Fourier-feature surrogates can serve as interface controls \\citep{landman2023}" in arch


def test_package_scope_in_main_and_checks_in_the_supplement() -> None:
    """2026-12-14, option C: Sec. 2.1 states what the package takes, gives and does not handle; the implementation
    checks moved to S (app:package), with one sentence in the main text."""
    software = MAIN_TEXT.split("\\label{sec:software}")[1].split("\\label{sec:related}")[0]
    # 2026-12-15: the scope paragraph split into inputs/outputs and assumptions
    assert (
        "\\textbf{Inputs and outputs.} The package takes a binary label and a cluster for every test case" in software
    )
    assert "\\textbf{Scope.}" not in software
    assert "It does not handle case weights, more than two classes or missing predictions." in software
    assert "\\textbf{Assumptions.} The package assumes a fixed training set" in software
    # the seed-aware intervals do not stand in for training-set variation
    assert "the intervals that include seed variance add only the variation across seeds" in software
    assert "a single grouping whose clusters are independent of one another" in software
    # 2026-12-17 review: the CI matrix (.github/workflows/ci.yml: Ubuntu and Windows, --cov-fail-under=100) is named
    assert (
        "Unit tests cover all library code and run on Linux and Windows on every change to the main branch; "
        "\\Cref{S-app:package} lists the other implementation checks"
    ) in software
    assert "\\textbf{Implementation checks.}" not in MAIN_TEXT and "\\begin{itemize}" not in software
    # Box 2 takes its base rates from the test labels, which item 3 forbids, so the run is not the check of item 3
    assert "with base rates from the test labels, this is a diagnostic, not the check of item 3" in software
    assert "which checks item 3" not in MAIN_TEXT
    # 2026-12-18 cuts: the comparison table moved to S (app:package); Sec. 2.2 points to it
    caption = SUPP_ONLY_TEXT.split("\\label{tab:software}")[0].rsplit("\\caption{", 1)[1]
    assert (
        "the table is not a complete feature comparison" in caption
        and "Power/MDE: power, sample size or MDE" in caption
    )
    assert "\\twoline{\\textbf{Power/}}{\\textbf{MDE}}" in SUPP_ONLY_TEXT and "\\label{tab:software}" not in MAIN_TEXT
    assert "(\\Cref{S-tab:software} compares them with pROC, statsmodels and clubSandwich)" in MAIN_TEXT
    for key in ("robin2011", "fastauc", "seabold2010", "newson2010", "mrmcaov2025", "miller2024", "pustejovsky2018"):
        assert f"]{{{key}}}" in SUPP_ONLY_TEXT.split("\\begin{thebibliography}")[1], key
    for key in ("robin2011", "fastauc", "seabold2010"):
        assert key not in MAIN_TEXT, key
    package = SUPP_ONLY_TEXT.split("\\label{app:package}")[1].split("\\section{")[0]
    for part in (
        "\\textbf{Outputs.}",
        "\\textbf{Inputs.}",
        "\\textbf{Implementation checks.}",
        "Tied scores count one half",
        "no argument for case weights",
    ):
        assert part in package, part
