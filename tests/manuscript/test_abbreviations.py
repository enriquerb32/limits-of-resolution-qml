"""Abbreviations (2026-12-12 review): the abstract uses only AUC and CR2, tab:abbrev lists the others, and F1 the
metric is always 'F1 score' so that it is not confused with the EUPPBench comparison F1.

2026-12-14 review: tab:abbrev moved to the supplement, so the main text spells each abbreviation out where it first
appears; the abstract defines the AUC without the acronym ROC (IOP: no undefined acronyms in the abstract)."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT

ABSTRACT = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
TABLE = SUPP_ONLY_TEXT.split("\\label{tab:abbrev}")[1].split("\\end{table}")[0]
BODY = MAIN_TEXT.split("\\end{abstract}")[1].split("\\section*{Author Contributions}")[0]


def _acronyms(text: str) -> set[str]:
    text = re.sub(r"\\(cite[pt]?|citealp|Cref|cref|label|ref|href|url|path|texttt|safefig)\{[^}]*\}", " ", text)
    return set(re.findall(r"(?<![\\\w])([A-Z]{2,}[A-Z0-9]*)\b", text))


def test_abstract_uses_only_auc_and_cr2() -> None:
    assert _acronyms(ABSTRACT) == {"AUC", "CR2"}
    assert "area under the receiver operating characteristic curve (AUC)" in ABSTRACT
    assert "the EUPPBench postprocessing benchmark" in ABSTRACT


def test_table_lists_the_abbreviations_of_the_text() -> None:
    listed = _acronyms(TABLE)
    # names of datasets, packages and software, spelled out where they appear, and the verdict labels of Box 1
    names = {"MD", "ORCID", "CRAN", "SSC", "REFORMS", "ML", "II", "CV", "AI"}
    contrasts = {"F1", "F2", "F3", "F4", "F5", "S0", "S2", "T1"}
    missing = _acronyms(BODY) - listed - names - contrasts
    assert not missing, sorted(missing)
    for key in ("AUC &", "CR1, CR2 &", "MDE &", "iid &", "AR(1) &", "TOST &", "EMOS &", "ANET &", "RAW-LR &"):
        assert key in TABLE, key
    # 2026-12-13 (Cassuto pass): one name per concept, "comparison" for a pair of models compared
    assert "F1--F5 & The five declared comparisons (\\Cref{M-tab:eupp}); not the F1 score" in TABLE
    assert "\\label{tab:abbrev}" not in MAIN_TEXT
    assert "\\Cref{tab:abbrev} lists the abbreviations and symbols of the main text" in SUPP_ONLY_TEXT


def test_main_text_spells_out_abbreviations() -> None:
    for spelled in (
        "receiver operating characteristic (ROC) curve (AUC)",
        "random forest (RF; \\citealp{breiman2001})",
        "\\texttt{LSTM+QNN} (QNN: quantum neural network)",
        "first-order autoregressive, AR(1), dependence",
        "Minimum detectable difference} (MDE, often called minimum detectable effect)",
    ):
        assert spelled in MAIN_TEXT, spelled


def test_f1_the_metric_is_called_f1_score() -> None:
    assert "accuracy or the F1 score" in MAIN_TEXT and "accuracy and the F1 score" in MAIN_TEXT
    assert "Accuracy, F1 score and other confusion-matrix metrics" in MAIN_TEXT
    assert "(TOST)" not in MAIN_TEXT and "in NLP" not in MAIN_TEXT


def test_box1_says_what_resolved_means() -> None:
    box = MAIN_TEXT.split("\\label{box:terms}")[1].split("\\end{figure}")[0]
    assert (
        "This 5\\,\\% test is named for what it shows: that the test set can tell the models apart, not that the "
        "difference matters." in box
    )
