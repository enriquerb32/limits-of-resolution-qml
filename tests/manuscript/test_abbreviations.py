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
        "Minimum detectable difference} (MDE)",
    ):
        assert spelled in MAIN_TEXT, spelled


def test_f1_the_metric_is_called_f1_score() -> None:
    assert "accuracy or the F1 score" in MAIN_TEXT and "accuracy and the F1 score" in MAIN_TEXT
    assert (
        "Accuracy, F1 score and other confusion-matrix metrics" in SUPP_ONLY_TEXT
    )  # tab:software, in S since 2026-12-18
    assert "(TOST)" not in MAIN_TEXT and "in NLP" not in MAIN_TEXT


def test_box1_says_what_resolved_means() -> None:
    box = MAIN_TEXT.split("\\label{box:terms}")[1].split("\\end{figure}")[0]
    # 2026-12-15: the user kept the longer Box 1 of a pasted draft, minus what was wrong
    assert (
        "``Resolved'' means that the test set provides statistical evidence of a difference; it does not mean that the "
        "difference is large or practically important." in box
    )
    assert "A claim of practical equivalence requires a separate equivalence test." in box
    assert "a two-sided 5\\,\\% test would detect with 80\\,\\% probability" in box  # mde_t uses t_{1-alpha/2}
    # the draft said a ratio well below 1 "does not mean that clustering improves precision"; S says it can (a
    # steadier advantage), though more often it is a low draw of the cluster variance
    assert "does not mean that clustering improves precision" not in box
    assert "A ratio well below 1 can mean that contributions cancel within clusters" in box
    # 2026-12-16 reader questions: the ratio describes the test set, not the fit, and CR1 isolates grouping
    assert "CR1 omits the small-sample correction of CR2, so the ratio measures grouping alone" in box
    assert "It describes the test set, not how well the models fit, and does not enter the decision" in box
    # Holm is explained step by step, and the full rule is stricter than the MDE
    assert "testing the smallest $p$-value against $0.05/m$" in box
    assert "is somewhat larger than the reported MDE" in box and "less powerful" not in box
    # the paper writes the ratio as \text{ratio} (Table 6), not r
    assert "$r=" not in box and "$N/r^2$" not in box
