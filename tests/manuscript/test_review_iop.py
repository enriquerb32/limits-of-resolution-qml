"""IOP guides and Angrist & Pischke ch. 8 (2026-12-14): submission format, accessible captions and the econometric
references behind CR2, the sign-flip check, the DeLong floor and the design effect."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT

BACK = MAIN_TEXT.split("\\section*{Author Contributions}")[1].split("\\begin{thebibliography}")[0]
BIB = MAIN_TEXT.split("\\begin{thebibliography}")[1]


def test_submission_format() -> None:
    assert MAIN_TEXT.startswith("\\documentclass[12pt") and "\\linenumbers" not in MAIN_TEXT
    # IOP: a separate AI disclosure statement inside the Acknowledgements, naming the tool and its version
    ack = BACK.split("\\section*{Acknowledgments}")[1].split("\\section*{Data availability}")[0]
    assert "\\textbf{AI disclosure statement.}" in ack and "Claude Opus 5.5 (Anthropic)" in ack
    assert "No data value, reported number or figure was generated or edited by a language model." in ack
    # IOP standard data policy: a 'Data availability' section after the acknowledgements, with the standard wording
    data = BACK.split("\\section*{Data availability}")[1]
    assert BACK.index("\\section*{Acknowledgments}") < BACK.index("\\section*{Data availability}")
    assert data.lstrip().startswith(
        "\\label{sec:data_availability}\nThe data that support the findings of this study "
        "are openly available at the following URL/DOI:"
    )
    assert "Data and Code Availability" not in MAIN_TEXT
    keywords = MAIN_TEXT.split("\\textbf{Keywords:}")[1].split("\n")[0]
    for k in ("Model Comparison", "AUC", "Cluster-Robust Inference", "Minimum Detectable Effect"):
        assert k in keywords, k


def test_captions_explain_their_abbreviations() -> None:
    caps = {m.group(1): m.group(0) for m in re.finditer(r"\\caption\{.*?\\label\{(fig:[^}]*)\}", MAIN_TEXT, re.S)}
    for label in ("fig:inference_map", "fig:calibration", "fig:external_coverage", "fig:eupp", "fig:paired_ci"):
        assert "treats test cases as independent" in caps[label], label
    for label in ("fig:clusters_rows", "fig:power_planning"):
        assert "minimum detectable difference (MDE)" in caps[label], label
    assert "markers distinguish the numbers of clusters $K$" in caps["fig:clusters_rows"]
    assert "Line styles distinguish the within-cluster correlations $\\rho$" in caps["fig:power_planning"]


def test_econometric_references() -> None:
    for key in ("angrist2009", "moulton1986", "donald2007", "bertrand2004"):
        assert f"]{{{key}}}" in BIB, key
    assert "\\citep{angrist2009,imbens2016,pustejovsky2018}" in MAIN_TEXT  # CR2 (BRL) with few clusters
    assert "serves as a check$^\\dagger$, as advised for few clusters \\citep{angrist2009}" in MAIN_TEXT  # sign flip
    assert "the Moulton factor of econometrics \\citep{moulton1986,eldridge2006,angrist2009}" in MAIN_TEXT
    assert "\\citep{kunsch1989,wilks1997,bertrand2004}" in MAIN_TEXT
    # S: the DeLong floor is Angrist & Pischke's rule of thumb (max of conventional and robust standard errors)
    assert "The floor is the rule of thumb of \\citet[Sec.~8.1]{angrist2009}" in SUPP_ONLY_TEXT
    assert "]{angrist2009}" in SUPP_ONLY_TEXT.split("\\begin{thebibliography}")[1]


def test_validity_and_weights_after_angrist_pischke_ch4() -> None:
    """Ch. 4 (IV): internal against external validity, and whom a weighted estimand represents."""
    assert (
        "The verdicts are internally valid for new clusters drawn like the test clusters; their external validity for "
        "real future years, new stations, other training sets or another hyperparameter search is not established."
        in MAIN_TEXT
    )
    # 53 % and 42 % of the n_pos n_neg weight (S, station table paragraph)
    assert "Barcelona and Alicante carry 53\\,\\% and 42\\,\\% of the weight" in SUPP_ONLY_TEXT
    assert "it mostly reflects Barcelona and Alicante (95\\,\\% of the weight)" in MAIN_TEXT


def test_supplement_follows_the_same_recommendations() -> None:
    assert SUPP_ONLY_TEXT.startswith("\\documentclass[12pt") and "linenumbers" not in SUPP_ONLY_TEXT
    # one vocabulary with the main text: before/after Holm, the floor as a check, the 6.3 title for the noise budget
    assert "individually or after correction" not in SUPP_ONLY_TEXT and "Item~1 of the protocol" not in SUPP_ONLY_TEXT
    assert "Resolves a difference, before or after Holm" in SUPP_ONLY_TEXT
    assert "\\caption{Seed variance and test-sampling error, the noise budget" in SUPP_ONLY_TEXT
    # Angrist & Pischke ch. 8 where S develops the inference, and ch. 4 (validity, weights)
    for claim in (
        "CR2 is the bias-reduced linearization of \\citet{bell2002}, the clustered analogue of the HC2 correction",
        "Its square root is the Moulton factor of econometrics \\citep{moulton1986,angrist2009}",
        "which brings back the bias of few clusters \\citep[Sec.~8.2.2]{angrist2009}",
        "Verdicts are therefore internally valid for that population of clusters",
        "The within-station verdicts therefore mostly describe those two stations",
    ):
        assert claim in SUPP_ONLY_TEXT, claim
    bib = SUPP_ONLY_TEXT.split("\\begin{thebibliography}")[1]
    for key in ("bell2002", "bertrand2004", "donald2007", "moulton1986", "angrist2009"):
        assert f"]{{{key}}}" in bib, key


def test_last_review_before_submission() -> None:
    """2026-12-14: claims scoped to what was validated, and the MDE kept apart from the power of the decision."""
    abstract = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    assert (
        "When cluster effects persist, additional rows and seeds bring diminishing returns, and only additional "
        "clusters keep improving resolution." in abstract
    )
    assert "not more rows, keep improving resolution" not in MAIN_TEXT  # the categorical repeat left Sec. 4
    assert "Validation of the inferential items (1--4 and 10) against known ground truth" in MAIN_TEXT
    assert "If no plausible grouping reaches 93\\,\\%, no verdict from that procedure is confirmatory." in MAIN_TEXT
    assert "The supplement defines the estimand formally and extends the construction" in MAIN_TEXT
    caption = MAIN_TEXT.split("\\label{fig:power_planning}")[0].rsplit("\\caption{", 1)[1]
    assert (
        "panels (b, c) give the MDE of one metric before Holm, which is not the power of the full decision" in caption
    )
    assert "not blinded to the previously published aggregate verification results" in MAIN_TEXT


def test_two_major_revision_reviews() -> None:
    """2026-12-14, two simulated 'major revision' reviews: item 3 applied to both cases, prospective calibration,
    the validated scope, the seed interval's coverage and Table 4 split by what each variant changes."""
    for claim in (
        "Under item 3 these checks change no verdict: with four-week blocks, which cover at 0.933--0.942",
        "Under item 3 its verdicts are also exploratory",
        "F1, F4 and F5 are thus resolved yet equivalent within $\\pm0.01$ AUC",
        "with base rates and dependence taken from training, validation or historical data, not from the test labels",
        "The 93\\,\\% is a rule of thumb; report the number of simulated test sets.",
        "here they\n#    come from the test labels, so this run is a diagnostic",
        "which covered at 0.950--0.964 in simulations with 15 seeds and independent years",
        "needs no further correction for the two metrics, whatever their dependence",
        "because they depend only on the cluster sizes",
        "including months that are not cases",
        "Coverage was simulated for the AUC only",
        "Other cluster-robust intervals came close; none that clusters by single years was calibrated",
        "according to their documentation none simulates",
        "\\section{Validation of the AUC Inference}",
        "\\multicolumn{2}{c}{\\textit{Score: changes the estimand}}",
        "developed at \\url{https://github.com/enriquerb32/benchres}",
        "The author accepted or rejected each proposed analysis",
    ):
        assert claim in MAIN_TEXT, claim
    assert "at or slightly above" not in MAIN_TEXT and "Secondary analyses agree" not in MAIN_TEXT
    assert "\\Delta_W" in SUPP_ONLY_TEXT and "fixed in the population, random only through the sample" in SUPP_ONLY_TEXT
    assert "]{johnson2019seas5}" in SUPP_ONLY_TEXT and "johnson2019seas5" not in MAIN_TEXT


def test_conclusions_answer_the_title() -> None:
    conclusions = MAIN_TEXT.split("\\label{sec:conclusions}")[1]
    first = conclusions.split("% ============================================================\n\n")[1].split(". ")[0]
    assert first.startswith("A benchmark with grouped test cases can tell two models apart only when")
