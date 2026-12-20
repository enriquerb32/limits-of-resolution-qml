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
    for label in ("fig:inference_map", "fig:calibration", "fig:external_coverage", "fig:eupp"):
        assert "treats test cases as independent" in caps[label], label
    # 2026-12-14 (option B): the forest plot of every precipitation family moved to the supplement, caption unchanged
    forest = SUPP_ONLY_TEXT.split("\\label{fig:paired_ci}")[0].rsplit("\\caption{", 1)[1]
    assert "treats test cases as independent" in forest
    planning = SUPP_ONLY_TEXT.split("\\label{fig:power_planning}")[0].rsplit("\\caption{", 1)[
        1
    ]  # in S since 2026-12-18
    for caption in (caps["fig:clusters_rows"], planning):
        assert "minimum detectable difference (MDE)" in caption
    assert "markers distinguish the numbers of clusters $K$" in caps["fig:clusters_rows"]
    assert "Line styles distinguish the within-cluster correlations $\\rho$" in planning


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
        # 2026-12-16 review: seeds do not bring diminishing returns, they cannot remove the shared test error
        "When cluster effects persist, added rows bring diminishing returns, added seeds cannot remove the "
        "shared test-sampling error, and only added clusters lower the floor set by variation between clusters."
        in abstract
    )
    assert "not more rows, keep improving resolution" not in MAIN_TEXT  # the categorical repeat left Sec. 4
    assert "Validation of the inferential items (1--4 and 10) against known ground truth" in MAIN_TEXT
    assert "If no plausible grouping reaches 93\\,\\%, no verdict from that procedure is confirmatory." in MAIN_TEXT
    assert "The supplement defines the estimand formally and extends the construction" in MAIN_TEXT
    caption = SUPP_ONLY_TEXT.split("\\label{fig:power_planning}")[0].rsplit("\\caption{", 1)[1]
    assert (
        "panels (b, c) give the MDE of one metric before Holm, which is not the power of the full decision" in caption
    )
    assert "not blinded to the previously published aggregate verification results" in MAIN_TEXT


def test_two_major_revision_reviews() -> None:
    """2026-12-14, two simulated 'major revision' reviews: item 3 applied to both cases, prospective calibration,
    the validated scope, the seed interval's coverage and Table 4 split by what each variant changes."""
    for claim in (
        "asks for 93\\,\\% coverage under any plausible dependence",
        "whereas four-week blocks cover 0.933--0.942",
        "no tested grouping reaches the 93\\,\\% coverage of item 3",
        # 2026-12-18: the equivalence is weakly informative near an AUC of 0.98 (as S says), not a sign of irrelevance
        "F1, F4 and F5 are also equivalent within $\\pm0.01$ AUC, but here that margin is a third to a half of the "
        "remaining error, so the equivalence says little: the better method removes 11--25\\,\\% of the "
        "positive--negative pairs that the worse one misorders",
        # 2026-12-18: the first-order approximations of the AUC are named in the main text, not only in S
        "For the AUC, the influence values and the factor $1-n_u/N$ are also first-order approximations, exact only "
        "for mean losses such as the Brier score.",
        "with base rates and dependence taken from training, validation or historical data, not from the test labels",
        # 2026-12-18: the rule of thumb is not a guarantee and holds only for the simulated dependence
        "The 93\\,\\% is a rule of thumb, not a guarantee, and holds only for the simulated dependence; report the "
        "number of simulated test sets.",
        "here they\n#    come from the test labels, so this run is a diagnostic",
        "which covered at 0.950--0.964 in simulations with 15 seeds and independent years",
        "needs no further correction for the two metrics",
        "because they depend only on the cluster sizes",
        "including months that are not cases",
        "Coverage was simulated for the AUC only",
        # 2026-12-15, in plainer words: the regime where nothing that clusters by single years is calibrated
        # 2026-12-18: shorter abstract, same scope (single-year clustering)
        # 2026-12-20: merged with the bootstrap sentence (shorter abstract), same scope
        "with correlated years that affected stations differently, no interval clustering by year reached 95\\,\\% "
        "(CR2: 88--91\\,\\%).",
        "makes such differences look more certain than they are",
        "according to their documentation none simulates",
        "\\section{Validation of the AUC Inference}",
        "developed at \\url{https://github.com/enriquerb32/benchres}",
        "The author accepted or rejected each proposed analysis",
    ):
        assert claim in MAIN_TEXT, claim
    # 2026-12-17 review: the EUPPBench sensitivity table, with its column groups, moved to S9
    assert "\\multicolumn{2}{c}{\\textit{Score: changes the estimand}}" in SUPP_ONLY_TEXT
    # 2026-12-16 review: the detail of the joint test moved to S
    assert (
        "The rule therefore needs no further correction for the two metrics, whatever their dependence."
        in SUPP_ONLY_TEXT
    )
    assert "at or slightly above" not in MAIN_TEXT and "Secondary analyses agree" not in MAIN_TEXT
    assert "\\Delta_W" in SUPP_ONLY_TEXT and "fixed in the population, random only through the sample" in SUPP_ONLY_TEXT
    assert "]{johnson2019seas5}" in SUPP_ONLY_TEXT and "johnson2019seas5" not in MAIN_TEXT


def test_conclusions_answer_the_title() -> None:
    conclusions = MAIN_TEXT.split("\\label{sec:conclusions}")[1]
    first = conclusions.split("% ============================================================\n\n")[1].split(". ")[0]
    assert first.startswith("A benchmark with grouped test cases can tell two models apart only when")
