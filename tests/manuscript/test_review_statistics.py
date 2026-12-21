"""Statistics review (2026-12-12): estimand, novelty, multiplicity dates and the minor points, checked against the
archives where they carry a number."""

from __future__ import annotations

import math

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load

C48 = load("local_exp48_primary_calibration.json")


def test_estimand_is_the_population_of_clusters() -> None:
    # 2026-12-13 (Cassuto readability pass): the main text keeps the population of clusters; the within-cluster pairs
    # (a bias of order 1/K) moved to the supplement's estimand of the pooled AUC
    assert "as one draw from all possible clusters" in MAIN_TEXT
    assert (
        "The estimand refers to an infinite population of clusters, and so to pairs from different clusters; the "
        "estimate also counts the pairs within a cluster, a fraction $\\sum_u|\\mathcal{P}_u||\\mathcal{N}_u|/(n_1n_0)$ of all "
        "pairs that is about $1/K$ only when clusters are of similar size" in SUPP_ONLY_TEXT
    )
    assert "pairs within a cluster, a fraction" not in MAIN_TEXT
    # the pointer for correlated years goes where they are treated (it pointed to Sec. 3.2, which does not)
    assert (
        "violates the assumption of independent clusters even when the climate is stable (\\Cref{sec:simulation,sec:limitations})"
        in MAIN_TEXT
    )
    # the simulated truths refer to new independent clusters: analytic, or 300 copies tiled as distinct years
    assert C48["rows"] and all("delta_true" in r for r in C48["rows"])


def test_novelty_does_not_claim_the_estimator() -> None:
    assert "none combines a bias-reduced variance with small-sample degrees of freedom" not in MAIN_TEXT
    assert "correcting clustered AUC comparisons for few clusters" not in MAIN_TEXT
    assert "\\texttt{somersd} a cluster jackknife with a $t$ reference" in MAIN_TEXT
    assert "a two-metric decision rule with an intersection--union test, all in Python" in MAIN_TEXT


def test_multiplicity_rule_dates_and_overlapping_families() -> None:
    assert "so \\texttt{Linear-4D} enters two families" in MAIN_TEXT
    # 2026-12-17 review: the EUPPBench date sentence left Sec. 6 (Sec. 5 says its plan preceded the labels)
    assert "for consistency with EUPPBench" not in MAIN_TEXT
    assert "gives the same verdicts" in MAIN_TEXT
    assert (
        "It applied Holm to each metric separately, and under that rule no comparison is resolved; the joint test "
        "of \\Cref{sec:multiplicity}, adopted after these results$^\\dagger$, gives the same verdicts."
    ) in MAIN_TEXT


def test_failing_regime_coverage_of_cr2() -> None:
    sc = {s["name"]: s for s in C48["scenarios"]}
    rows = [r for r in C48["rows"] if sc[r["scenario"]]["phi"] > 0 and "station" in r["scenario"]]
    cov = [r["coverage"]["cr2_bm"] for r in rows]
    assert (round(min(cov), 2), round(max(cov), 2)) == (0.88, 0.91)
    assert (
        "none of the evaluated procedures that cluster by single years was calibrated: CR2 covers at only 0.88--0.91"
        in MAIN_TEXT
    )


def test_protocol_thresholds() -> None:
    # item 3: 93 % lies below the Monte Carlo band of a nominal 95 % with 600 to 1,000 simulated test sets;
    # 2026-12-21 review: the paper calls it a chosen tolerance, not one derived from that band
    for reps in (600, 1000):
        assert 0.93 < 0.95 - 1.96 * math.sqrt(0.95 * 0.05 / reps) < 0.94
    # 2026-12-14 review: coarser clusters are not a validated remedy, so the verdicts are exploratory first
    assert (
        "contain the true difference, treat the verdicts as exploratory and "
        "assess coarser clusters, such as blocks of consecutive years, without assuming that blocking restores calibration"
        in MAIN_TEXT
    )
    # item 1: the threshold is the ratio_q05 that benchres.calibrate_design returns
    from benchres.calibration import CalibrationRow

    assert "ratio_q05" in CalibrationRow.__dataclass_fields__
    assert "when the ratio is above 1, $N/\\text{ratio}^2$ is the \\emph{effective sample size}" in MAIN_TEXT
    assert (
        "by a central limit theorem over independent clusters, which holds only roughly with few, unequal clusters"
        in MAIN_TEXT
    )


def test_protocol_table_and_workflow_precise() -> None:
    # 2026-12-15: eight corrections taken from a longer draft of Table 1 and Fig. 1, which was not adopted whole
    # CR2 answers another draw of clusters, under a fixed training set (as the Scope paragraph assumes)
    assert "What if other test clusters were drawn?" in MAIN_TEXT
    assert "What if other test cases were drawn?" not in MAIN_TEXT
    assert "drawn like the test clusters, with the training data held fixed" in MAIN_TEXT
    assert "Could the design detect a difference that matters?" in MAIN_TEXT
    # item 1: CR2 decides, the independent-case interval is only a reference (not "beside" it)
    assert "report the independent-case one only as a reference" in MAIN_TEXT
    assert "beside the independent-case one" not in MAIN_TEXT
    # item 4: the seed-aware interval must also exclude zero, as Sec. 2 says
    assert "also needs the interval that includes seed variation to exclude zero" in MAIN_TEXT
    assert "a pooled AUC can reward a model for recognizing the site" in MAIN_TEXT
    # the coverage simulations of Sec. 4 use AUC only; no Brier coverage is simulated
    assert "computes the numerical parts of items 1--4 and 10" in MAIN_TEXT
    assert "The AUC parts of items 1--4 and 10 are tested in" in MAIN_TEXT
    assert "whether item 10 needs a within-site AUC, are settled before the test labels are read" in MAIN_TEXT
