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
        "estimate also counts the pairs within a cluster, about one in $K$" in SUPP_ONLY_TEXT
    )
    assert "pairs within a cluster, about one in $K$" not in MAIN_TEXT
    # the pointer for correlated years goes where they are treated (it pointed to Sec. 3.2, which does not)
    assert "correlation between consecutive years weakens (\\Cref{sec:simulation,sec:limitations})" in MAIN_TEXT
    # the simulated truths refer to new independent clusters: analytic, or 300 copies tiled as distinct years
    assert C48["rows"] and all("delta_true" in r for r in C48["rows"])


def test_novelty_does_not_claim_the_estimator() -> None:
    assert "none combines a bias-reduced variance with small-sample degrees of freedom" not in MAIN_TEXT
    assert "correcting clustered AUC comparisons for few clusters" not in MAIN_TEXT
    assert "\\texttt{somersd} a cluster jackknife with a $t$ reference" in MAIN_TEXT
    assert "a two-metric decision rule with an intersection--union test, all in Python" in MAIN_TEXT


def test_multiplicity_rule_dates_and_overlapping_families() -> None:
    assert "so \\texttt{Linear-4D} enters two families" in MAIN_TEXT
    # Zenodo record 24729004 (the EUPPBench plan) was created on 2026-12-01; exp80 ran once, after it
    assert (
        "for consistency with EUPPBench, whose plan fixed it before any of its labels were read (1 December 2026)"
        in MAIN_TEXT
    )
    assert "gives the same verdicts" in MAIN_TEXT
    assert "under that rule, the confirmatory one here, no comparison is resolved" in MAIN_TEXT


def test_failing_regime_coverage_of_cr2() -> None:
    sc = {s["name"]: s for s in C48["scenarios"]}
    rows = [r for r in C48["rows"] if sc[r["scenario"]]["phi"] > 0 and "station" in r["scenario"]]
    cov = [r["coverage"]["cr2_bm"] for r in rows]
    assert (round(min(cov), 2), round(max(cov), 2)) == (0.88, 0.91)
    assert "no procedure that clusters by single years is calibrated: CR2 covers at only 0.88--0.91" in MAIN_TEXT


def test_protocol_thresholds() -> None:
    # item 3: 93 % lies below the Monte Carlo band of a nominal 95 % with 600 to 1,000 simulated test sets
    for reps in (600, 1000):
        assert 0.93 < 0.95 - 1.96 * math.sqrt(0.95 * 0.05 / reps) < 0.94
    # 2026-12-14 review: coarser clusters are not a validated remedy, so the verdicts are exploratory first
    assert (
        "(below the Monte Carlo band of 600--1{,}000 simulated test sets), treat the verdicts as exploratory and "
        "repeat them with coarser clusters" in MAIN_TEXT
    )
    # item 1: the threshold is the ratio_q05 that benchres.calibrate_design returns
    from benchres.calibration import CalibrationRow

    assert "ratio_q05" in CalibrationRow.__dataclass_fields__
    assert "When the ratio is above 1, $N/\\text{ratio}^2$ is the effective sample size." in MAIN_TEXT
    assert "by a central limit theorem over clusters, which holds only roughly with few, unequal clusters" in MAIN_TEXT
