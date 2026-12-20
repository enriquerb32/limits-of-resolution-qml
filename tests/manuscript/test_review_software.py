"""Software review (2026-12-12): characterization of applied studies, questions and situations, power of the rule
and planning figure (exp97), restarts, tuning caveat and the minor points."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, ROOT, SUPP_ONLY_TEXT, SUPP_TEXT, load

E97 = load("local_exp97_power_planning.json")
BODY = MAIN_TEXT.split("\\begin{thebibliography}")[0]


def test_applied_studies_described_neutrally() -> None:
    # checked article by article on 2026-12-12: Pastori et al. show the spread of 20 training runs, Fellner et al.
    # rank by the median of 10 runs with MAD error bars, Marchisio et al. and da Silva et al. report one value per
    # model; none gives an interval or a test for the difference between two models
    assert "rank models by medians across training runs without a test" not in MAIN_TEXT
    assert "acute in emerging applications" not in MAIN_TEXT
    assert (
        "These studies report each model's score as one value or as a spread over training runs, without an interval "
        "for the difference between two models \\citep{pastori2026,dasilva2026,marchisio2026,fellner2026}" in MAIN_TEXT
    )


def test_questions_and_situations_table() -> None:
    # 2026-12-14 review: the table moved to the supplement, with its references
    tab = SUPP_ONLY_TEXT.split("\\label{tab:questions}")[1].split("\\end{table}")[0]
    for key in ("nadeau2003", "dietterich1998", "hornung2026", "demsar2006", "benavoli2017", "agarwal2021"):
        assert key in tab, key
        assert f"]{{{key}}}" in SUPP_ONLY_TEXT.split("\\begin{thebibliography}")[1], key
    for situation in (
        "One training run per model",
        "Several seeds per model",
        "Cross-validation instead of a fixed",
        "The test set also chose the model",
    ):
        assert situation in tab, situation
    assert "\\label{tab:questions}" not in MAIN_TEXT
    assert "\\Cref{S-tab:questions} places it among familiar ML tests and situations." in MAIN_TEXT


def test_power_of_the_rule_and_planning_figure() -> None:
    p = E97["power"]
    assert E97["config"]["reps"] == 2000 and E97["config"]["auc"] == 0.66
    assert len({r["scenario"] for r in p}) == 4 and all(r["reps"] == 2000 for r in p)
    at = {d: [r["rule"] for r in p if r["delta"] == d] for d in (0.0, 0.02, 0.06)}
    assert max(at[0.0]) <= 0.05  # the rule's false-positive rate stays at or below the nominal level
    assert (round(100 * min(at[0.06])), round(100 * max(at[0.06]))) == (85, 97)
    # 2026-12-18 cuts: the figure (power of the rule and planning grid) moved to S (app:resolution);
    # 2026-12-19 review: the pointer to Sec. 7.2 was wrong (the number is in that S figure) and is dropped
    assert "A difference of 0.06 is resolved in 85--97\\,\\%$^\\dagger$." in MAIN_TEXT
    assert "(\\Cref{sec:design_implications})$^\\dagger$" not in MAIN_TEXT
    assert "\\label{fig:power_planning}" not in MAIN_TEXT and "\\label{fig:power_planning}" in SUPP_ONLY_TEXT
    # the 0.02 point agrees, within Monte Carlo error, with the 11--20 % of the main calibration
    assert min(at[0.02]) >= 0.11 - 0.02 and max(at[0.02]) <= 0.20 + 0.02
    assert (ROOT / "paper" / "figs" / "fig_power_planning.pdf").exists()
    # the planning panels agree with the worked example, now in S (m = 30, rho = 0.05, K = 20: about 0.08)
    g = {(x["m"], x["rho"], x["K"]): x["mde"] for x in E97["planning"]}
    assert g[(12, 0.05, 19)] > 0.08 > g[(48, 0.05, 19)] - 0.01
    assert "\\Cref{fig:power_planning}b--c plots it against $K$" in SUPP_ONLY_TEXT
    assert "works through an example with 20 hospitals" in MAIN_TEXT.split("\\label{sec:design_implications}")[1]


def test_restarts() -> None:
    s = E97["summary"]
    assert s["restart_models"] == 15 and round(s["restart_ratio_median"], 2) == 0.71
    assert [round(x, 2) for x in s["restart_ratio_range"]] == [0.44, 1.32]
    assert "this cuts the spread across seeds to a median 0.71 of a single start's$^\\dagger$" in SUPP_ONLY_TEXT
    assert (
        "is a median 0.71 (0.44--1.32 over the 15 models) of the spread when each seed keeps its first start"
        in SUPP_ONLY_TEXT
    )
    dev = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "Power of the decision rule on the 533-case design" in dev and "with and without the three starts" in dev
    assert "exp97_power_planning.py" in SUPP_TEXT.split("\\label{tab:scripts}")[1]


def test_tuning_caveat_and_minor_points() -> None:
    assert "most neural settings at an end of the epoch range, under-tuning cannot be excluded" in MAIN_TEXT
    assert "runs in under a minute on a desktop computer" in MAIN_TEXT
    # 2026-12-14 (option C): the implementation checks moved to the supplement (app:package)
    checks = SUPP_ONLY_TEXT.split("\\textbf{Implementation checks.}")[1].split("\n")[0]
    assert checks.index("clubSandwich") < checks.index("Unit tests cover 100")
    assert "pROC \\citep{robin2011} & AUC (DeLong and bootstrap tests)" in SUPP_ONLY_TEXT  # table moved 2026-12-18
    # Sec. 6.1 shortened: climates and the predictor list are in the supplement
    assert "Köppen" not in BODY and "chazarra2022" not in MAIN_TEXT and "chazarra2022" in SUPP_ONLY_TEXT
    assert "17 physical indicators" in SUPP_ONLY_TEXT and "Köppen" in SUPP_ONLY_TEXT
    assert re.search(r"The 35 predictors, from the 12 preceding months, the calendar month and the station", MAIN_TEXT)
