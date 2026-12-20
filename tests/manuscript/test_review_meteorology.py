"""Meteorology review (2026-12-13; exp98 and exp99 are not in any plan and were added after the results): skill within
a station and calendar month, the shape of the EUPPBench forecasts and each method's own distribution, the Brier score
beside the AUC, the earlier-pipeline label of the secondary analyses and the definitions the review asked for."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load

SM = load("local_exp98_station_month_auc.json")
SH = load("local_exp99_eupp_quantile_shape.json")
E80 = load("local_exp80_eupp_analysis.json")
BODY = MAIN_TEXT.split("\\section*{Author Contributions}")[0]


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_station_month_auc() -> None:
    m = SM["models"]
    assert len(m) == 6 and (SM["n_rows_used"], SM["strata_used"], SM["strata"]) == (486, 43, 48)
    auc = [v["auc_station_month"] for v in m.values()]
    assert (round(min(auc), 3), round(max(auc), 3)) == (0.449, 0.486) and max(auc) < 0.5
    p = [v["p_cr2"] for v in m.values()]
    assert (round(min(p), 3), round(max(p), 2)) == (0.065, 0.72)
    mde = [v["mde_cr2"] for v in m.values()]
    assert (round(min(mde), 3), round(max(mde), 3)) == (0.055, 0.116)
    assert not any(v["resolved_above"] or v["resolved_below"] for v in m.values())
    # 2026-12-19 review (MLST fit): Sec. 6.5 moved to S; the Sec. 6 opening keeps one sentence
    assert (
        "within a station and calendar month none shows resolved discrimination beyond the seasonal cycle "
        "(AUC 0.449--0.486$^\\dagger$; \\Cref{S-app:verdicts})"
    ) in BODY
    s = _flat(SUPP_ONLY_TEXT)
    assert "The six models score 0.449--0.486 (15-seed means; 43 of the 48 station and calendar-month strata" in s
    assert (
        "with 486 of the 533 test cases). None differs from the climatology: CR2 $p=0.065$--$0.72$, with MDEs of 0.055--0.116"
        in s
    )
    assert "With the refit predictions$^\\dagger$ it is 0.449--0.486" in s


def test_secondary_analyses_named_as_earlier_pipeline() -> None:
    ref = BODY.split("\\label{sec:reference}")[1].split("\\section{Discussion}")[0]
    # 2026-12-14 review: the earlier-pipeline references (SEAS5, second panel) left the main text; S8 sums them up
    assert "Analyses with the earlier pipeline" not in BODY and "SEAS5" not in BODY
    assert "null results of the precipitation benchmark hold against other references" in SUPP_ONLY_TEXT
    # 2026-12-14 review: convective episodes would explain an AUC near 0.5, not six estimates below it; the main text
    # now says the six share predictors, and the convective reason stays in S (Climatology and Brier score)
    assert "convective" not in ref and "romero1999" not in MAIN_TEXT and "nieto2005" not in MAIN_TEXT
    assert "These are not six independent results, because the models share inputs and test cases" in SUPP_ONLY_TEXT
    assert "a wet month here often depends on a few convective episodes \\citep{romero1999,nieto2005}" in SUPP_ONLY_TEXT
    # the second-panel MDE ratio (earlier pipeline) left the main text; it stays in S
    assert (
        "second panel of four stations, six of seven MDEs" not in BODY and "1.36--1.67 times larger" in SUPP_ONLY_TEXT
    )
    opening = BODY.split("\\label{sec:casestudy}")[1].split("\\subsection")[0]
    # 2026-12-17 review: plainer opening; the list of items it illustrates left
    assert "This case study shows the protocol at the limit of a small test set" in opening
    assert "none is resolved above a month$\\times$station climatology" in opening
    assert "It illustrates items 4, 5 and 7" not in opening


def test_shape_of_the_eupp_forecasts() -> None:
    meth = SH["methods"]
    same = sorted(k for k, v in meth.items() if v["same_shape_quantiles"])
    assert same == ["AR-EMOS", "DRN", "EMOS"]
    assert all(meth[k]["max_sd_z"] < 1e-5 for k in same)
    other = [meth[k]["max_sd_z"] for k in meth if k not in same]
    assert (round(min(other), 2), round(max(other), 2)) == (0.29, 1.34)
    assert meth["EMOS"]["max_gap_normal_levels"]["1..99 %"] < 2e-7
    assert all(meth[k]["max_gap_normal_levels"]["k/52"] < 2e-7 for k in ("DRN", "AR-EMOS"))
    # 2026-12-17 review: the EMOS/DRN detail is in S only
    assert "it orders the cases exactly as their own predictive distributions do" not in BODY
    assert "The plan fixed this score because the simpler share of the 51 values below 0\\,$^\\circ$C is 0" in BODY
    s = _flat(SUPP_ONLY_TEXT)
    assert (
        "varies across cases by less than $10^{-5}$ standard deviations and matches the normal quantile to within $2\\times10^{-7}$"
        in s
    )
    assert "the standardized values vary across cases by 0.29--1.34 standard deviations" in s


def test_own_distribution_variant() -> None:
    own = SH["own_distribution"]
    assert own["score_used"]["EMOS"] == own["score_used"]["DRN"] == "primary"
    assert all(own["score_used"][k] == "share" for k in ("MBM", "ANET", "RAW-LR"))
    f = own["family"]
    assert f["F1"]["resolved_after_holm"] and f["F2"]["resolved_after_holm"] and f["F2"]["sign"] < 0
    assert f["F3"]["verdict"] == "metric-dependent" and f["F4"]["verdict"] == "not resolved"
    assert f["F5"]["verdict"] == "resolved" and not f["F5"]["resolved_after_holm"]
    assert [round(f[k]["p_holm_joint"], 3) for k in ("F2", "F4", "F5")] == [0.023, 0.771, 0.125]
    # every change goes against the method scored by the share (RAW-LR, MBM, ANET)
    planned = E80["family"]
    against_share = {"F1": +1, "F2": -1, "F4": -1, "F5": -1}  # sign of the shift of the planned pooled difference
    for k, sgn in against_share.items():
        assert sgn * (f[k]["pooled"]["delta"] - planned[k]["pooled"]["delta"]) > 0, k
    s = _flat(SUPP_ONLY_TEXT)
    assert (
        "keeps F1 resolved after Holm, resolves F2 (MBM below EMOS; Holm $p=0.023$), leaves F3 metric-dependent, "
        "does not resolve F4 ($p=0.771$) and resolves F5 before Holm only ($p=0.125$)"
    ) in s
    assert "We report both variants here and do not add them to \\Cref{tab:eupp_sens}" in s


def test_brier_and_relative_size() -> None:
    b = E80["brier"]
    excl = sorted(k for k, v in b.items() if v["ci"][0] > 0 or v["ci"][1] < 0)
    assert excl == ["F1", "F3", "F4", "F5"] and round(b["F2"]["p"], 3) == 0.059 and round(b["F3"]["p"], 3) == 0.008
    auc = {k: v["pooled"] for k, v in E80["auc"].items()}
    bs = {k: v["brier_share"] for k, v in E80["auc"].items()}
    worse = {"F1": "RAW-LR", "F4": "EMOS", "F5": "DRN"}
    rel_auc = [abs(E80["family"][k]["pooled"]["delta"]) / (1 - auc[w]) for k, w in worse.items()]
    rel_brier = [abs(b[k]["delta"]) / bs[w] for k, w in worse.items()]
    assert (round(100 * min(rel_auc)), round(100 * max(rel_auc))) == (11, 25)
    assert (round(100 * min(rel_brier)), round(100 * max(rel_brier))) == (6, 25)
    s = _flat(SUPP_ONLY_TEXT)
    assert (
        "F1, F4 and F5 remove 11--25\\,\\% of the positive--negative pairs that the worse method misorders, and the better method's Brier score is 6--25\\,\\% lower"
        in s
    )
    assert "\\label{tab:eupp_brier}" not in SUPP_ONLY_TEXT
    assert "points the same way as the AUC (\\Cref{tab:eupp})" in BODY


def test_definitions_and_sources() -> None:
    # the term is defined at its first use in the main text
    definition = "Each \\emph{case}, a \\emph{station-month}, is one station in one target month"
    assert BODY.index("station-month") == BODY.index(definition) + len("Each \\emph{case}, a \\emph{")
    # the earlier analysis is disclosed once, with the origin of the threshold
    # 2026-12-17 review: shorter in main; what was wrong with the earlier analysis is in S (code versions)
    assert (
        "Its verdicts are exploratory: the deposited plan was written knowing an earlier analysis of the same test "
        "years, from which it kept the wet-month threshold $P_{60}$ (\\Cref{S-sec:code_versions})"
    ) in _flat(BODY)
    assert "$P_{60}$ is our choice, not an agency standard:" in BODY
    # 2026-12-14 (option B of the cut): the hybrids and controls are specified in S; main keeps the verdict of item 7
    assert (
        "This quantum transfer-learning hybrid trains only a small adapter, circuit and head on the frozen "
        "standalone LSTM." in SUPP_ONLY_TEXT
    )
    assert "Under item~7 we therefore claim no quantum contribution" in BODY
    eupp = _flat(BODY.split("\\label{sec:eupp}")[1].split("We deposited the plan")[0])
    assert eupp.lstrip("% =\n").startswith(
        "This case study, which trains no model, takes published forecasts whose "
        "differences may be resolvable and asks which of them would hold in new "
        "weeks at the same 120 stations; new stations are outside its scope."
    )
    assert "Stations are not clusters: the question concerns these 120 stations" in eupp
    assert "(air temperature 2\\,m above the ground below 0\\,$^\\circ$C)" in eupp
    s = _flat(SUPP_ONLY_TEXT)
    assert "we did not compare the precipitation series, from which the labels come" in s
    assert "Robustness to global noise" not in SUPP_ONLY_TEXT
    assert "\\textbf{One threshold for all stations.}" in SUPP_ONLY_TEXT
    assert "\\textbf{Why weeks, and not stations, are the clusters.}" in SUPP_ONLY_TEXT


def test_interpolated_members_remove_the_ties() -> None:
    """Second round (exp100): with the members interpolated, F4 and F5 recover; the reading was fixed in the script."""
    it = load("local_exp100_eupp_interpolated_members.json")
    f = it["family"]
    assert it["reading"] == "ties" and f["F4"]["resolved_after_holm"] and f["F5"]["resolved_after_holm"]
    assert [round(f[k]["p_holm_joint"], 3) for k in ("F4", "F5")] == [0.029, 0.002]
    assert f["F1"]["verdict"] == f["F2"]["verdict"] == "resolved"
    assert not f["F1"]["resolved_after_holm"] and not f["F2"]["resolved_after_holm"]
    assert [round(f[k]["p_holm_joint"], 3) for k in ("F2", "F1")] == [0.088, 0.068]
    assert f["F3"]["verdict"] == "metric-dependent"
    t = {k: it["ties"][k] for k in ("MBM", "ANET", "RAW-LR")}
    other = [v["other_cases_share_zero"] for v in t.values()]
    frost = [v["frost_cases_share_zero"] for v in t.values()]
    pairs = [v["pairs_tied_at_zero"] for v in t.values()]
    assert (round(100 * min(other)), round(100 * max(other))) == (64, 74)
    assert (round(100 * min(frost), 1), round(100 * max(frost), 1)) == (0.5, 2.0)
    assert (round(100 * min(pairs), 1), round(100 * max(pairs), 1)) == (0.3, 1.5)
    assert all(v["tied_scores_after_interpolation"] < 1e-3 for v in t.values())
    s = _flat(SUPP_ONLY_TEXT)
    assert (
        "That share is exactly zero in 64--74\\,\\% of the cases without frost and in 0.5--2.0\\,\\% of those with "
        "frost, so 0.3--1.5\\,\\% of the positive--negative pairs tie"
    ) in s
    assert "With it, F4 and F5 are again resolved after Holm (Holm $p=0.029$ and $0.002$)" in s
    assert "F2 and F1 hold before Holm only ($p=0.088$ and $0.068$)" in s
    # 2026-12-17 review: the interpolation is named (linear), and F2 is listed as in S
    assert (
        "Joining each method's sorted members linearly into a continuous distribution, which removes the ties, "
        "restores F4 and F5; F1 and F2 are then resolved before Holm only$^\\dagger$"
    ) in BODY


def test_scored_alike_wording() -> None:
    """Second round: F5 is robust to the variants of tab:eupp_sens, which score both methods alike, not to S9's."""
    # 2026-12-18: one canonical wording in the abstract, Sec. 5 and the Conclusions
    assert "only one held in every sensitivity analysis that scored both forecasts alike" in MAIN_TEXT
    assert "only F5 holds in every sensitivity analysis that scores both forecasts alike" in BODY
    assert "only F5 held in every sensitivity analysis that scored both forecasts alike" in BODY
    assert "Robust to every sensitivity check of \\Cref{sec:eupp} & 1 & --" in BODY
    assert "two other ranking scores applied to both methods" in BODY
    # 2026-12-17: the table is in S9, after the paragraph on each method's own distribution
    cap = SUPP_ONLY_TEXT.split("\\label{tab:eupp_sens}")[0].rsplit("\\caption{", 1)[1]
    assert (
        "Every variant scores both methods of a comparison in the same way; a variant in which each method keeps "
        "its own probability is described above."
    ) in cap
    # Table S6 can break across pages (it ran off page 14)
    assert "\\begin{xltabular}" in SUPP_ONLY_TEXT.split("\\label{tab:deviations}")[0][-2000:]


def test_audit_trail() -> None:
    dev = SUPP_ONLY_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "AUC within each station and calendar month, against the climatology" in dev
    assert "Shape of the 51 values, and a variant with each method's own distribution" in dev
    scripts = SUPP_ONLY_TEXT.split("\\label{tab:scripts}")[1].split("\\end{table}")[0]
    assert "\\path{exp98_station_month_auc.py}" in scripts and "\\path{exp99_eupp_quantile_shape.py}" in scripts
    assert "\\path{exp100_eupp_interpolated_members.py}" in scripts
    assert "members interpolated into a continuous distribution, without ties" in dev
