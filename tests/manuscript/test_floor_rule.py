"""Numbers in the manuscript must follow from the archived results.

Covers the trigger of the floored CR2 interval (protocol item 1; exp63, computed on the archived design), its effect on
the contrasts of the archived pipeline (supplement) and of the refit (exp68), the wording of the scope of the claims,
and statements kept in the supplement.
"""

from __future__ import annotations

from _archive import MAIN_TEXT, ROOT, SUPP_TEXT, in_text, load

E63 = load("local_exp63_floor_threshold.json")
A3 = load("refit_v3/analysis.json")


def _range(values: list[float], nd: int = 2) -> tuple[float, float]:
    return round(min(values), nd), round(max(values), nd)


def test_floor_trigger() -> None:
    thr = E63["threshold"]
    assert thr["reps"] == 20000 and round(thr["q05"], 3) == 0.708 and round(thr["q05"], 2) == 0.71
    assert round(thr["median"], 3) == 0.975 and round(thr["q01"], 2) == 0.61 and round(thr["q10"], 2) == 0.76
    assert MAIN_TEXT.count("0.71") >= 1 and SUPP_TEXT.count("0.71") >= 2  # details moved to S4.2
    in_text(
        MAIN_TEXT,
        "The warning threshold is the 5th percentile of the ratio simulated on the design with independent cases: "
        "here 0.71, derived after CR2 was fixed. For the EUPPBench frost forecasts, the rule, not this value, was "
        "deposited in advance, and it gave 0.825 pooled and 0.820 within stations.",
        "replaces the CR2 standard error with the DeLong one (the \\emph{DeLong floor}). The floor is a "
        "diagnostic, not a decision rule or a validated replacement. A low ratio can be legitimate, and "
        "DeLong can also underestimate under dependence",
    )
    # 2026-12-12 (statistics review): the floor left protocol item 1 and is a sensitivity check that never resolves
    item1 = MAIN_TEXT.split("1 & Fix the question and the interval &")[1].split("\\\\")[0]
    assert "recheck" not in item1 and "floor" not in item1 and "ratio" not in item1
    # 2026-12-14 review: the floor left the main text (it confused readers: why return to DeLong?); the main text
    # names the sign-flip test, which needs no variance estimate, and the floor stays in S as a diagnostic
    assert "DeLong floor" not in MAIN_TEXT.split("\\section*{Author Contributions}")[0]
    assert "In the precipitation benchmark it reaches the same decisions as CR2 (\\Cref{S-app:sign_flip})" in MAIN_TEXT
    eupp = load("local_exp80_eupp_analysis.json")["floor_threshold"]
    assert (round(eupp["pooled"], 3), round(eupp["within"], 3)) == (0.825, 0.820)  # the EUPPBench design's own values
    protocol = " ".join((ROOT / "docs" / "protocol.md").read_text(encoding="utf-8").split())
    checks = protocol.split("## Checks that never resolve a difference")[1]
    assert "a cluster/iid ratio of 0.71 or less, the 5th percentile of the ratio in simulations" in checks
    assert "This is a diagnostic, not a validated replacement:" in checks
    item1_md = protocol.split("1. **Say what is estimated")[1].split("2. **Report how small")[0]
    assert "0.71" not in item1_md
    in_text(
        SUPP_TEXT,
        "0.708 in 20{,}000 replications. The median is 0.975, and the 1st and 10th percentiles are 0.61 and 0.76",
    )


def test_floor_operating_characteristics() -> None:
    o = E63["operating"]
    assert len(o) == 20 and all(r["reps"] == 5000 for r in o)
    assert _range([r["all"]["rule"] for r in o]) == (0.95, 0.98)
    assert _range([r["all"]["cr2"] for r in o]) == (0.95, 0.96)
    assert _range([r["all"]["always_floored"] for r in o]) == (0.96, 0.99)
    assert _range([r["triggered"]["rule"] for r in o]) == (0.89, 0.99)
    assert _range([r["triggered"]["cr2"] for r in o]) == (0.73, 0.89)
    assert (min(r["triggered"]["n"] for r in o), max(r["triggered"]["n"] for r in o)) == (45, 981)
    assert _range([r["q05_ratio"] for r in o]) == (0.61, 0.84)
    assert _range([100 * r["share_triggered"] for r in o], 1) == (0.9, 19.6)
    in_text(
        SUPP_TEXT,
        "the 5th percentile of the ratio is 0.61--0.84. The rule triggers in 0.9--19.6\\,\\%",
        "Overall, the rule covers at 0.95--0.98, against 0.95--0.96 for CR2 and 0.96--0.99",
        "(45 to 981 per setting)",
        "and CR2 at 0.73--0.89",
    )


def test_floor_on_the_archived_contrasts() -> None:
    c = E63["contrasts"]
    assert c["triggered"] == ["RF-PureLSTM"] and c["changed"] == ["RF-PureLSTM"]
    lstm, qnn, qtl = c["RF-PureLSTM"], c["RF-LSTM_QNN"], c["RF-QTL_FIXED"]
    assert round(lstm["ratio_cr1_iid"], 3) == 0.594 and round(lstm["p_decision"], 3) == 0.204
    assert round(lstm["mde_decision"], 3) == 0.033 and round(lstm["mde_delong"], 3) == 0.031
    assert round(qnn["ratio_cr1_iid"], 3) == 0.723 and not qnn["triggered"] and qnn["resolved_decision"]
    assert round(qnn["ratio_cr1_iid"] - E63["threshold"]["q05"], 3) == 0.014
    assert round(qtl["ratio_cr1_iid"], 3) == 0.779 and qtl["resolved_decision"]
    assert abs(lstm["df"] - qnn["df"]) < 1e-9
    floored_qnn = lstm["mde_decision"] / lstm["mde_delong"] * qnn["mde_delong"]
    assert round(floored_qnn, 3) == 0.034
    in_text(SUPP_TEXT, "has MDE 0.033 (DeLong 0.031)", "floored its MDE would be 0.034", "lies only 0.014 above it")
    e62 = load("local_exp62_floored_cr2_observed.json")
    at75 = sorted(k for k, v in c.items() if isinstance(v, dict) and v["ratio_cr1_iid"] <= 0.75)
    assert at75 == ["RF-LSTM_QNN", "RF-PureLSTM", "RF-XGB"]
    assert round(e62["RF-LSTM_QNN"]["p_floor"], 3) == 0.107 and not e62["RF-XGB"]["resolved_cr2"]
    assert (round(e62["RF-XGB"]["p_cr2"], 3), round(e62["RF-XGB"]["p_floor"], 3)) == (0.110, 0.224)
    in_text(
        SUPP_TEXT,
        "A Brier-specific trigger would be computed in the same way",
        "another test set needs its own calibration",
        "a trigger of 0.75 would also floor that comparison ($p=0.107$)",
        "($p$ from 0.110 to 0.224; not resolved either way)",
    )


def test_floor_on_the_refit() -> None:
    """In the refit only LSTM+QTL against the climatology (within stations) triggers the floor, and stays resolved."""
    rows = {**{k: v for f in A3["families"].values() for k, v in f.items()}, **A3["secondary"], **A3["vs_climatology"]}
    trig = sorted((k, m) for k, v in rows.items() for m in ("pooled", "within") if v[m]["floor_triggered"])
    assert trig == [("QTL_FIXED-CLIM", "within")]
    w = rows["QTL_FIXED-CLIM"]["within"]
    assert round(w["ratio_cr1_iid"], 2) == 0.70 and round(w["p_floored"], 3) == 0.040 and w["p_floored"] < 0.05
    in_text(SUPP_TEXT, "(ratio 0.70). That comparison remains resolved with the floor ($p=0.040$)")
    # the ratio of RF - LSTM is no longer low in the refit
    assert round(A3["families"]["classical"]["RF-PureLSTM"]["pooled"]["ratio_cr1_iid"], 2) == 0.96
    in_text(MAIN_TEXT, "its cluster/iid ratio moved from 0.59, below the 1st percentile simulated with independent cases")
    in_text(SUPP_TEXT, "the 1st and 10th percentiles are 0.61 and 0.76")  # 0.59 is below the 1st percentile


def test_floor_on_brier() -> None:
    b = E63["brier"]
    assert b["triggered"] == ["recal/classical/RF-PureLSTM", "recal/climatology/PureLSTM-CLIM"]
    assert b["changed"] == ["recal/climatology/PureLSTM-CLIM"]
    v = b["recal/climatology/PureLSTM-CLIM"]
    assert round(v["ratio_cr1_iid"], 2) == 0.66 and round(v["p_cr2"], 3) == 0.016 and round(v["p_decision"], 3) == 0.095
    in_text(SUPP_TEXT, "the LSTM is no longer resolved as worse ($p=0.095$", "(ratio 0.66; $p$ from 0.016 to 0.095)")


def test_section_openings_and_literature_table() -> None:
    in_text(
        MAIN_TEXT,
        "CR2 covered the true difference across the four model comparisons at 0.88--0.98, whereas "
        "DeLong covered it at only 0.45--0.92",
        "CR2 with 19 clusters is far more reliable than an interval that assumes independent rows. But it is not exact",
    )
    lit = SUPP_TEXT.split("\\label{tab:literature}")[1].split("\\end{table}")[0]
    assert "adjustbox" not in lit and "\\begin{tabularx}{\\textwidth}" in lit  # legible at text size, not scaled


def test_claim_wording() -> None:
    abstract = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    opening = "differences of a few hundredths in the area under the receiver operating characteristic curve (AUC)"
    assert opening in abstract
    assert "independently of these results" not in MAIN_TEXT and "independently of these results" not in SUPP_TEXT
    in_text(
        MAIN_TEXT,
        "would need equivalence margins of about $\\pm0.010$ to $\\pm0.040$ AUC, and no study states one",
        "\\emph{Scope.} We tested the protocol only on years, weeks and spatial cells",
        "so the plan pre-specifies the new runs but is not a blind confirmation",
        "\\emph{protocol and its software}",
        "simulate the study's own test set and other numbers of clusters and rows",
        # the novelty claim names what the tools of Table 2 lack; the plan written blind is EUPPBench's only
        # 2026-12-13: points to Sec. 2.2, so that Table 3 is first cited after Tables 1 and 2
        # 2026-12-14 review: stated as an integration of standard tools plus what existing tools lack
        # 2026-12-18: the two novelty paragraphs of the Introduction merged into one
        "What it adds is what existing tools lack (\\Cref{sec:related}): a check of interval coverage on the study's "
        "own test design under assumed dependence, run before any model is trained",
        # 2026-12-12 (statistics review): the few-cluster correction is not claimed as new, since a cluster jackknife
        # with a t reference (somersd) covers almost as well; see test_review_statistics.py
        "validated influence values that let the within-station AUC be clustered by another grouping",
    )
    assert (
        # 2026-12-16 review: the deposit is described in the Introduction and Sec. 5, not in the abstract
        "On published frost forecasts from the EUPPBench postprocessing benchmark, the independence-based test" in abstract
    )
    title = MAIN_TEXT.split("\\title{")[1].split("\n")[0].replace("\\\\ ", " ")
    assert (
        "Validated" not in title
        and "When Can a Benchmark Tell Two Models Apart? A Protocol and Software for Clustered Test Sets" in title
    )
    in_text(SUPP_TEXT, "it was not chosen from the equivalence results, but it was not blind to them")
    for marker in ("XXALL", "XXTRIG", "XXCR2", "XXBRIER"):
        assert marker not in MAIN_TEXT, marker


def test_primary_floor_separation_and_scope() -> None:
    abstract = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    # the abstract cites the corrected design (deposited truth); the recorded v1 design stays in Sec. 4.3 and S
    # 2026-12-14 review: C0 is reported like the other comparisons, so the abstract's ranges include it (DeLong down
    # to 0.452, CR2 down to 0.884); the abstract keeps coverage only, the effective sample size stays in the body
    assert "covered the true difference in as few as 45\\,\\% of test sets" in abstract
    assert "against 88--98\\,\\% for CR2, at a nominal 95\\,\\%" in abstract
    assert "main comparisons" not in abstract and "diagnostic comparison" not in MAIN_TEXT
    assert "240--530" not in abstract
    in_text(MAIN_TEXT, "the 10{,}282 test rows carry about as much information as 240--530 independent ones")
    assert "21.5" not in abstract
    # resolving a true difference inside the margin is not an error (Box 1: resolved is not 'matters'), so the
    # 5 % / 42 % sentence left the main text; S keeps the recorded prediction P5
    assert "CR2 resolved them in at most 5" not in MAIN_TEXT
    in_text(SUPP_TEXT, "P5 (CR2 resolves comparisons within the margin in at most 10\\,\\% of draws")
    assert "semi-synthetic benchmark with known differences" in abstract
    assert "pre-deposited truth" not in MAIN_TEXT
    assert "94--99.8" not in abstract
    assert "41--63" not in MAIN_TEXT
    fig1 = MAIN_TEXT.split("\\node[prim=13.6cm, below=of holm] (dec)")[1].split("\\draw")[0]
    assert "floored" not in fig1  # the floor does not decide
    in_text(MAIN_TEXT, "a sensitivity check replaces the CR2 standard error with the DeLong one")
    assert "could have been detected" not in MAIN_TEXT
    in_text(SUPP_TEXT, "In this paper the unfloored CR2 interval, fixed before the rule existed, decides")
