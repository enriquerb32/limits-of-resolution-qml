"""Statistics review, second block (exp96; not in any plan, added after the results): bias, class weights,
dependence between years, design effects, the table of checks, the stress-test wording and the equivalence margin."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, ROOT, SUPP_ONLY_TEXT, SUPP_TEXT, load
from scipy.stats import norm

D = load("local_exp96_review_checks.json")
P = D["precipitation"]
NAMES = {
    "RF-XGB": "RF $-$ XGBoost",
    "RF-PureLSTM": "RF $-$ LSTM",
    "XGB-PureLSTM": "XGBoost $-$ LSTM",
    "RF-LSTM_QNN": "RF $-$ LSTM+QNN",
    "CTRL_LINEAR4D-LSTM_QNN": "Linear-4D $-$ LSTM+QNN",
    "PureLSTM-LSTM_QNN": "LSTM $-$ LSTM+QNN",
}


def test_bias_on_the_semi_synthetic_benchmark() -> None:
    ext = load("json/results_exp65_external_v2_score.json")["scenarios"]
    bias = [x["mean_estimate"] - x["true_difference"] for v in ext.values() for x in v["contrasts"].values()]
    assert len(bias) == len(D["external_bias"]) == 12
    s = D["summary"]
    assert round(s["max_abs_bias_sd"], 2) == 0.06 and round(s["max_abs_bias_mcse"], 1) == 2.8
    b = s["max_abs_bias_sd"]
    assert 0.95 - (norm.cdf(1.96 - b) - norm.cdf(-1.96 - b)) < 0.001  # 'would lower coverage by less than 0.001'
    assert (
        "the mean estimate differs from the true difference by at most 0.06 standard deviations of the estimate "
        "(2.8 Monte Carlo standard errors), which would lower coverage by less than 0.001" in SUPP_ONLY_TEXT
    )


def test_class_weighted_leverage() -> None:
    assert round(100 * D["summary"]["max_abs_se_change"], 1) == 0.2
    lev = P["leverage_pooled"]
    assert [round(x, 3) for x in lev["raw"]] == [0.017, 0.090] and [round(x, 3) for x in lev["weighted"]] == [
        0.017,
        0.093,
    ]
    assert (
        "changes by at most 0.2\\,\\% in the six comparisons of the two primary families, on either metric"
        in SUPP_ONLY_TEXT
    )
    assert "(shares of 0.017--0.093 against 0.017--0.090 on the pooled AUC)" in SUPP_ONLY_TEXT
    # the unweighted SE of every contrast equals the package value (asserted in the script); spot-check the archive
    refit = load("refit_v3/analysis.json")["families"]
    assert abs(P["contrasts"]["RF-XGB"]["pooled"]["se_cr2"] - refit["classical"]["RF-XGB"]["pooled"]["se_cr2"]) < 1e-9


def test_dependence_between_years() -> None:
    assert round(P["band"], 2) == 0.46 and len(P["years"]) == 19
    body = SUPP_ONLY_TEXT.split("\\label{tab:precip_years}")[1].split("\\bottomrule")[0]
    for key, label in NAMES.items():
        row = next(line for line in body.splitlines() if line.startswith(label + " &"))
        got = [float(x) for x in re.findall(r"[+-]\d+\.\d+", row)]
        exp = [P["contrasts"][key]["pooled"]["lag1"], P["contrasts"][key]["within"]["lag1"]]
        assert all(abs(g - e) <= 0.005 + 1e-12 for g, e in zip(got, exp, strict=True)), (label, got, exp)
    s = D["summary"]
    assert round(s["lag1_mean"], 2) == 0.04 and [round(x, 2) for x in s["lag1_range"]] == [-0.33, 0.33]
    assert "Mean of the twelve series & \\multicolumn{2}{c}{$+0.04$}" in body
    assert "averages 0.04 and ranges from $-0.33$ to 0.33, all inside the band $\\pm0.46$" in SUPP_ONLY_TEXT
    assert "here the estimates range from $-0.33$ to $0.33$\\,$^\\dagger$, \\Cref{S-tab:precip_years}" in MAIN_TEXT


def test_design_effects_for_planning() -> None:
    de = D["design_effects"]
    w, y = de["eupp_weeks"], de["precipitation_years"]
    assert w["clusters"] == 45 and y["clusters"] == 19
    assert [round(x, 1) for x in w["design_effect"]] == [3.3, 7.2] and [round(x, 2) for x in y["design_effect"]] == [
        0.55,
        1.42,
    ]
    assert [round(x, 3) for x in w["rho"]] == [0.003, 0.008] and [round(x, 3) for x in y["rho"]] == [-0.015, 0.014]
    # 2026-12-14 review: a ratio below 1 is not a classical design effect, so the row is the variance ratio
    # 2026-12-17 review: the planning values left Table 5 (two cases) for S (tab:planning_values)
    planning = SUPP_ONLY_TEXT.split("\\label{tab:planning_values}")[1].split("\\end{table}")[0]
    assert "Variance ratio, cluster/iid ($\\text{ratio}^2$) & 3.3--7.2 & 0.55--1.42 \\\\" in planning
    assert "Variance ratio" not in MAIN_TEXT
    # rho is the value that inverts the planning formula, not an estimate of the correlation between test cases
    assert (
        "\\twolinel{Within-cluster correlation}{for planning, $\\rho$ (\\Cref{M-sec:design_implications})} & 0.003--0.008 & "
        "$-0.015$ to $0.014$" in planning
    )
    assert (
        "it is not an estimate of the correlation between test cases, and a ratio below 1 gives a negative"
        in SUPP_ONLY_TEXT
    )
    assert (round(w["mean_size"]), round(w["cv_size"], 2), round(y["mean_size"]), round(y["cv_size"], 2)) == (
        799,
        0.12,
        28,
        0.36,
    )
    assert "(799 and 0.12 for the weeks, 28 and 0.36 for the years)" in SUPP_ONLY_TEXT
    assert (
        "works through an example with 20 hospitals and gives the values implied by the two case studies." in MAIN_TEXT
    )
    # the ratios are those of the table's cluster/iid row
    assert "Cluster/iid ratio & 1.81--2.69 & 0.74--1.19" in MAIN_TEXT
    assert [round(x, 2) for x in w["ratio"]] == [1.81, 2.69] and [round(x, 2) for x in y["ratio"]] == [0.74, 1.19]


def test_decision_and_checks() -> None:
    assert "\\label{tab:decision_checks}" in SUPP_ONLY_TEXT
    assert (
        "never a rule that resolves a difference: the MDE describes the sensitivity of the comparison, item 3 can make a verdict exploratory"
        in MAIN_TEXT
    )
    dev = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    for row in (
        "Monte Carlo bias of the estimator",
        "Class-weighted leverage in CR2",
        "Dependence between the test years",
        "Design effects and implied $\\rho$",
    ):
        assert row in dev, row
    scripts = SUPP_TEXT.split("\\label{tab:scripts}")[1].split("\\end{table}")[0]
    assert "exp96_review_checks.py" in scripts


def test_stress_test_margin_and_power() -> None:
    abstract = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    assert "by simulating the study's test design under assumed forms of dependence" in abstract
    assert "stress-tests the resulting intervals by simulation" in MAIN_TEXT
    protocol = " ".join((ROOT / "docs" / "protocol.md").read_text(encoding="utf-8").split())
    assert "the check is a stress test of the design, not a proof of coverage" in protocol
    # defaults stated in the protocol are those of the package
    from benchres.calibration import default_scenarios

    sc = {s.name: s for s in default_scenarios(stratified=True, ordered=True, rho=0.85)}
    assert sc["shared cluster effects"].tau_prevalence == sc["shared cluster effects"].tau_shared == 0.3
    assert round(sc["scorer-specific effects"].tau_specific, 3) == 0.15
    assert round(sc["cluster x stratum effects"].tau_stratum, 3) == 0.25 and sc["AR(1), scorer-specific"].phi == 0.5
    # equivalence: +-0.01 is a third to a half of 1 - AUC in EUPPBench
    auc = load("local_exp80_eupp_analysis.json")["auc"]
    frac = [0.01 / (1 - auc[m]["pooled"]) for m in ("EMOS", "MBM", "DRN", "ANET", "RAW-LR")]
    assert min(frac) > 1 / 3 - 0.01 and max(frac) < 0.5
    assert "in EUPPBench it is a third to a half of the remaining error, $1-\\mathrm{AUC}$" in SUPP_TEXT  # 2026-12-16
    # power of the full rule is a field of calibrate_design
    from benchres.calibration import CalibrationRow

    assert "resolved_both" in CalibrationRow.__dataclass_fields__
    assert "a rate that \\texttt{calibrate\\_design} reports for any design with strata" in MAIN_TEXT
