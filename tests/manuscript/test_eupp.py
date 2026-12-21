"""EUPPBench case study (exp80, exp81): the printed table and claims follow the archive."""

from __future__ import annotations

import sys

from _archive import MAIN_TEXT, ROOT, SUPP_TEXT, TEX, load
from _latex import numbers, table_rows

R = load("local_exp80_eupp_analysis.json")
C = load("local_exp81_eupp_classification.json")["contrasts"]
CAL = load("local_exp79_eupp_calibration.json")
NAMES = {
    "F1": "F1 EMOS - RAW-LR",
    "F2": "F2 MBM - EMOS",
    "F3": "F3 DRN - EMOS",
    "F4": "F4 ANET - EMOS",
    "F5": "F5 ANET - DRN",
}
sys.path.insert(0, str(ROOT / "scripts"))
import make_eupp_tables as tables  # noqa: E402

VERDICT = {"resolved": "R", "metric-dependent": "MD"}


def test_table() -> None:
    rows = table_rows(TEX, "tab:eupp")
    for f, name in NAMES.items():
        c, cells = R["family"][f], rows[name]
        p, w = c["pooled"], c["within"]
        expected = [
            [p["delta"], *p["ci"]],
            [w["delta"], *w["ci"]],
            [p["ratio_cr1_iid"], w["ratio_cr1_iid"]],  # CR1 over DeLong, as Box 1 and Table S33
            [c["p_holm_joint"]],
        ]  # MDE (Table S32) and four-week verdicts (Table S33) moved out of Table 3 on 2026-12-08
        for cell, e in zip(cells[:4], expected, strict=True):
            printed = numbers(cell)
            assert len(printed) == len(e), (f, cell)
            assert all(n.matches(v) for n, v in zip(printed, e, strict=True)), (f, cell, e)
        k = C[f]
        assert len(cells) == 8, f
        # Brier difference with its unadjusted CR2 interval (the planned secondary metric; Table S36 until 2026-12-13)
        assert cells[7] == tables.brier_cells(R)[f], f
        b = R["brier"][f]
        assert all(n.matches(v) for n, v in zip(numbers(cells[7]), [b["delta"], *b["ci"]], strict=True)), f
        assert cells[4] == ("R" if c["delong_both"] else "--"), f  # DeLong column: resolves all five
        # before Holm; three labels only (2026-12-12): score dependence is in tab:eupp_sens, not marked here
        assert cells[5] == VERDICT[k["verdict"]], f
        assert cells[6] == ("R" if c["resolved_after_holm"] else "--"), f  # after Holm
        assert k["blocks"]["2 weeks"]["verdict"] == k["verdict"], f  # unchanged with two-week clusters (Table S33)


def test_claims() -> None:
    fam = R["family"].values()
    assert (R["n"], R["weeks"], R["stations"]) == (35935, 45, 120)
    assert all(c["delong_both"] and c["equivalent"] for c in fam)
    ratios = [c[m]["ratio_cr2_iid"] for c in fam for m in ("pooled", "within")]  # the sentence compares DeLong with CR2
    assert (round(min(ratios), 1), round(max(ratios), 1)) == (
        1.8,
        2.7,
    ) and "the CR2 standard errors are 1.8--2.7 times the DeLong ones" in MAIN_TEXT
    assert [round(C[f]["blocks"]["4 weeks"]["p_holm_joint"], 3) for f in ("F1", "F4")] == [0.065, 0.065]
    assert C["F2"]["blocks"]["4 weeks"]["verdict"] == "not resolved"
    assert [f for f in C if C[f]["exploratory"]] == ["F1", "F2", "F4"]
    assert [f for f in C if C[f]["score_dependent"]] == ["F1", "F2", "F3", "F4"]
    cov = {
        ar: [
            r[q]
            for r in CAL["rows"]
            if r["scenario"].startswith("AR(1)") == ar
            for q in ("coverage_cr2", "coverage_cr2_within")
        ]
        for ar in (False, True)
    }
    assert (min(cov[False]), max(cov[False])) == (0.930, 0.960) and "0.930--0.960 with independent weeks" in MAIN_TEXT
    assert (round(min(cov[True]), 2), round(max(cov[True]), 2)) == (
        0.87,
        0.91,
    ) and "0.87--0.91 with AR(1) weeks" in MAIN_TEXT
    pred = R["predictions"]
    assert all(pred[f"P{i}"]["held"] for i in range(1, 6))
    assert pred["E1 (not counted)"]["held"] and not pred["E2 (not counted)"]["held"]
    assert "\nD1 &" in SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]


def test_supplement_tables() -> None:
    # tab:eupp_sens moved to the main text on 2026-12-12 (evidence of the abstract's 'kept its verdict in every
    # sensitivity variant'); the other EUPPBench tables stay in the supplement. 2026-12-17: back to S9 as well
    in_main: set[str] = set()
    for label, rows in tables.blocks().items():
        text = (MAIN_TEXT if label in in_main else SUPP_TEXT).replace("\r\n", "\n")
        assert f"\\label{{{label}}}" not in (SUPP_TEXT if label in in_main else MAIN_TEXT), label
        body = text.split(f"\\label{{{label}}}")[1].split("\\midrule")[1].split("\\bottomrule")[0]
        assert body.strip("\n").splitlines() == rows, label


def test_supplement_claims() -> None:
    # tab:eupp_sens prints the verdict before Holm and the Holm-adjusted p-value; the caption's reading rule
    # (resolved after Holm = R with p < 0.05) must hold in every cell, and F5 is resolved after Holm in all seven
    variants = tables._variants(R)
    for v in variants:
        for c in v.values():
            assert c["resolved_after_holm"] == (c["verdict"] == "resolved" and c["p_holm_joint"] < 0.05)
    assert all(v["F5"]["resolved_after_holm"] for v in variants) and len(variants) == 7
    cap = SUPP_TEXT.split("\\label{tab:eupp_sens}")[0].rsplit("\\caption{", 1)[1]
    assert "A comparison is resolved after Holm when its verdict is R and its adjusted $p$-value is below 0.05." in cap
    # equivalence, formerly a superscript n on the label, is stated once per caption
    sens, sec = tables.not_equivalent(R)
    assert sens == [(2, "F1")] and sec == ["EMOS $-$ RAW"]  # column 2: the share score
    # 2026-12-13 (Cassuto pass): the caption says what the table shows; the reading notes sit below the table
    note = SUPP_TEXT.split("\\label{tab:eupp_sens}")[1].split("\\end{table}")[0]
    assert (
        "Every comparison is equivalent within $\\pm0.01$ AUC in every variant except F1 with the share score." in note
    )
    cap2 = SUPP_TEXT.split("\\label{tab:eupp_secondary}")[0].rsplit("\\caption{", 1)[1]
    assert "All are equivalent within $\\pm0.01$ AUC except EMOS $-$ RAW." in cap2
    assert "(R)" not in SUPP_TEXT and "$^{n}$" not in SUPP_TEXT
    cr1 = [c[m]["ratio_cr1_iid"] for c in R["family"].values() for m in ("pooled", "within")]
    assert (round(min(cr1), 2), round(max(cr1), 2)) == (1.81, 2.69)
    thr = R["floor_threshold"]
    assert (round(thr["pooled"], 3), round(thr["within"], 3)) == (0.825, 0.820) and not R[
        "stations_without_both_classes"
    ]
    assert R["ar_emos"]["own cases"]["n"] == 33292
    assert not any(x["floored"] for c in R["family"].values() for x in (c["pooled"], c["within"]))
    p = R["predictions"]
    assert (
        round(p["P1"]["value"], 2) == 2.31 and round(p["P2"]["value"], 4) == 0.0020 and p["P4"]["value"] == ["F2", "F3"]
    )
    assert (
        # 2026-12-18: one canonical sentence (abstract, Sec. 5, Conclusions); DeLong resolves all five before and after
        # Holm, and the protocol three before and after Holm, so the Holm qualifiers left the sentence
        "the independence-based test resolved all five planned differences; the protocol resolved three, and only one "
        "held in every sensitivity analysis that scored both forecasts alike"
        in MAIN_TEXT
        and sum(c["resolved_after_holm"] for c in R["family"].values()) == 3
        and all(c["delong_both"] for c in R["family"].values())
    )
    assert "DeLong resolves all five planned differences; the protocol resolves three, and only F5 holds" in MAIN_TEXT
    assert "DeLong resolved all five planned differences; the protocol resolved three, and only F5 held" in MAIN_TEXT
    # 2026-12-16 review: CR2 excludes zero on the pooled AUC in all five, so the drop from five to three comes from the
    # within-station metric, not from Holm: DeLong's joint p-values pass Holm in all five (post hoc, from the archive)
    fam = R["family"]
    assert all(c["pooled"]["ci"][0] > 0 or c["pooled"]["ci"][1] < 0 for c in fam.values())
    pj = sorted(
        max(c["pooled"]["p_delong"], c["within"]["p_delong"])
        if c["pooled"]["delta"] * c["within"]["delta"] > 0
        else 1.0
        for c in fam.values()
    )
    holm = [min(1.0, p * (len(pj) - i)) for i, p in enumerate(pj)]
    assert max(holm) < 0.05
    assert "whereas the DeLong intervals resolve all five, even after Holm$^\\dagger$" in MAIN_TEXT


def test_effective_number_of_cases() -> None:
    """N / ratio^2: the 35,935 cases carry the information of about 5,000-11,000 independent ones (Sec. 5, 7.1, Table 6)."""
    cr1 = [c[m]["ratio_cr1_iid"] for c in R["family"].values() for m in ("pooled", "within")]
    lo, hi = 35935 / max(cr1) ** 2, 35935 / min(cr1) ** 2
    assert (round(lo, -3), round(hi, -3)) == (5000, 11000)
    for s in (
        "whereas for these differences the 35{,}935 cases carry about as much information as 5{,}000--11{,}000 independent ones",
        "clustering leaves the 35{,}935 cases with the information of about 5{,}000--11{,}000 independent ones",
        "$\\approx$5{,}000--11{,}000 & -- (ratio near 1)",
    ):
        assert s in MAIN_TEXT, s


def test_resolved_directions_pass_bonferroni() -> None:
    """The deposited joint-Holm rule is confirmatory here; the resolved ones also pass Bonferroni (sign errors)."""
    resolved = {f: c for f, c in R["family"].items() if c["resolved_after_holm"]}
    assert sorted(resolved) == ["F1", "F4", "F5"]
    assert all(c["p_joint"] < 0.05 / len(R["family"]) for c in resolved.values())
    assert round(max(c["p_joint"] for c in resolved.values()), 4) == 0.0071
    assert "The deposited rule applies Holm to the joint $p$-value" in MAIN_TEXT
    assert "(joint $p\\le0.0071<0.05/5$)" in SUPP_TEXT
    # 2026-12-21 review: Holm does not bound sign errors, so main says so (Box 1) and gives the Bonferroni check
    assert "Holm does not bound claims in the wrong direction; Bonferroni" in MAIN_TEXT
    assert "all three also pass Bonferroni (joint $p\\le0.0071$), which also bounds errors of sign" in MAIN_TEXT


def test_frost_base_rate_and_untested_low_rates() -> None:
    assert (R["n"], R["positives"]) == (35935, 8198)
    assert round(100 * R["positives"] / R["n"], 1) == 22.8
    assert "35{,}935 cases (22.8\\,\\% with frost)" in MAIN_TEXT
    # low base rates and clusters without positives were simulated after the results (exp91, test_extended_grid.py)
    # 2026-12-12: the numbers moved to S (Table S19b); the main text names the checks and keeps the caution
    assert "Checks with rare positives, AUCs near 0.97 or only 5--8 clusters" in MAIN_TEXT
    assert "prevalences of 0.05 and 0.10, a fifth of the clusters without positives" in SUPP_TEXT


def test_pooled_cr2_resolves_all_five() -> None:
    """Five against three comes from the within-station metric, not from clustering alone (Sec. 5, Table 3)."""
    fam = R["family"]
    assert all(c["pooled"]["ci"][0] > 0 or c["pooled"]["ci"][1] < 0 for c in fam.values())
    within_zero = sorted(f for f, c in fam.items() if c["within"]["ci"][0] <= 0 <= c["within"]["ci"][1])
    assert within_zero == ["F2", "F3"]
    assert "CR2 excludes zero on the pooled AUC in all five; F2 and F3 fail on the within-station AUC." in MAIN_TEXT
    assert (
        "CR2 excludes zero on the pooled AUC in all five comparisons; F2 and F3 fail on the within-station AUC."
        in MAIN_TEXT
    )


def test_discrete_scores_do_not_break_cr2() -> None:
    """exp94 (after the results): with the ties of a 52-level score CR2 stays calibrated, so F4's change with the
    share score reflects the score, not the interval."""
    rows = load("local_exp94_discrete_scores.json")["rows"]
    assert len(rows) == 8 and all(r["reps"] == 4000 and r["K"] == 19 for r in rows)
    cov = [r["coverage_cr2"] for r in rows]
    assert (round(min(cov), 2), round(max(cov), 2)) == (0.94, 0.96)
    assert max(r["share_scores_at_zero"] for r in rows) >= 0.59
    assert (
        "The ties of the share score do not explain these changes: with scores of 52 levels, also with 60\\,\\% of "
        "them at zero and AUCs near 0.965, CR2 covered at 0.94--0.96 on a simulated design of 19 clusters" in SUPP_TEXT
    )
