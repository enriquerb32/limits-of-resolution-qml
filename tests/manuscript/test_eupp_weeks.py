"""EUPPBench dependence between weeks (exp90; not in the plan, added after the results): Table S36 and text."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, SUPP_TEXT, load

D = load("local_exp90_eupp_week_dependence.json")
A, C = D["autocorrelation"], D["calibration"]
FAMILY = ("F1", "F2", "F3", "F4", "F5")


def _table() -> tuple[list[list[float]], list[list[float]]]:
    text = SUPP_ONLY_TEXT.split("\\label{tab:eupp_weeks}")[1].split("\\end{table}")[0]
    a_part = text.split("(a) Autocorrelation")[1].split("(b) Coverage")[0]
    b_part = text.split("(b) Coverage")[1]
    num = r"[+-]?\d+\.\d+"

    def rows(part: str, first: str) -> list[list[float]]:
        out = []
        for line in part.splitlines():
            if line.startswith(first):
                cells = line.split("\\\\")[0].replace("$-$", "")
                out.append([float(x) for x in re.findall(num, cells)])
        return out

    return rows(a_part, "F"), rows(b_part, "0.")


def test_design() -> None:
    assert C["n"] == 35935 and C["scenario_base"] == "AR(1), scorer-specific" and C["auc"] == 0.95
    assert [r["phi"] for r in C["rows"]] == [0.11, 0.11, 0.2, 0.2, 0.4, 0.4]
    assert all(r["reps"] == 2000 and r["n_clusters"] == {"1": 45, "2": 23, "4": 13} for r in C["rows"])
    assert A["F1"]["pooled"]["n_pairs1"] == 42 and A["F1"]["pooled"]["n_pairs2"] == 39


def test_table() -> None:
    a, b = _table()
    assert len(a) == 5 and len(b) == 6
    for f, got in zip(FAMILY, a, strict=True):
        r = A[f]
        exp = [r["pooled"]["r1"], r["within"]["r1"], r["pooled"]["r2"], r["within"]["r2"]]
        assert all(abs(x - e) <= 0.005 + 1e-12 for x, e in zip(got, exp, strict=True)), f
    for row, got in zip(C["rows"], b, strict=True):
        c = row["coverage"]
        exp = [row["phi"], row["delta"], c["1"], c["2"], c["4"]]
        assert all(abs(x - e) <= 0.0005 + 1e-12 for x, e in zip(got, exp, strict=True)), row


def test_claims() -> None:
    assert round(A["mean_r1"], 2) == 0.11
    assert [round(x, 2) for x in A["range_r1"]] == [-0.11, 0.26]
    assert round(A["ci1_white_noise"][1], 2) == 0.30
    rows = C["rows"]
    low = [r["coverage"]["1"] for r in rows if r["phi"] == 0.11]
    low2 = [r["coverage"]["1"] for r in rows if r["phi"] in (0.11, 0.2)]
    hi = [r for r in rows if r["phi"] == 0.4]
    assert (round(min(low), 3), round(max(low), 3)) == (0.938, 0.944)
    assert (round(min(low2), 3), round(max(low2), 3)) == (0.938, 0.948)
    w1 = [r["coverage"]["1"] for r in hi]
    w4 = [r["coverage"]["4"] for r in hi]
    assert abs(min(w1) - 0.915) <= 0.0005 and abs(max(w1) - 0.917) <= 0.0005
    assert (round(min(w4), 3), round(max(w4), 3)) == (0.933, 0.942)
    assert "The estimated correlation between consecutive weeks$^\\dagger$ is small: it averages 0.11" in MAIN_TEXT
    # 2026-12-12 (one figure per claim): the weekly coverage at 0.11 is printed in S only (0.938--0.948 below)
    # the white-noise band of 42 pairs of weeks, +-1.96/sqrt(42), is the uncertainty the main text gives
    assert abs(1.96 / A["F1"]["pooled"]["n_pairs1"] ** 0.5 - A["ci1_white_noise"][1]) < 1e-3
    assert "although with 45 weeks it is uncertain by about $\\pm0.3$" in MAIN_TEXT
    # 2026-12-14 review: the four-week coverage carries the item-3 reading of the verdicts. Second review the same
    # day: 0.915 is below the 93 % of item 3, and with four-week blocks F1 and F4 lose their after-Holm verdict
    # (Table 4: Holm p 0.065), so the text no longer says "these checks change no verdict"
    assert "Even at 0.4" not in MAIN_TEXT and "change no verdict" not in MAIN_TEXT
    # 2026-12-16 review: the status follows the plan's rule (section 6A: calibration with independent weeks; dependence
    # between weeks through 2- and 4-week clusters), and item 3 is stated as stricter than the plan
    assert "The weekly verdicts stand unless it is stronger than estimated." not in MAIN_TEXT
    # 2026-12-17 review: item 3 is named with its table and the stricter reading is spelled out
    assert "The plan calibrated CR2 with independent weeks" in MAIN_TEXT
    assert (
        "Item 3 of the protocol (\\Cref{tab:protocol}), written later, asks for 93\\,\\% coverage under any plausible dependence."
        in MAIN_TEXT
    )
    # 2026-12-19 review (MLST fit): the plan's reading in the main text, the detail of the stricter one in S.
    # 2026-12-20 review: by Box 1's own rule only F5 was said to be confirmatory (four-week blocks).
    # 2026-12-21 review: two-week blocks cover at 0.930-0.934, so they meet item 3 ("fewer than 93 %" fails);
    # with them F1, F4 and F5 stay resolved after Holm, and F5 alone only with four-week blocks
    assert "Confirmatory verdicts & \\twoline{F1, F4, F5;}{F5 alone with 4-week blocks} &" in MAIN_TEXT
    assert "whereas two-week blocks cover 0.930--0.934 and four-week blocks 0.933--0.942" in MAIN_TEXT
    assert "all three remain confirmatory with two-week blocks, which reach 93\\,\\% exactly" in MAIN_TEXT
    assert "F5 alone only between 93.0 and 93.3\\,\\%" in SUPP_ONLY_TEXT
    assert "stricter reading" in SUPP_ONLY_TEXT
    assert (
        "At a correlation of 0.4, a stress value rather than an estimate, CR2 covers only 0.915--0.917, whereas two-week blocks cover 0.930--0.934"
        in MAIN_TEXT
    )
    assert (
        "With either block length, F1, F4 and F5 remain resolved before Holm, the reading the plan specifies, so all three "
        "are confirmatory by the plan's rule." in MAIN_TEXT
    )
    sens = SUPP_ONLY_TEXT.split("\\label{tab:eupp_sens}")[1].split("\\end{table}")[0]
    rows = [r.strip().splitlines()[-1] for r in sens.split("\\\\") if r.strip()]
    four_week = {r.split("&")[0].strip()[:2]: r.split("&")[6].strip() for r in rows if r.startswith("F")}
    assert four_week == {"F1": "R 0.065", "F2": "-- 0.347", "F3": "MD 0.271", "F4": "R 0.065", "F5": "R 0.034"}
    assert "At 0.11 and 0.2, weekly clusters cover at 0.938--0.948" in SUPP_ONLY_TEXT
    assert "At 0.4 they cover at 0.915--0.917, and four-week blocks at 0.933--0.942" in SUPP_ONLY_TEXT
    assert "AR(1) weeks (autocorrelation 0.5)" in MAIN_TEXT
    dev = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "Dependence between weeks (\\Cref{tab:eupp_weeks})" in dev
    scripts = SUPP_TEXT.split("\\label{tab:scripts}")[1].split("\\end{table}")[0]
    assert "exp90_eupp_week_dependence.py" in scripts
