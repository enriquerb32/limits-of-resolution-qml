"""CR1 with a normal reference on the external benchmark (exp86): text, table and replay of the archived CR2."""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal

from _archive import MAIN_TEXT, RES, SUPP_TEXT, in_text

R = json.loads((RES / "local_exp86_external_cr1z.json").read_text(encoding="utf-8"))
JW = json.loads((RES / "local_exp87_external_jackknife_wild.json").read_text(encoding="utf-8"))
BT = json.loads((RES / "local_exp101_external_block_bootstrap.json").read_text(encoding="utf-8"))
ARCHIVED = json.loads((RES / "json" / "results_exp65_external_v2_score.json").read_text(encoding="utf-8"))
DECLARED = ("C1", "C2", "C3")
ALL = (*DECLARED, "C0")  # the main text reports C0 like the others (review of 2026-12-14)


def _r(x: float, q: str = "0.001") -> str:
    return str(Decimal(repr(x)).quantize(Decimal(q), ROUND_HALF_UP))


def test_replay_reproduces_the_archived_cr2() -> None:
    for replay in (R, JW, BT):
        assert replay["replay_matches_archived_cr2"]
        for name, sc in replay["scenarios"].items():
            for c, v in sc["contrasts"].items():
                want = ARCHIVED["scenarios"][name]["contrasts"][c]["cr2"]
                for k in ("coverage", "resolved", "wrong_sign"):
                    assert v["cr2_t"][k] == want[k], (name, c, k)


def test_jackknife_and_wild_in_text() -> None:
    """exp87: every small test set is scored (no jackknife left a single class), and the printed ranges."""
    for sc in JW["scenarios"].values():
        for v in sc["contrasts"].values():
            assert v["jackknife_single_class"] == 0
            assert v["cr2_t"]["n"] == v["jackknife_t"]["n"] == v["wild_webb"]["n"] == 2000
    s = JW["summary_declared"]
    jk, wild, cr2 = s["jackknife_t"], s["wild_webb"], s["cr2_t"]
    assert (_r(jk["coverage_min"]), _r(jk["coverage_max"]), _r(jk["wrong_sign_max"])) == ("0.905", "0.980", "0.012")
    assert (_r(wild["coverage_min"]), _r(wild["coverage_max"]), _r(wild["wrong_sign_max"])) == (
        "0.880",
        "0.959",
        "0.030",
    )
    # "CR2 covered at only 0.90 in two of the declared contrasts"
    low = [
        (k, c)
        for k, sc in JW["scenarios"].items()
        for c in DECLARED
        if _r(sc["contrasts"][c]["cr2_t"]["coverage"], "0.01") == "0.90"
    ]
    assert len(low) == 2
    # "at the cost of resolving fewer differences": the jackknife resolves less often than CR2 in every declared cell
    assert all(
        sc["contrasts"][c]["jackknife_t"]["resolved"] < sc["contrasts"][c]["cr2_t"]["resolved"]
        for sc in JW["scenarios"].values()
        for c in DECLARED
    )
    # "neither lifts the lowest coverage much above 0.90" (S, declared contrasts)
    assert max(jk["coverage_min"], wild["coverage_min"]) - cr2["coverage_min"] < 0.01
    # main text, all four comparisons (C0 included): "lifted the lowest coverage above 0.90"
    low4 = {
        m: min(sc["contrasts"][c][m]["coverage"] for sc in JW["scenarios"].values() for c in ALL)
        for m in ("jackknife_t", "wild_webb")
    }
    assert max(low4.values()) < 0.90 and _r(low4["jackknife_t"]) == "0.899"
    in_text(
        SUPP_TEXT,
        "the jackknife covered at 0.905--0.980 and picked the wrong sign in up to 1.2\\,\\% of test sets",
        "The wild bootstrap covered at 0.880--0.959, with up to 3.0\\,\\% wrong signs",
    )
    # main text: the jackknife is more conservative than CR2 on the declared contrasts (1.2 % against 1.9 % wrong signs)
    assert (_r(jk["wrong_sign_max"]), _r(cr2["wrong_sign_max"])) == ("0.012", "0.019")
    in_text(
        MAIN_TEXT,
        "was thus more conservative than CR2: it picked the wrong sign in at most 1.2\\,\\% of test sets against 1.9\\,\\%, but resolved fewer differences",
        "Neither the jackknife nor the wild cluster bootstrap \\citep{webb2023} lifted the lowest coverage above 0.90.",
        # Sec. 3.2: why CR2 rather than the jackknife (the package exports both)
        "its Bell--McCaffrey degrees of freedom allow for unequal cluster sizes ($\\nu=15.9$ rather than $K-1=18$",
        "\\texttt{benchres} provides both",
    )
    import benchres

    assert hasattr(benchres, "jackknife_delta")


def test_numbers_in_text() -> None:
    s = R["summary_declared"]
    z, cr2 = s["cr1_z"], s["cr2_t"]
    assert (_r(z["coverage_min"], "0.01"), _r(z["coverage_max"], "0.01")) == ("0.87", "0.95")
    assert (_r(z["coverage_min"]), _r(z["coverage_max"])) == ("0.872", "0.955")
    assert (_r(cr2["coverage_min"]), _r(cr2["coverage_max"])) == ("0.902", "0.976")
    assert _r(z["wrong_sign_max"]) == "0.035" and _r(cr2["wrong_sign_max"]) == "0.019"  # 3.5 % and 1.9 %
    # "2--3 points of coverage": CR2 minus CR1-z over the declared contrasts
    gain = [
        sc["contrasts"][c]["cr2_t"]["coverage"] - sc["contrasts"][c]["cr1_z"]["coverage"]
        for sc in R["scenarios"].values()
        for c in DECLARED
    ]
    assert min(gain) >= 0.015 and max(gain) <= 0.035
    # main text, all four comparisons: CR1-z 0.852--0.955, CR2 0.884--0.976; worst wrong signs 3.5 % and 2.1 %;
    # the CR2 gain stays at 2--3 points
    v4 = [sc["contrasts"][c] for sc in R["scenarios"].values() for c in ALL]
    z4 = [v["cr1_z"]["coverage"] for v in v4]
    c4 = [v["cr2_t"]["coverage"] for v in v4]
    assert (_r(min(z4)), _r(max(z4))) == ("0.852", "0.955") and (_r(min(c4)), _r(max(c4))) == ("0.884", "0.976")
    wz4, wc4 = max(v["cr1_z"]["wrong_sign"] for v in v4), max(v["cr2_t"]["wrong_sign"] for v in v4)
    assert (_r(wz4), _r(wc4)) == ("0.035", "0.021")
    gain4 = [v["cr2_t"]["coverage"] - v["cr1_z"]["coverage"] for v in v4]
    assert min(gain4) >= 0.015 and max(gain4) <= 0.035
    in_text(
        MAIN_TEXT,
        "CR1 with a normal reference covered at 0.852--0.955, compared with 0.88--0.98 for CR2",
        "the small-sample correction adds 2--3 points of coverage and lowers the worst rate of wrong signs from 3.5 to 2.1\\,\\%",
    )
    in_text(
        SUPP_TEXT,
        "CR1-$z$ covered at 0.872--0.955 and picked the wrong sign in up to 3.5\\,\\% of test sets",
        "We added CR1 with $z=1.96$ and CR1 with $t_{K-1}$$^\\dagger$.",  # dagger: not in the record (Table S6)
        "With C0 as a fourth comparison, the ranges are 0.852--0.955 and 0.884--0.976, with up to 3.5\\,\\% and 2.1\\,\\% wrong signs.",
    )
    in_text(MAIN_TEXT + SUPP_TEXT, "Replay of the external test sets with CR1 and a normal reference")
    # D1: N / ratio^2 on the full real test set (10,282 rows, ratio 4.4-6.6)
    assert (round(10282 / 6.6**2, -1), round(10282 / 4.4**2, -1)) == (240, 530)
    in_text(SUPP_TEXT, "182 test cells (10{,}282 rows)", "the CR2 standard error is 4.4 to 6.6 times larger")
    in_text(MAIN_TEXT, "the 10{,}282 test rows carry about as much information as 240--530 independent ones")
    # real labels: the verdict changes between DeLong and CR2 (main text summarizes the supplement)
    in_text(
        SUPP_TEXT,
        "Random forest scores $+0.017$ AUC above logistic regression (DeLong $[+0.012,+0.021]$, CR2 "
        "$[-0.016,+0.049]$), $+0.007$ above the multilayer perceptron ($[+0.004,+0.010]$, $[-0.009,+0.023]$) and "
        "$+0.002$ above XGBoost ($[-0.001,+0.005]$, $[-0.011,+0.015]$): DeLong resolves two of the three, CR2 none.",
    )
    # the three printed contrasts are random forest minus each model; exp53 stores MLP-RF and XGB-RF, so flip them
    cs = json.loads((RES / "local_exp53_external_benchmark.json").read_text())["contrasts_all_test"]
    printed = {
        "RF-LR": (0.017, (0.012, 0.021), (-0.016, 0.049)),
        "MLP-RF": (0.007, (0.004, 0.010), (-0.009, 0.023)),
        "XGB-RF": (0.002, (-0.001, 0.005), (-0.011, 0.015)),
    }
    for k, (d, dl, cr) in printed.items():
        s = 1 if k == "RF-LR" else -1
        lo_hi = lambda ci, s=s: tuple(sorted(round(s * x, 3) for x in ci))  # noqa: E731
        assert round(s * cs[k]["delta"], 3) == d and lo_hi(cs[k]["ci_delong"]) == dl and lo_hi(cs[k]["ci_cr2"]) == cr, k
    in_text(
        MAIN_TEXT,
        "On those labels, DeLong excludes zero for two of the three comparisons, random forest above logistic regression "
        "($+0.017$) and above the multilayer perceptron ($+0.007$), whereas CR2 excludes zero for none",
    )
    real = json.loads((RES / "local_exp53_external_benchmark.json").read_text())["contrasts_all_test"]
    assert sorted(k for k, c in real.items() if c["resolved_delong"]) == ["MLP-RF", "RF-LR"]
    assert not any(c["resolved_cr2"] for c in real.values())
    assert round(real["RF-LR"]["delta"], 3) == 0.017 and round(-real["MLP-RF"]["delta"], 3) == 0.007
    # effective sample size of RF - LR alone (introduction): N / ratio^2, about 240
    ratio = real["RF-LR"]["se_cr2"] / real["RF-LR"]["se_delong"]
    assert round(10282 / ratio**2, -1) == 240
    assert "For this difference, the rows carry about as much information as 240 independent ones" in MAIN_TEXT
    in_text(SUPP_TEXT, "CR1-$z$ covered at 0.872--0.955 and picked the wrong sign in up to 3.5\\,\\% of test sets")


def test_supplement_table() -> None:
    tab = SUPP_TEXT.split("\\label{tab:external-cr1z}")[1].split("\\end{table}")[0]
    rows = [r for r in tab.split("\\\\") if "&" in r and "Sc." not in r and "Coverage" not in r]
    assert len(rows) == 12
    i = 0
    for name in ("S0", "S1", "S2"):
        for c in ("C1", "C2", "C3", "C0"):
            v = {
                **R["scenarios"][name]["contrasts"][c],
                **JW["scenarios"][name]["contrasts"][c],
                **BT["scenarios"][name]["contrasts"][c],
            }
            cells = [x.strip() for x in rows[i].split("&")][2:]
            methods = ("cr2_t", "cr1_z", "cr1_t", "jackknife_t", "wild_webb", "cluster_boot_pct")
            want = [_r(v[m][k]) for k in ("coverage", "wrong_sign") for m in methods]
            assert cells == want, (name, c)
            i += 1


def test_percentile_cluster_bootstrap() -> None:
    """exp101 (2026-12-18, after the results): resampling whole cells undercovers, as resampling whole years did."""
    cells = [v for sc in BT["scenarios"].values() for v in sc["contrasts"].values()]
    assert all(v["cluster_boot_pct"]["n"] == v["cr2_t"]["n"] == 2000 for v in cells)
    gap = [v["cr2_t"]["coverage"] - v["cluster_boot_pct"]["coverage"] for v in cells]
    assert min(gap) > 0 and (round(100 * min(gap)), round(100 * max(gap))) == (1, 4)  # 1.35 and 4.3 points
    narrower = [1 - v["cluster_boot_pct"]["median_width"] / v["cr2_t"]["median_width"] for v in cells]
    assert (round(100 * min(narrower)), round(100 * max(narrower))) == (2, 11)
    d, a = BT["summary_declared"]["cluster_boot_pct"], BT["summary_all"]["cluster_boot_pct"]
    assert (_r(d["coverage_min"]), _r(d["coverage_max"]), _r(d["wrong_sign_max"], "0.001")) == (
        "0.876",
        "0.933",
        "0.040",
    )
    assert (_r(a["coverage_min"]), _r(a["coverage_max"])) == ("0.842", "0.941")
    in_text(
        SUPP_TEXT,
        "covered at 0.876--0.933 over the three declared comparisons, with up to 4.0\\,\\% wrong signs, and at "
        "0.842--0.941 with C0. It covered less than CR2 in all twelve settings, by 1--4 points, because its "
        "intervals were 2--11\\,\\% narrower",
        "Replay of the external test sets with the percentile cluster bootstrap",
    )
    in_text(
        MAIN_TEXT,
        "Resampling whole cells with the percentile bootstrap$^\\dagger$ covered less than CR2 in all twelve settings "
        "(0.84--0.94), as resampling whole years did in \\Cref{sec:simulation}.",
        "where the percentile cluster bootstrap was not compared either",
    )
