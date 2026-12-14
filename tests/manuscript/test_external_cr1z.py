"""CR1 with a normal reference on the external benchmark (exp86): text, table and replay of the archived CR2."""

from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal

from _archive import MAIN_TEXT, RES, SUPP_TEXT, in_text

R = json.loads((RES / "local_exp86_external_cr1z.json").read_text(encoding="utf-8"))
JW = json.loads((RES / "local_exp87_external_jackknife_wild.json").read_text(encoding="utf-8"))
ARCHIVED = json.loads((RES / "json" / "results_exp65_external_v2_score.json").read_text(encoding="utf-8"))
DECLARED = ("C1", "C2", "C3")


def _r(x: float, q: str = "0.001") -> str:
    return str(Decimal(repr(x)).quantize(Decimal(q), ROUND_HALF_UP))


def test_replay_reproduces_the_archived_cr2() -> None:
    for replay in (R, JW):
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
    assert (_r(wild["coverage_min"]), _r(wild["coverage_max"]), _r(wild["wrong_sign_max"])) == ("0.880", "0.959", "0.030")
    # "CR2 covered at only 0.90 in two of the declared contrasts"
    low = [
        (k, c) for k, sc in JW["scenarios"].items() for c in DECLARED if _r(sc["contrasts"][c]["cr2_t"]["coverage"], "0.01") == "0.90"
    ]
    assert len(low) == 2
    # "at the cost of resolving fewer differences": the jackknife resolves less often than CR2 in every declared cell
    assert all(
        sc["contrasts"][c]["jackknife_t"]["resolved"] < sc["contrasts"][c]["cr2_t"]["resolved"]
        for sc in JW["scenarios"].values()
        for c in DECLARED
    )
    # "neither lifts the lowest coverage much above 0.90"
    assert max(jk["coverage_min"], wild["coverage_min"]) - cr2["coverage_min"] < 0.01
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
        "Neither the jackknife nor the wild cluster bootstrap \\citep{webb2023} lifted the lowest coverage much above 0.90",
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
    # "nearly halves the worst rate of wrong signs"
    assert 0.45 <= cr2["wrong_sign_max"] / z["wrong_sign_max"] <= 0.6
    in_text(
        MAIN_TEXT,
        "CR1 with a normal reference covered at 0.872--0.955, below CR2",
        "CR1-$z$ covered at 0.872--0.955 and picked the wrong sign in up to 3.5\\,\\% of test sets",
        "We added CR1 with $z=1.96$ and CR1 with $t_{K-1}$$^\\dagger$.",  # dagger: not in the record (Table S6)
        "Replay of the external test sets with CR1 and a normal reference",
        "the small-sample correction adds 2--3 points of coverage and nearly halves the worst rate of wrong signs",
    )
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
        lo_hi = lambda ci: tuple(sorted(round(s * x, 3) for x in ci))  # noqa: E731
        assert round(s * cs[k]["delta"], 3) == d and lo_hi(cs[k]["ci_delong"]) == dl and lo_hi(cs[k]["ci_cr2"]) == cr, k
    in_text(
        MAIN_TEXT,
        "On those labels, DeLong resolves two of the three comparisons, random forest above logistic regression "
        "($+0.017$) and above the multilayer perceptron ($+0.007$), whereas CR2 resolves none",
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
            v = {**R["scenarios"][name]["contrasts"][c], **JW["scenarios"][name]["contrasts"][c]}
            cells = [x.strip() for x in rows[i].split("&")][2:]
            methods = ("cr2_t", "cr1_z", "cr1_t", "jackknife_t", "wild_webb")
            want = [_r(v[m][k]) for k in ("coverage", "wrong_sign") for m in methods]
            assert cells == want, (name, c)
            i += 1
