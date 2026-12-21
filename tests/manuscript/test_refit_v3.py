"""The refit under the deposited plan (refit v3): every printed number must follow from results/refit_v3/.

Covers the main-text paired table (tab:paired_ci), the planted-signal table (tab:teacher_main), the refit tables of the
supplement (app:refit) and the numbers of the running text that come from the refit.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from _archive import MAIN_TEXT, RES, SUPP, SUPP_TEXT, TEX, in_text, load
from _latex import Printed, numbers, table_rows

A3 = load("refit_v3/analysis.json")
T3 = load("refit_v3/teacher_summary.json")
E69 = load("local_exp69_archived_vs_refit_v3.json")
ROWS = {**{k: v for f in A3["families"].values() for k, v in f.items()}, **A3["secondary"], **A3["vs_climatology"]}
NAME = {"RF": "RF", "XGB": "XGBoost", "PureLSTM": "LSTM", "LSTM_QNN": "LSTM+QNN", "CTRL_LINEAR4D": "Linear-4D"}


def _nums(cells: list[str]) -> list[Printed]:
    return [n for c in cells for n in numbers(c)]


def _check(printed: list[Printed], expected: list[float], where: str) -> None:
    assert len(printed) == len(expected), f"{where}: {len(printed)} printed, {len(expected)} expected"
    for i, (p, e) in enumerate(zip(printed, expected, strict=True)):
        assert p.matches(e), f"{where}, number {i + 1}: printed {p.value}, archive {e:.6g}"


def _p(x: float) -> float:
    return 0.001 if round(x, 3) == 0 else x  # "<0.001" is read as the bound


def _verdict(v: dict[str, Any]) -> str:
    return {"resolved": "R", "metric-dependent": "MD", "not resolved": "--"}[v["verdict"]]


# ------------------------------------------------------------------ main text, Table 3
MAIN_PAIRS = {
    "RF - XGBoost": "RF-XGB",
    "RF - LSTM": "RF-PureLSTM",
    "XGBoost - LSTM": "XGB-PureLSTM",
    "RF - LSTM+QNN": "RF-LSTM_QNN",
    "Linear-4D - LSTM+QNN": "CTRL_LINEAR4D-LSTM_QNN",
    "LSTM - LSTM+QNN": "PureLSTM-LSTM_QNN",
}


def _paired_rows(label: str) -> list[tuple[str, list[str]]]:
    """(first cell, other cells) of every body line of a refit table, keeping the second line of each pair."""
    import re

    from _latex import _read, _strip  # type: ignore[attr-defined]

    text = _read(TEX if label in ("tab:paired_ci",) else SUPP)
    pos = text.index(f"\\label{{{label}}}")
    body = text[text.index("\\midrule", pos) : text.index("\\bottomrule", pos)]
    out = []
    for line in body.splitlines():
        if "&" not in line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line.split("\\\\")[0])]
        out.append((_strip(cells[0]), cells[1:]))
    return out


def _holm_adjusted(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.__getitem__)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * ps[k]))
        out[k] = running
    return out


def _main_table_tag(key: str) -> str:
    """Verdict after Holm on the joint p-value, with the Holm-adjusted joint p-value."""
    fams = load("local_exp70_joint_holm.json")["families"]
    fam = next(f for f in fams.values() if key in f)
    adj = _holm_adjusted({k: v["p_joint"] for k, v in fam.items()})[key]
    after = "R" if fam[key]["resolved_joint_holm"] else "--"
    return f"{after} ({adj:.3f})"


def test_main_paired_table() -> None:
    lines = _paired_rows("tab:paired_ci")
    assert len(lines) == 2 * len(MAIN_PAIRS)
    for i, (label, key) in enumerate(MAIN_PAIRS.items()):
        v = ROWS[key]
        for j, metric in enumerate(("pooled", "within")):
            first, cells = lines[2 * i + j]
            assert first == (label if j == 0 else ""), (first, label)
            assert cells[0].strip() == metric
            m = v[metric]
            # 2026-12-12: years x seeds interval and cluster/iid ratio moved to S (tab:paired_delong)
            expected = [m["delta"], *m["ci_cr2"], _p(m["p_cr2"]), m["mde_cr2"]]
            _check(_nums(cells[1:4]), expected, f"{label} {metric}")
            if j == 0:
                assert cells[4].strip() == _verdict(v), (label, cells[4])  # before Holm
                assert cells[5].strip() == _main_table_tag(key), (label, cells[5])  # after Holm
            else:
                assert cells[4].strip() == cells[5].strip() == "", (label, cells[4:])
    rf_xgb = ROWS["RF-XGB"]
    assert rf_xgb["pooled"]["resolved_holm"] and not rf_xgb["within"]["resolved_holm"]
    assert not any(ROWS[k].get("resolved_after_holm") for k in MAIN_PAIRS.values())
    in_text(MAIN_TEXT, "RF $-$ XGBoost passes Holm on the pooled AUC only")


SUPP_TABLES = {
    "tab:refit_interface": list(A3["families"]["interface"]),
    "tab:refit_secondary": list(A3["secondary"]),
    "tab:refit_clim": list(A3["vs_climatology"]),
}


@pytest.mark.parametrize("label", list(SUPP_TABLES))
def test_supplement_contrast_tables(label: str) -> None:
    lines = _paired_rows(label)
    keys = SUPP_TABLES[label]
    assert len(lines) == 2 * len(keys), label
    for i, key in enumerate(keys):
        v = ROWS[key]
        for j, metric in enumerate(("pooled", "within")):
            _, cells = lines[2 * i + j]
            m = v[metric]
            expected = [
                m["delta"],
                _p(m["p_delong"]),
                *m["ci_cr2"],
                _p(m["p_cr2"]),
                *m["ci_years_seeds"],
                m["ratio_cr1_iid"],
                m["mde_cr2"],
                m["p_tost"],
            ]
            _check(_nums(cells[1:8]), expected, f"{label} {key} {metric}")
            if j == 0:
                assert cells[8].strip() == _verdict(v), (key, cells[8])


def test_supplement_models_table() -> None:
    rows = {k: v for k, v in table_rows(SUPP, "tab:refit_models").items() if k != "Model"}
    assert len(rows) == 18
    qnn = A3["auc"]["LSTM_QNN"]["pooled"]
    names = {
        "Climatology": "CLIM",
        "Random forest": "RF",
        "XGBoost": "XGB",
        "Standalone LSTM": "PureLSTM",
        "LSTM+QNN": "LSTM_QNN",
        "LSTM+QTL": "QTL_FIXED",
        "Linear-4D": "CTRL_LINEAR4D",
        "Fourier-1": "FOURIER1",
        "Fourier-2": "FOURIER2",
        "Fourier-3": "FOURIER3",
        "Fourier-4": "FOURIER4",
        "Full Fourier-1": "FOURIER_FULL1",
        "Full Fourier-2": "FOURIER_FULL2",
        "Full Fourier-4": "FOURIER_FULL4",
        "Frozen random circuit": "FROZEN_RANDOM",
        "Frozen zero-angle circuit": "FROZEN_IDENTITY",
        "QTL-classical": "QTL_CLASSICAL",
        "QTL tensor-81": "QTL_TENSOR1",
    }
    assert set(rows) == set(names)
    for label, key in names.items():
        a = A3["auc"][key]
        exp = (
            [a["pooled"], a["within"], a["pooled"] - qnn]
            if key == "CLIM"
            else [a["pooled"], a["pooled_sd"], a["within"], a["within_sd"], a["pooled"] - qnn]
        )
        _check(_nums(rows[label]), exp, label)


def test_supplement_search_table() -> None:
    rows = {k: v for k, v in table_rows(SUPP, "tab:refit_search").items() if k != "Model"}
    names = {
        "Standalone LSTM": "PureLSTM",
        "LSTM+QNN": "LSTM_QNN",
        "LSTM+QTL": "QTL_FIXED",
        "Linear-4D": "CTRL_LINEAR4D",
        "Fourier-1": "FOURIER1",
        "Fourier-2": "FOURIER2",
        "Fourier-3": "FOURIER3",
        "Fourier-4": "FOURIER4",
        "Full Fourier-1": "FOURIER_FULL1",
        "Full Fourier-2": "FOURIER_FULL2",
        "Full Fourier-4": "FOURIER_FULL4",
    }
    assert set(rows) == set(names)
    for label, m in names.items():
        sr, fi = load(f"refit_v3/search_{m}.json"), load(f"refit_v3/final_{m}.json")
        c = sr["selected"]["params"]
        ep = [f["starts"][f["start_chosen"]]["epochs_run"] for f in fi["fits"]]
        cells = rows[label]
        assert numbers(cells[0])[0].matches(c["lr"]), label
        assert f"{c['wd']:.1e}".replace("e-0", "e-") == cells[1].strip(), label
        assert [numbers(x)[0].value for x in cells[2:5]] == [c["epochs"], c["patience"], c["batch"]], label
        assert numbers(cells[5])[0].matches(sr["selected"]["mean_val_auc"]), label
        assert cells[6].strip() == f"{min(ep)}--{max(ep)}", label
    qnn = load("refit_v3/final_LSTM_QNN.json")
    ep = [f["starts"][f["start_chosen"]]["epochs_run"] for f in qnn["fits"]]
    assert (min(ep), max(ep), qnn["setting"]["epochs"]) == (36, 62, 200)
    # 2026-12-13: the main-text Limitations no longer repeat it (Sec. 7.1 keeps the epoch-range caveat); S3.2 states it
    in_text(SUPP_TEXT, "and stopped after 36--62 epochs")


def test_supplement_brier_table() -> None:
    rows = {k: v for k, v in table_rows(SUPP, "tab:refit_brier").items() if k != "Model"}
    b = A3["brier"]
    _check(_nums(rows["Climatology"]), [A3["auc"]["CLIM"]["pooled"], b["clim_raw"], b["clim_platt"], 0], "clim")
    names = {
        "Random forest": "RF",
        "XGBoost": "XGB",
        "Standalone LSTM": "PureLSTM",
        "Linear-4D": "CTRL_LINEAR4D",
        "LSTM+QNN": "LSTM_QNN",
        "LSTM+QTL": "QTL_FIXED",
    }
    for label, k in names.items():
        x = b["models"][k]
        _check(
            _nums(rows[label]),
            [
                A3["auc"][k]["pooled"],
                x["brier_raw"],
                x["brier_platt"],
                x["bss_vs_platt_clim"],
                *x["ci_cr2"],
                x["p_cr2"],
            ],
            label,
        )
    worse = sorted(k for k, x in b["models"].items() if x["ci_cr2"][0] > 0)
    assert worse == ["CTRL_LINEAR4D", "LSTM_QNN", "QTL_FIXED", "XGB"]
    ps = [b["models"][k]["p_cr2"] for k in worse]
    assert (round(min(ps), 3), round(max(ps), 3)) == (0.002, 0.048)
    bss = [x["bss_vs_platt_clim"] for x in b["models"].values()]
    assert (round(max(bss), 3), round(min(bss), 3)) == (-0.006, -0.047)
    in_text(
        MAIN_TEXT,
        "The resulting Brier skill scores are $-0.006$ to $-0.047$",
        "(CR2 $p=0.002\\text{--}0.048$)",
        "In uncorrected secondary comparisons, the difference is resolved for four of them",
    )


def test_supplement_archived_comparison() -> None:
    rows = {k: v for k, v in table_rows(SUPP, "tab:refit_vs_archived").items() if k not in ("Model", "Difference")}
    names = {
        "Random forest": "RF",
        "XGBoost": "XGB",
        "Standalone LSTM": "PureLSTM",
        "LSTM+QNN": "LSTM_QNN",
        "LSTM+QTL": "QTL_FIXED",
        "Linear-4D": "CTRL_LINEAR4D",
        "Fourier-1": "FOURIER1",
        "Fourier-2": "FOURIER2",
        "Fourier-3": "FOURIER3",
        "Fourier-4": "FOURIER4",
        "Full Fourier-1": "FOURIER_FULL1",
        "Full Fourier-2": "FOURIER_FULL2",
        "Frozen random circuit": "FROZEN_RANDOM",
        "Frozen zero-angle circuit": "FROZEN_IDENTITY",
        "QTL-classical": "QTL_CLASSICAL",
        "QTL tensor-81": "QTL_TENSOR1",
    }
    for label, k in names.items():
        x = E69["models"][k]
        _check(_nums(rows[label][:4]), [x["archived"], x["refit"], x["delta"], *x["ci95_year_block"]], label)
    moved = {k: abs(v["delta"]) for k, v in E69["models"].items()}
    assert (
        max(v for k, v in moved.items() if k != "FROZEN_RANDOM") < 0.006 and round(moved["FROZEN_RANDOM"], 3) == 0.015
    )
    in_text(MAIN_TEXT, "shifted by less than 0.006", "rose by 0.015")
    fam = {
        "RF - XGBoost": "RF-XGB",
        "RF - LSTM": "RF-PureLSTM",
        "XGBoost - LSTM": "XGB-PureLSTM",
        "RF - LSTM+QNN": "RF-LSTM_QNN",
        "Linear-4D - LSTM+QNN": "CTRL_LINEAR4D-LSTM_QNN",
        "LSTM - LSTM+QNN": "PureLSTM-LSTM_QNN",
    }
    for label, k in fam.items():
        a, r = E69["families"]["archived"][k], E69["families"]["refit_v3"][k]
        _check(_nums(rows[label]), [a["delta"], a["p_cr2"], r["delta"], _p(r["p_cr2"])], label)
    assert E69["n_common"] == 529 and E69["n_refit"] == 533


# ------------------------------------------------------------------ planted signals (main text, Table 4)
def test_teacher_table() -> None:
    uniq: dict[tuple, dict] = {}
    for r in T3["configs"].values():
        uniq.setdefault((r["teacher"], r["target"], r["draw"]), r)
    sig = sorted(
        [r for r in uniq.values() if r["teacher"] is not None], key=lambda r: (r["teacher"], r["target"], r["draw"])
    )
    null = sorted([r for r in uniq.values() if r["teacher"] is None], key=lambda r: r["draw"])
    assert len(sig) == T3["n_signal_configs"] == 10 and len(null) == 2
    rows = [(k, v) for k, v in table_rows(SUPP, "tab:teacher_main").items() if k.startswith(("Teacher", "Null"))]
    assert len(rows) == 12
    heads = ("LINEAR4D", "FOURIER2", "FOURIER_FULL1", "FOURIER_FULL4")
    above = dict.fromkeys(heads, 0)
    below = dict.fromkeys(heads, 0)
    for (label, cells), r in zip(rows, sig + null, strict=True):
        exp = ([r["oracle_auc_test"]] if r["teacher"] is not None else []) + [r["auc"]["CIRCUIT"]]
        exp += [r["auc"][h] for h in heads]
        _check(_nums(cells), exp, label)
        for c, h in zip(cells[-4:], heads, strict=True):
            con = r["contrasts"][f"CIRCUIT-{h}"]
            assert ("downarrow" in c) == (con["resolved"] and con["delta"] > 0), (label, h)
            assert ("uparrow" in c) == (con["resolved"] and con["delta"] < 0), (label, h)
            if r["teacher"] is not None and con["resolved"]:
                (above if con["delta"] > 0 else below)[h] += 1
            if r["teacher"] is None:
                assert not con["resolved"], (label, h)
    assert above == {"LINEAR4D": 4, "FOURIER2": 0, "FOURIER_FULL1": 0, "FOURIER_FULL4": 0}
    assert below == {"LINEAR4D": 0, "FOURIER2": 5, "FOURIER_FULL1": 10, "FOURIER_FULL4": 5}
    assert all(v == 0 for v in T3["recovery_counts"].values())
    in_text(
        MAIN_TEXT,
        "The circuit is resolved above \\texttt{Linear-4D} in 4 of the 10 configurations and never below it",
        "\\texttt{Fourier-2} is resolved above the circuit in 5 configurations, \\texttt{Full Fourier-4} in 5, and "
        "\\texttt{Full Fourier-1} in all 10",
        "No head recovered 90\\,\\% of the oracle's margin for any teacher",
        "it was never resolved above a Fourier control, so these signals cannot serve as a positive control",
    )
    in_text(SUPP_TEXT, "None of the 50 head--configuration pairs met the criterion")


# ------------------------------------------------------------------ running text
def test_running_text_numbers() -> None:
    nb = A3["noise_budget"]
    shares = [nb[m]["share_iid"] for m in ("XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED")]
    shares += [nb[m]["share_block"] for m in ("XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED")]
    # the shares of the run (s2 + SE1^2) are kept in analysis.json; the paper prints those of exp89, which do not count
    # a seed's own case-level errors twice (tests/manuscript/test_noise_budget_paired.py)
    assert (round(100 * min(shares)), round(100 * max(shares))) == (11, 23)
    nb89 = load("local_exp89_noise_budget_paired.json")["single_model"]
    iid = [nb89[m]["iid"]["share_1"] for m in ("RF", "XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED")]
    blk = [nb89[m]["block"]["share_1"] for m in ("RF", "XGB", "PureLSTM", "LSTM_QNN", "QTL_FIXED")]
    assert (round(100 * min(iid), 1), round(100 * max(iid), 1)) == (2.0, 27.2)
    assert (round(100 * min(blk), 1), round(100 * max(blk), 1)) == (1.7, 22.2)
    in_text(
        MAIN_TEXT,
        "the seed share is 2\\,\\% for random forest and 12--27\\,\\% for the other models, depending on how the "
        "sampling error is estimated",
        "\\textbf{15.8\\,\\%} / 12.1\\,\\%",
        "\\textbf{27.2\\,\\%} / 22.2\\,\\%",
        "2.0--27.2\\,\\% under DeLong SEs and 1.7--22.2\\,\\% under year-block SEs",
    )
    fam = A3["families"]
    lstm_based = [
        fam["hybrid"]["CTRL_LINEAR4D-LSTM_QNN"],
        fam["hybrid"]["PureLSTM-LSTM_QNN"],
        *fam["interface"].values(),
    ]
    assert (
        round(min(v["pooled"]["mde_cr2"] for v in lstm_based), 3),
        round(max(v["pooled"]["mde_cr2"] for v in lstm_based), 3),
    ) == (0.010, 0.019)
    allp = [v for f in fam.values() for v in f.values()]
    assert (
        round(min(v["pooled"]["mde_delong"] for v in allp), 3),
        round(max(v["pooled"]["mde_delong"] for v in allp), 3),
    ) == (0.010, 0.029)
    assert (
        round(min(v["within"]["mde_cr2"] for v in allp), 3),
        round(max(v["within"]["mde_cr2"] for v in allp), 3),
    ) == (0.016, 0.039)
    # 2026-12-17 review: Sec. 6.4 gives one MDE range over both metrics (the pooled and within ranges are checked above)
    in_text(MAIN_TEXT, "so the MDEs are 0.010--0.039 AUC")
    inter = fam["interface"]
    within_margin = [v["within"]["smallest_margin"] for v in inter.values()]
    assert (round(min(within_margin), 3), round(max(within_margin), 3)) == (0.013, 0.026)
    eq_pooled = sorted(k for k, v in inter.items() if v["pooled"]["p_tost"] < 0.05)
    assert eq_pooled == ["FOURIER3-LSTM_QNN", "FOURIER_FULL2-LSTM_QNN"] and not any(
        v["equivalent"] for v in inter.values()
    )
    in_text(MAIN_TEXT, "(TOST $p=0.039$ and $0.025$)", "the smallest margins the data would accept are 0.013--0.026")
    fr = A3["secondary"]["LSTM_QNN-FROZEN_RANDOM"]["pooled"]
    assert round(fr["p_tost"], 3) == 0.012 and round(fr["p_cr2"], 2) == 0.74
    clim = A3["vs_climatology"]
    others = [clim[k] for k in clim if k != "RF-CLIM"]
    assert (
        round(-max(v["pooled"]["delta"] for v in others), 3),
        round(-min(v["pooled"]["delta"] for v in others), 3),
    ) == (0.018, 0.029)
    assert (
        round(-max(v["within"]["delta"] for v in others), 3),
        round(-min(v["within"]["delta"] for v in others), 3),
    ) == (0.026, 0.041)
    in_text(MAIN_TEXT, "All other learned models trail by 0.018--0.029 pooled and 0.026--0.041 within")
    # 2026-12-12: the main text gives the evidence for 'no learned model above the climatology' itself
    assert len(clim) == 6 and all(v[m]["delta"] < 0 for v in clim.values() for m in ("pooled", "within"))
    assert round(-clim["RF-CLIM"]["pooled"]["delta"], 3) == 0.002
    assert (
        "The six models compared with it all score lower on both metrics, random forest by 0.002 pooled and the "
        "others by 0.018--0.029" not in MAIN_TEXT  # 2026-12-19: Sec. 6.5 moved to S (app:verdicts)
    )
    assert "none is resolved above a month$\\times$station climatology" in MAIN_TEXT
    loss = [A3["auc"][m]["pooled"] - A3["auc"][m]["within"] for m in A3["auc"] if m != "CLIM"]
    assert (round(min(loss), 3), round(max(loss), 3)) == (0.020, 0.030)
    in_text(MAIN_TEXT, "of every learned model is 0.020--0.030 lower than its pooled AUC")
    assert json.loads((RES / "refit_v3" / "audit_analysis.json").read_text(encoding="utf-8"))["passed"]
    for phase in ("trees", "search", "final", "teacher", "teacher_interrupted", "analysis"):
        assert load(f"refit_v3/audit_{phase}.json")["passed"], phase
    in_text(SUPP_TEXT, "All six audits passed")


# ------------------------------------------------------------------ joint-p Holm sensitivity (exp70) and wording
def test_joint_holm_sensitivity() -> None:
    """Holm on max(p_pooled, p_within) resolves nothing, like the deposited per-metric rule."""
    e70 = load("local_exp70_joint_holm.json")
    assert e70["changed"] == []
    fam = e70["families"]
    assert not any(v["resolved_joint_holm"] for f in fam.values() for v in f.values())
    for f, rows in A3["families"].items():
        for k, v in rows.items():
            p, w = v["pooled"], v["within"]
            same = (p["delta"] > 0) == (w["delta"] > 0)
            assert fam[f][k]["p_joint"] == (max(p["p_cr2"], w["p_cr2"]) if same else 1.0), k
    assert round(fam["classical"]["RF-XGB"]["p_joint"], 3) == 0.020 and round(0.05 / 3, 3) == 0.017
    assert round(fam["hybrid"]["RF-LSTM_QNN"]["p_joint"], 3) == 0.063
    assert round(fam["interface"]["FOURIER_FULL1-LSTM_QNN"]["p_joint"], 3) == 0.116 and round(0.05 / 8, 3) == 0.006
    in_text(
        MAIN_TEXT,
        "the joint $p$-value of 0.020 exceeds the first Holm threshold of $0.05/3 = 0.017$",
        "guarantees a family-wise error rate of at most $2\\alpha$",
    )
    in_text(
        SUPP_TEXT,
        "The smallest joint $p$-values are 0.020 for random forest against XGBoost (first Holm "
        "threshold 0.017) and 0.063 for random forest against \\texttt{LSTM+QNN}. In the interface family, the "
        "smallest is 0.116 (Full Fourier-1 against the circuit; threshold 0.006)",
    )


def test_corrected_interpretations() -> None:
    qnn, qtl = ROWS["RF-LSTM_QNN"], ROWS["RF-QTL_FIXED"]
    assert qnn["within"]["delta"] > qnn["pooled"]["delta"] and qnn["within"]["se_cr2"] > qnn["pooled"]["se_cr2"]
    assert round(qnn["within"]["delta"], 3) == 0.026
    assert qtl["pooled"]["p_cr2"] < 0.05 and qtl["within"]["p_cr2"] < 0.05
    assert (round(qtl["pooled"]["delta"], 3), round(qtl["pooled"]["p_cr2"], 3)) == (0.026, 0.002)
    assert (round(qtl["within"]["delta"], 3), round(qtl["within"]["p_cr2"], 3)) == (0.029, 0.010)
    in_text(MAIN_TEXT, "on both metrics ($+0.026$ pooled and $+0.029$ within stations")
    for gone in (
        "behaves alike",
        "rested on separating stations",
        "harder to train to its own function class",
        "the gap is one of optimisation rather than expressivity",
        "while every null verdict held",
        "Resolved for these models",
        "resolve differences of 0.010--0.027",
    ):
        assert gone not in MAIN_TEXT, gone
    in_text(
        MAIN_TEXT,
        # 2026-12-12: 'below Full Fourier-1 in all ten configurations' is printed in S only ('in all 10', above)
        "it was never resolved above a Fourier control",
        "As trained: resolved before Holm only. Procedure: not resolved",
    )
    w = [v["within"]["mde_cr2"] for f in A3["families"].values() for v in f.values()]
    assert (round(min(w), 3), round(max(w), 3)) == (0.016, 0.039)
    abstract = MAIN_TEXT.split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    p = [v["pooled"]["mde_cr2"] for f in A3["families"].values() for v in f.values()]
    assert (round(min(p + w), 3), round(max(p + w), 3)) == (0.010, 0.039)  # pooled and within ranges of Sec. 6.4
    assert "0.010--0.039" not in abstract and "so the MDEs are 0.010--0.039 AUC" in MAIN_TEXT
    vc = {k: [v[k]["mde_cr2"] for v in A3["vs_climatology"].values()] for k in ("pooled", "within")}
    ranges = [round(f(vc[k]), 3) for k in ("pooled", "within") for f in (min, max)]
    assert ranges == [0.032, 0.043, 0.038, 0.059]
    assert "no learned model was resolved above climatology" in abstract
    in_text(MAIN_TEXT, "0.032--0.043 AUC pooled and 0.038--0.059 within stations")
    adv = {k: -min(v[k]["ci_cr2"][0] for v in A3["families"]["interface"].values()) for k in ("pooled", "within")}
    assert (round(adv["pooled"], 3), round(adv["within"], 3)) == (0.015, 0.021)
    # 2026-12-21 review: an interval limit is not a deterministic bound
    in_text(MAIN_TEXT, "leave room for an advantage of up to 0.015 AUC pooled and 0.021 within stations")
    # 2026-12-17 review: the pooled 0.010-0.027 is stated in the Introduction; Sec. 6.4 gives the range over both metrics
    in_text(MAIN_TEXT, "to 0.010--0.027 in pooled AUC")


# ------------------------------------------------------------------ pilot quoted as a diagnostic
def test_pilot_diagnostic() -> None:
    q = json.loads((RES / "json" / "results_exp64_circuit_budget_pilot.json").read_text(encoding="utf-8"))["summary"]
    assert round(q["CIRCUIT|warm"]["auc_mean"], 3) == 0.847
    ff1 = [round(q[f"FOURIER_FULL1|{b}"]["auc_mean"], 3) for b in ("base", "long")]
    assert ff1 == [0.775, 0.777]
    in_text(MAIN_TEXT, "reached a mean test AUC of 0.847, against 0.775--0.777 for Full Fourier-1")


# ------------------------------------------------------------------ archive integrity
def test_refit_manifest_matches_files() -> None:
    """Every file listed in results/refit_v3/MANIFEST.sha256 has the listed hash (written with CRLF on Windows)."""
    import hashlib

    root = RES / "refit_v3"
    text = (root / "MANIFEST.sha256").read_text(encoding="utf-8-sig")
    entries = [ln.split(None, 1) for ln in text.splitlines() if ln.strip() and not ln.startswith("run start ")]
    assert len(entries) > 100
    for digest, name in entries:
        raw = (root / name.strip()).read_bytes()
        crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        assert digest in {hashlib.sha256(raw).hexdigest(), hashlib.sha256(crlf).hexdigest()}, name


def test_multiplicity_contrast_with_eupp_plan() -> None:
    """The precipitation plan used per-metric Holm (refit section); the opening contrasts it with the EUPPBench plan."""
    refit = MAIN_TEXT.split("\\label{sec:architectures}")[1].split("\\label{sec:budget}")[0]
    # 2026-12-14 review: the deposited per-metric rule is presented as the confirmatory one, the joint test as later
    # 2026-12-17 review: shorter; the opening states that the verdicts are exploratory
    assert "It applied Holm to each metric separately, and under that rule no comparison is resolved" in refit
    assert "adopted after these results$^\\dagger$" in refit
    opening = MAIN_TEXT.split("\\label{sec:casestudy}")[1].split("\\label{sec:data}")[0]
    assert "Its verdicts are exploratory: the deposited plan was written knowing an earlier analysis" in opening
    assert "no tested grouping reaches the 93\\,\\% coverage of item 3" in opening
