"""Sign-flip test and conditional coverage (exp76): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_TEXT, load
from _latex import numbers, table_rows

R = load("local_exp76_sign_flip_conditional.json")
JK = load("local_exp88_jackknife_refit.json")  # delete-one-year jackknife, added after the results
A3 = load("refit_v3/analysis.json")
NAMES = {
    "RF": "RF",
    "XGB": "XGBoost",
    "PureLSTM": "LSTM",
    "LSTM_QNN": "LSTM+QNN",
    "CTRL_LINEAR4D": "Linear-4D",
    "FOURIER1": "Fourier-1",
    "FOURIER2": "Fourier-2",
    "FOURIER3": "Fourier-3",
    "FOURIER4": "Fourier-4",
    "FOURIER_FULL1": "Full Fourier-1",
    "FOURIER_FULL2": "Full Fourier-2",
    "FOURIER_FULL4": "Full Fourier-4",
}


def test_table() -> None:
    declared = {k for f in A3["families"].values() for k in f}
    assert set(R["contrasts"]) == declared and len(declared) == 13
    rows = table_rows(SUPP, "tab:sign_flip")
    for key, v in R["contrasts"].items():
        a, b = key.split("-")
        cells = rows[f"{NAMES[a]} - {NAMES[b]}"]
        jk = JK["contrasts"][key]
        expected = [
            x
            for m in ("pooled", "within")
            for x in (v[m]["p_cr2"], v[m]["p_sign_flip"], v[m]["p_always_floored"], jk[m]["p_jackknife"])
        ]
        assert len(cells) == len(expected)
        for cell, e in zip(cells, expected, strict=True):
            n = numbers(cell)[0]
            assert (n.value == 0.001 and "<" in cell and e < 0.0005) or n.matches(e), (key, cell, e)


def test_claims() -> None:
    assert R["changed_by_sign_flip"] == [] and R["changed_by_always_flooring"] == ["RF-XGB/within"]
    assert round(R["max_abs_p_difference"], 3) == 0.013
    assert "largest difference between their $p$-values is 0.013" in SUPP_TEXT  # moved to S4.2 in the restructuring
    floored = R["contrasts"]["RF-XGB"]["within"]["p_always_floored"]
    assert round(floored, 3) == 0.051
    # 2026-12-14 review: 0.051 is CR2 with its SE floored at the DeLong one (the DeLong test gives 0.035); it left the
    # main text with the floor, and S says what it is
    assert "With its standard error floored at the DeLong one, its within-station $p$-value would be 0.051" in SUPP_TEXT
    assert "0.051" not in MAIN_TEXT.split("\\section*{Author Contributions}")[0]
    assert "($p$ from 0.020 to 0.051)" in SUPP_TEXT
    nt = R["normal_theory"]
    assert round(nt["nu"], 1) == 15.9 and round(nt["q05_se_ratio"], 2) == 0.70
    assert round(nt["coverage"]["0.72"], 2) == 0.83 and round(nt["coverage"]["0.59"], 2) == 0.75
    # moved to the supplement in the 2026-12-04 cuts; the main text keeps the conclusion
    assert "but 0.83 when the standard error is at most 0.72 times its true value" in SUPP_TEXT
    assert "CR2 undercovers when its standard error is small by chance (0.78--0.90 in simulated test sets" in MAIN_TEXT
    ind = table_rows(SUPP, "tab:cancellation_sim")["Independent"]
    assert [numbers(c)[0].value for c in ind[3:5]] == [0.841, 0.740]
    assert "coverages of 0.841 and 0.740" in SUPP_TEXT


def test_jackknife_claims() -> None:
    assert set(JK["contrasts"]) == set(R["contrasts"]) and JK["df"] == 18
    assert JK["changed_at_5pct"] == []
    for key, v in JK["contrasts"].items():
        for m in ("pooled", "within"):
            assert v[m]["p_cr2"] == R["contrasts"][key][m]["p_cr2"]
    diff = max(abs(v[m]["p_jackknife"] - v[m]["p_cr2"]) for v in JK["contrasts"].values() for m in ("pooled", "within"))
    assert round(diff, 3) == 0.006
    assert (
        "It changes no decision at the 5\\,\\% level, and its $p$-values differ from those of CR2 by at most 0.006"
        in SUPP_TEXT
    )
    assert "Delete-one-year jackknife for the declared comparisons" in SUPP_TEXT.split("\\label{tab:deviations}")[1]


def test_every_unplanned_analysis_is_listed() -> None:
    table = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    for ref in ("tab:cr2_seeds", "app:joint_proof", "tab:within_cal", "tab:hc_cal", "app:sign_flip", "tab:mde_decomp"):
        assert ref in table, ref
    for item in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix"):
        assert f"\n{item} &" in table, item
