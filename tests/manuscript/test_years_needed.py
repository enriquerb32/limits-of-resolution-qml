"""Years needed for a target difference (exp77): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_ONLY_TEXT, SUPP_TEXT, load
from _latex import numbers, table_rows

R = load("local_exp77_years_needed.json")["contrasts"]
A3 = load("refit_v3/analysis.json")
ROWS = {
    "RF - XGBoost": "RF-XGB",
    "RF - LSTM": "RF-PureLSTM",
    "XGBoost - LSTM": "XGB-PureLSTM",
    "RF - LSTM+QNN": "RF-LSTM_QNN",
    "Linear-4D - LSTM+QNN": "CTRL_LINEAR4D-LSTM_QNN",
    "LSTM - LSTM+QNN": "PureLSTM-LSTM_QNN",
}


def test_table() -> None:
    rows = {k: v for k, v in table_rows(SUPP, "tab:years_needed").items() if k in ROWS}
    assert set(rows) == set(ROWS)
    for name, key in ROWS.items():
        expected = [
            [R[key][m]["years"][t][q] for q in ("point", "low", "high")]
            for m in ("pooled", "within")
            for t in ("0.01", "0.02")
        ]
        assert [[n.value for n in numbers(c)] for c in rows[name]] == expected, name


def test_inputs_are_the_refit() -> None:
    for fam in A3["families"].values():
        for key, v in fam.items():
            for m in ("pooled", "within"):
                assert R[key][m]["se_cr2"] == v[m]["se_cr2"] and R[key][m]["mde_19"] == v[m]["mde_cr2"]


def test_claims() -> None:
    y = {k: R[k]["pooled"]["years"] for k in ("RF-PureLSTM", "PureLSTM-LSTM_QNN")}
    lstm, qnn = y["RF-PureLSTM"], y["PureLSTM-LSTM_QNN"]
    assert (lstm["0.02"]["point"], lstm["0.01"]["point"]) == (34, 128)
    assert (qnn["0.02"]["point"], qnn["0.01"]["point"]) == (17, 60)
    assert "would take about 34 test years instead of 19. A difference of 0.01 would take about 128" in MAIN_TEXT
    assert "Between the LSTM and \\texttt{LSTM+QNN}, the numbers are 17 and 60" in MAIN_TEXT
    # "uncertain by a factor of about two"
    for v in (lstm, qnn):
        assert 1.6 < v["0.01"]["point"] / v["0.01"]["low"] < 2.5 and 1.6 < v["0.01"]["high"] / v["0.01"]["point"] < 2.5
    # "the within-station AUC needs more"
    assert all(
        v["within"]["years"][t]["point"] > v["pooled"]["years"][t]["point"]
        for v in R.values()
        for t in ("0.01", "0.02")
    )
    assert "tab:years_needed" in SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]


def test_planning_example() -> None:
    """Sec. 7.2 worked example: 600 cases in 20 groups (mean 30, CV 0.5), prevalence 0.41, AUC 0.68, r = 0.75."""
    from scipy import stats

    import benchres

    base = benchres.paired_mde_hanley_mcneil(600, auc=0.68, prevalence=0.41, rho=0.75)
    assert round(base, 3) == 0.045

    def deff(rho: float) -> float:  # step 2, Eldridge et al. (2006), as printed in the text
        return (1 + ((1 + 0.5**2) * 30 - 1) * rho) ** 0.5

    def tfac(nu: float) -> float:  # step 3
        return (stats.t.ppf(0.975, nu) + stats.t.ppf(0.80, nu)) / 2.80

    assert round(deff(0.05), 2) == 1.68
    assert all(round(tfac(nu), 2) == 1.07 for nu in (15.0, 16.0))
    mde = {r: base * deff(r) * tfac(15.5) for r in (0.02, 0.05, 0.10)}
    assert (round(mde[0.02], 2), round(mde[0.05], 2), round(mde[0.10], 2)) == (0.06, 0.08, 0.10)
    # 2026-12-18 cuts: the worked example moved to S (app:resolution); the main text keeps the two factors
    assert (
        "The MDE for independent rows is 0.045" in SUPP_ONLY_TEXT
        and "multiplies it by 1.68 and the CR2 factor by 1.07 ($\\nu\\approx15$--16)" in SUPP_ONLY_TEXT
        and "resolves about 0.08 AUC, or 0.06--0.10 for $\\rho$ between 0.02 and 0.10" in SUPP_ONLY_TEXT
    )
    assert "(1.07 at $\\nu=15.9$)" in MAIN_TEXT
