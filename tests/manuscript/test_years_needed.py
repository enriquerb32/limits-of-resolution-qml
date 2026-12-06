"""Years needed for a target difference (exp77): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP, SUPP_TEXT, load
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
