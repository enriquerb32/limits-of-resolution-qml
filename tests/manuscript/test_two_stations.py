"""Two-station sensitivity (exp82): printed numbers follow the archive, and no verdict changes."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, in_text, load

R = load("local_exp82_two_stations.json")
A3 = load("refit_v3/analysis.json")


def test_two_station_claims() -> None:
    assert (R["n"], R["years"], round(100 * R["share"], 1)) == (441, 19, 82.7)
    assert R["resolved_after_holm"] == [] and R["resolved_individually"] == ["RF-XGB"]
    for fam, rows in R["families"].items():
        for key, v in rows.items():
            assert v["verdict"] == A3["families"][fam][key]["verdict"], (fam, key)
    rx = R["families"]["classical"]["RF-XGB"]
    assert (round(rx["pooled"]["delta"], 3), round(rx["pooled"]["p_cr2"], 3)) == (0.014, 0.001)
    assert (round(rx["within"]["delta"], 3), round(rx["within"]["p_cr2"], 3)) == (0.015, 0.024)
    assert round(rx["p_joint_holm"], 3) == 0.072
    qnn = R["families"]["hybrid"]["RF-LSTM_QNN"]
    assert qnn["verdict"] == "metric-dependent"
    assert (round(qnn["pooled"]["p_cr2"], 3), round(qnn["within"]["p_cr2"], 3)) == (0.046, 0.071)
    assert not any(v["verdict"] == "resolved" for v in R["families"]["interface"].values())
    in_text(
        SUPP_TEXT,
        "on the 441 test cases of these two stations. These cases span all 19 calendar years",
        "($+0.014$ pooled, $p=0.001$; $+0.015$ within stations, $p=0.024$; Holm-adjusted joint $p=0.072$)",
        "($p=0.046$ pooled, $0.071$ within stations)",
    )
    in_text(MAIN_TEXT, "Alicante and Barcelona supply 82.7\\,\\% of the test cases")
    table = SUPP_TEXT.split("\\label{tab:deviations}")[1].split("\\end{table}")[0]
    assert "app:two_stations" in table
