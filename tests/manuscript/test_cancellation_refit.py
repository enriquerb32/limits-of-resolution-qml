"""Within/cross-station decomposition on the refit (exp84): printed numbers follow the archive."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, in_text, load

R = load("local_exp84_cancellation_refit.json")


def _pct(x: float) -> int:
    return round(100 * x)


def test_rf_xgb_example() -> None:
    p, w = R["RF-XGB/pooled"], R["RF-XGB/within"]
    assert p["cross_station_term"] < 0 and w["cross_station_term"] < 0
    assert (_pct(p["cross_over_within"]), _pct(w["cross_over_within"])) == (-25, -1)
    assert (round(p["perm_p_lower"], 2), round(w["perm_p_lower"], 2)) == (0.22, 0.58)
    in_text(MAIN_TEXT, "Random Forest against XGBoost, ratios 0.74 and 0.81; permutation $p=0.22$")
    in_text(
        SUPP_TEXT,
        "is $-25$\\,\\% of the within-station term on the pooled AUC and $-1$\\,\\% on the within-station AUC",
        "in 22\\,\\% and 58\\,\\% of permutations",
    )


def test_other_contrasts_and_no_significant_cancellation() -> None:
    keys = [f"RF-{m}/{x}" for m in ("PureLSTM", "LSTM_QNN") for x in ("pooled", "within")]
    cross = [_pct(R[k]["cross_over_within"]) for k in keys]
    ps = [round(R[k]["perm_p_lower"], 2) for k in keys]
    assert (max(cross), min(cross)) == (-4, -27)
    assert (min(ps), max(ps)) == (0.14, 0.48)
    assert min(R[k]["perm_p_lower"] for k in R if "/" in k) > 0.1
    in_text(SUPP_TEXT, "the cross-station terms are $-4$\\,\\% to $-27$\\,\\% ($p=0.14$--0.48)")
