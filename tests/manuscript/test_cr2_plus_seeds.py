"""CR2 with the seed variance on the refit contrasts (exp75), and the DeLong quantities moved to the supplement."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, in_text, load
from test_refit_v3 import MAIN_PAIRS, ROWS, _check, _nums, _p, _paired_rows

E = load("local_exp75_cr2_plus_seeds.json")
KINDS = ("ci_cr2", "ci_years_seeds", "ci_cr2_seeds")


def _excl(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def _listed() -> list[str]:
    return [k for k, v in E["contrasts"].items() if any(_excl(v[m][c]) for m in ("pooled", "within") for c in KINDS)]


def test_inputs_are_the_refit() -> None:
    for key, v in E["contrasts"].items():
        for m in ("pooled", "within"):
            assert v[m]["ci_cr2"] == ROWS[key][m]["ci_cr2"] and v[m]["ci_years_seeds"] == ROWS[key][m]["ci_years_seeds"]
    assert len(E["shared_seeds_left_out"]) == 3


def test_table() -> None:
    lines = _paired_rows("tab:cr2_seeds")
    keys = _listed()
    assert len(lines) == 2 * len(keys) == 20
    for i, key in enumerate(keys):
        for j, m in enumerate(("pooled", "within")):
            v = E["contrasts"][key][m]
            _check(_nums(lines[2 * i + j][1][1:]), [x for c in KINDS for x in v[c]], f"{key} {m}")


def test_claims() -> None:
    cells = {(k, m): v[m] for k, v in E["contrasts"].items() for m in ("pooled", "within")}
    more = [k for k, v in cells.items() if _excl(v["ci_years_seeds"]) and not _excl(v["ci_cr2_seeds"])]
    less = [k for k, v in cells.items() if not _excl(v["ci_years_seeds"]) and _excl(v["ci_cr2_seeds"])]
    assert sorted(more) == [("RF-PureLSTM", "pooled"), ("XGB-CLIM", "within")] and less == []
    width = [
        (v["ci_cr2_seeds"][1] - v["ci_cr2_seeds"][0]) - (v["ci_years_seeds"][1] - v["ci_years_seeds"][0])
        for v in cells.values()
    ]
    assert min(width) < 0 < max(width)  # each interval is the narrower one for some contrasts
    # 2026-12-17 review: stated once, in the note of tab:paired_ci; why it is conservative is in S (tab:cr2_seeds)
    in_text(MAIN_TEXT, "With the CR2 + seeds interval, no difference here is resolved for a training procedure")
    in_text(SUPP_TEXT, "without that double count, RF $-$ XGBoost would be resolved before Holm only")
    in_text(MAIN_TEXT, "Neither of the two comparisons is resolved on both metrics")


def test_procedure_verdicts() -> None:
    """With CR2 + seeds the verdicts about a training procedure are those of the years x seeds interval."""
    both = lambda v, c: all(_excl(v[m]["ci_cr2"]) and _excl(v[m][c]) for m in ("pooled", "within"))  # noqa: E731
    for k, v in E["contrasts"].items():
        assert both(v, "ci_years_seeds") == both(v, "ci_cr2_seeds") == bool(ROWS[k]["procedure_resolved"]), k
    assert not any(ROWS[k]["procedure_resolved"] for k in MAIN_PAIRS.values())
    in_text(MAIN_TEXT, "no difference here is resolved for a training procedure")


def test_claims_supplement() -> None:
    in_text(SUPP_TEXT, "The two intervals are not nested")


def test_delong_table() -> None:
    lines = _paired_rows("tab:paired_delong")
    assert len(lines) == 2 * len(MAIN_PAIRS)
    for i, (label, key) in enumerate(MAIN_PAIRS.items()):
        for j, m in enumerate(("pooled", "within")):
            first, c = lines[2 * i + j]
            assert first == (label if j == 0 else "")
            v = ROWS[key][m]
            expected = [*v["ci_years_seeds"], v["ratio_cr1_iid"], _p(v["p_delong"]), v["mde_delong"], v["mde_cr2"]]
            _check(_nums(c[1:]), expected, f"{label} {m}")
