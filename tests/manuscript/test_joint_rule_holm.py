"""The two-metric rule and Holm under partial nulls and opposite signs (exp102, review of 2026-12-21)."""

from __future__ import annotations

from _archive import MAIN_TEXT, SUPP_TEXT, in_text, load

D = load("local_exp102_joint_rule_holm.json")
R = D["rows"]
ALL = [b for r in R for b in r["by_size"].values()]
BEFORE = [(c, v) for r in R for c, v in r["before_correction"].items()]
NAMES = {
    "null": "Complete null",
    "partial": "Partial nulls",
    "opposite": "Opposite signs",
    "concordant": "Both nonzero, same sign",
    "mixed": "Mixed",
}


def _rg(v: list[float]) -> str:
    a, b = f"{min(v):.3f}", f"{max(v):.3f}"
    return a if a == b else f"{a}--{b}"


def test_design() -> None:
    assert len(R) == 20 and all(r["reps"] == 4000 and r["redrawn_single_class"] == 0 for r in R)
    assert D["config"]["sizes"] == [3, 5, 8, 15] and D["config"]["design_difference"] == 0.02
    for sc in D["truth"].values():
        for c, t in sc["configs"].items():
            assert abs(t["pooled_mc"] - t["target"][0]) < 0.0015, c
            assert abs(t["within_analytic"] - t["target"][1]) < 0.0005, c


def test_table() -> None:
    for fam, name in NAMES.items():
        for m in ("3", "15"):
            bs = [r["by_size"][m] for r in R if r["family"] == fam]

            def f(k: str, q: str, bs: list[dict] = bs) -> str:
                return _rg([b[k][q] for b in bs]) if bs[0][k][q] is not None else "--"

            row = (
                f"{name} & {bs[0]['configs']} & {m} & {f('holm', 'fwer')} & {f('holm', 'any_wrong_sign')} & "
                f"{f('bonferroni', 'any_wrong')} & {f('none', 'any_wrong')} & {f('holm', 'power')} & {f('none', 'power')} \\\\"
            )
            assert row in SUPP_TEXT, row


def test_text() -> None:
    assert max(b["holm"]["any_wrong"] for b in ALL) <= 0.026
    assert max(b["holm"]["any_wrong"] - b["bonferroni"]["any_wrong"] for b in ALL) <= 0.002
    m15 = [r["by_size"]["15"]["none"]["any_wrong"] for r in R if r["family"] in ("null", "partial")]
    assert (round(min(m15), 2), round(max(m15), 2)) == (0.17, 0.25)
    n = [v["resolved_pos"] + v["resolved_neg"] for c, v in BEFORE if c == "N"]
    pq = [v["resolved_pos"] + v["resolved_neg"] for c, v in BEFORE if c in "PQ"]
    assert (round(min(n) * 100, 1), round(max(n) * 100, 1)) == (1.9, 2.7)
    assert (round(min(pq) * 100, 1), round(max(pq) * 100, 1)) == (2.0, 4.2)
    wrong = [v["resolved_neg"] for c, v in BEFORE if c in "PQT"] + [v["resolved_pos"] for c, v in BEFORE if c == "U"]
    wrong += [v["resolved_pos"] + v["resolved_neg"] for c, v in BEFORE if c == "D"]
    assert max(wrong) <= 0.006
    power = [b["none"]["power"] for b in ALL if b["none"]["power"] is not None]
    assert (round(min(power), 2), round(max(power), 2)) == (0.11, 0.19)
    in_text(
        SUPP_TEXT,
        "in 1.9--2.7\\,\\% of replications under the complete null and in 2.0--4.2\\,\\% when one difference is zero",
        "in more than 2.6\\,\\% of replications; without correction, families of 15 did so in 17--25\\,\\%",
        "Bonferroni gave almost the same rates (at most 0.002 lower)",
        "With a power of 11--19\\,\\% per comparison",
    )


def test_main_sentence() -> None:
    assert max(b["holm"]["any_wrong"] for b in ALL) <= 0.026
    in_text(
        MAIN_TEXT,
        "In simulated families of 3--15 comparisons$^\\dagger$, Holm kept false resolutions and wrong signs within 2.6\\,\\%.",
    )
