"""Table of the two case studies side by side (Conclusions): every printed number follows the archives."""

from __future__ import annotations

import sys

from _archive import ROOT, TEX, load
from _latex import Printed, numbers, table_rows

sys.path.insert(0, str(ROOT / "scripts"))
import make_eupp_tables as eupp_tables  # noqa: E402

EUPP = load("local_exp80_eupp_analysis.json")
REFIT = load("refit_v3/analysis.json")
JOINT = load("local_exp70_joint_holm.json")["families"]
ROWS = table_rows(TEX, "tab:two_cases")
PRIMARY = ("classical", "hybrid")  # the two primary families of tab:paired_ci; the caption says so


def _cells(row: str) -> tuple[list[Printed], list[Printed]]:
    """Numbers of the EUPPBench and precipitation cells of a row, unsigned (``a--b`` reads as ``a``, ``-b``)."""
    eupp, precip = ROWS[row]
    return (
        [Printed(abs(n.value), n.decimals) for n in numbers(eupp)],
        [Printed(abs(n.value), n.decimals) for n in numbers(precip)],
    )


def _range_matches(printed: list[Printed], values: list[float]) -> bool:
    lo, hi = printed
    return lo.matches(min(values)) and hi.matches(max(values))


def test_design() -> None:
    e, p = _cells("Test cases")
    assert e[0].value == EUPP["n"] and p[0].value == REFIT["n_test"]
    e, p = _cells("Clusters")
    assert e[0].value == EUPP["weeks"] and p[0].value == REFIT["n_years"]
    assert "weeks" in ROWS["Clusters"][0] and "years" in ROWS["Clusters"][1]
    e, p = _cells("Degrees of freedom \\nu")
    eupp_df = {c[m]["df"] for c in EUPP["family"].values() for m in ("pooled", "within")}
    refit_df = {
        v[m]["df"] for f in REFIT["families"].values() for v in f.values() for m in ("pooled", "within")
    }
    assert all(e[0].matches(d) for d in eupp_df) and all(p[0].matches(d) for d in refit_df)


def test_resolution() -> None:
    eupp = list(EUPP["family"].values())
    prim = [v for f in PRIMARY for v in REFIT["families"][f].values()]
    both = ("pooled", "within")
    e, p = _cells("Cluster/iid ratio")
    assert _range_matches(e, [c[m]["ratio_cr1_iid"] for c in eupp for m in both])
    assert _range_matches(p, [v[m]["ratio_cr1_iid"] for v in prim for m in both])
    e, p = _cells("MDE (AUC)")
    assert _range_matches(e, [c[m]["mde"] for c in eupp for m in both])
    assert _range_matches(p, [v[m]["mde_cr2"] for v in prim for m in both])
    e, p = _cells("Observed |\\hat\\Delta| (AUC)")
    assert _range_matches(e, [abs(c[m]["delta"]) for c in eupp for m in both])
    assert _range_matches(p, [abs(v[m]["delta"]) for v in prim for m in both])


def test_verdicts() -> None:
    e, p = _cells("Resolved after Holm")
    assert [n.value for n in e] == [sum(c["resolved_after_holm"] for c in EUPP["family"].values()), len(EUPP["family"])]
    # all three declared families (3 + 3 + 8 contrasts), Holm on the joint p-value
    contrasts = [v for f in JOINT.values() for v in f.values()]
    assert [n.value for n in p] == [sum(v["resolved_joint_holm"] for v in contrasts), len(contrasts)]
    assert len(contrasts) == sum(len(f) for f in REFIT["families"].values())

    def robust(row: str) -> bool:
        """Resolved after Holm under the plan and under every score, cluster and season of tab:eupp_sens: each cell
        prints the verdict before Holm and the Holm-adjusted p-value, and R with p < 0.05 is resolved after Holm."""
        cells = row.split("\\\\")[0].split(" & ")[1:]

        def after_holm(cell: str) -> bool:
            label, p = cell.split()
            return label == "R" and (p == "$<$0.001" or float(p) < 0.05)

        return all(after_holm(c) for c in cells)

    # 2026-12-13: the row names the variants that score both methods alike (S9 has one that does not);
    # 2026-12-17: tab:eupp_sens moved to S, so the row points to Sec. 5, which lists those variants
    key = next(k for k in ROWS if k.startswith("Robust to every sensitivity check"))
    assert "sec:eupp" in key
    e, p = _cells(key)
    assert e[0].value == sum(robust(r) for r in eupp_tables.sensitivity(EUPP))
    assert ROWS[key][1].strip() == "--"
