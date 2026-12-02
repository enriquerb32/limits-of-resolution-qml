"""Write CR2 test cases and the package's values, for the comparison with clubSandwich (R) in CI.

Each case is a set of per-row influence values psi (centred, so they are the residuals of an intercept-only model)
with unequal clusters. For an intercept-only OLS fit on z = N psi, clubSandwich's CR2 standard error of the
intercept and its Satterthwaite degrees of freedom (working model: identity) equal the package's se_cr2 and its
Bell-McCaffrey df. Usage: python tests/external/cr2_fixture.py OUT_DIR
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from qml_resolution.resampling import _cluster_robust

ROOT = Path(__file__).resolve().parents[2]


def _case_study_sizes() -> np.ndarray:
    with (ROOT / "results" / "refit_v3" / "test_rows.csv").open(newline="", encoding="utf-8") as fh:
        years = [row["year"] for row in csv.DictReader(fh)]
    return np.unique(years, return_counts=True)[1]


def cases() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    layouts = {"random19_a": None, "random19_b": None, "random8": None, "case_study_533": _case_study_sizes()}
    for i, (name, sizes) in enumerate(layouts.items()):
        rng = np.random.default_rng(100 + i)
        if sizes is None:
            sizes = rng.integers(2, 60, size=8 if name == "random8" else 19)
        groups = np.repeat(np.arange(sizes.size), sizes)
        psi = rng.normal(size=groups.size) + 0.5 * rng.normal(size=sizes.size)[groups]
        out[name] = (groups, psi - psi.mean())
    return out


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    expected = {}
    for name, (groups, psi) in cases().items():
        res = _cluster_robust(0.0, psi, groups, se_iid=1.0)
        expected[name] = {"se_cr2": res.se_cr2, "df": res.df, "n": int(psi.size), "clusters": int(groups.max() + 1)}
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["z", "cluster"])
            w.writerows(zip((psi.size * psi).tolist(), groups.tolist(), strict=True))
    (out / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
    print(json.dumps(expected, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
