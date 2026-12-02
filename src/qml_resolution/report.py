"""Former name of :mod:`benchres.report`; ``python -m qml_resolution.report`` runs the same command line."""

from benchres.report import *  # noqa: F403
from benchres.report import Assumptions, PairReport, compare_pair, holm, main, mde_t, power_t, report

__all__ = ["Assumptions", "PairReport", "compare_pair", "holm", "main", "mde_t", "power_t", "report"]

if __name__ == "__main__":
    raise SystemExit(main())
