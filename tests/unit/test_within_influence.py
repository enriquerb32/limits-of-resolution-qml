"""Influence values of the within-stratum AUC: numerical derivative and delete-one-cluster jackknife.

The within-stratum AUC is a ratio of pair sums, W(w) = sum_s sum_{i in P_s, j in N_s} w_i w_j K_ij / sum_s sum w_i w_j,
with case weights w (all 1 for the data) and K_ij = 1[s_i > s_j] + 0.5 * 1[s_i = s_j], averaged over seeds. Its
derivative with respect to w_i at w = 1 is the influence value used by CR2. The reference below computes W(w) by
brute force over pairs, shares no code with the package, and differentiates it by central differences. On the
refit data, the CR2 standard error of every declared contrast is then compared with the delete-one-year jackknife.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from benchres import cluster_robust_within_delta, within_auc
from benchres.resampling import _within_components

ROOT = Path(__file__).resolve().parents[2]
REFIT = ROOT / "results" / "refit_v3"


def _weighted_within(y: np.ndarray, s: np.ndarray, strata: np.ndarray, w: np.ndarray) -> float:
    """Seed-mean within-stratum AUC with case weights, by brute force over pairs."""
    num, den = np.zeros(s.shape[0]), 0.0
    for g in np.unique(strata):
        pos = np.flatnonzero((strata == g) & (y == 1))
        neg = np.flatnonzero((strata == g) & (y == 0))
        ww = np.outer(w[pos], w[neg])
        k = (s[:, pos, None] > s[:, None, neg]) + 0.5 * (s[:, pos, None] == s[:, None, neg])
        num += (k * ww).sum(axis=(1, 2))
        den += ww.sum()
    return float((num / den).mean())


@pytest.mark.parametrize("seed", [0, 1])
def test_influence_values_are_the_derivative_of_the_weighted_statistic(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, seeds = 160, 3
    strata = rng.choice(np.array(["a", "b", "c"]), size=n, p=[0.6, 0.3, 0.1])
    base = {"a": 0.5, "b": 0.3, "c": 0.4}
    y = (rng.random(n) < np.vectorize(base.get)(strata)).astype(int)
    s = np.round(y + rng.normal(size=(seeds, n)), 1)  # rounding creates ties
    w_auc, psi, _ = _within_components(y.astype(bool), s, strata)
    assert w_auc == pytest.approx(_weighted_within(y, s, strata, np.ones(n)), abs=1e-12)
    h = 1e-6
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        num = (_weighted_within(y, s, strata, 1 + e) - _weighted_within(y, s, strata, 1 - e)) / (2 * h)
        assert psi[i] == pytest.approx(num, abs=1e-8), i


def _refit() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    with (REFIT / "test_rows.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r["y_te"]) for r in rows])
    stations = np.array([r["ciudad"] for r in rows])
    years = np.array([int(r["year"]) for r in rows])
    names = ["PureLSTM", "LSTM_QNN", "CTRL_LINEAR4D", *[f"FOURIER{k}" for k in (1, 2, 3, 4)]]
    names += ["FOURIER_FULL1", "FOURIER_FULL2", "FOURIER_FULL4"]
    p = {m: np.load(REFIT / f"final_{m}_probs.npz")["test"] for m in names}
    trees = np.load(REFIT / "trees" / "results_rerun_train_only_canonical_probs.npz")
    p["RF"], p["XGB"] = trees["train_only_RF_probs"], trees["train_only_XGB_probs"]
    return y, stations, years, p


DECLARED = [("RF", "XGB"), ("RF", "PureLSTM"), ("XGB", "PureLSTM"), ("RF", "LSTM_QNN"), ("PureLSTM", "LSTM_QNN")]
DECLARED += [(c, "LSTM_QNN") for c in ("CTRL_LINEAR4D", "FOURIER1", "FOURIER2", "FOURIER3", "FOURIER4")]
DECLARED += [(c, "LSTM_QNN") for c in ("FOURIER_FULL1", "FOURIER_FULL2", "FOURIER_FULL4")]


def test_cr2_agrees_with_the_year_jackknife_on_the_refit() -> None:
    """Ratio of the delete-one-year jackknife SE to the CR2 SE of the within-station AUC (Supplement, S4.1)."""
    y, stations, years, p = _refit()
    ratios = []
    for a, b in DECLARED:
        res = cluster_robust_within_delta(y, p[a], p[b], stations, years)
        theta = []
        for g in np.unique(years):
            k = years != g
            wa = within_auc(y[k], p[a][:, k], stations[k]).mean()
            theta.append(wa - within_auc(y[k], p[b][:, k], stations[k]).mean())
        th = np.array(theta)
        jack = np.sqrt((th.size - 1) / th.size * ((th - th.mean()) ** 2).sum())
        ratios.append(jack / res.se_cr2)
    assert len(ratios) == 13
    assert (round(min(ratios), 2), round(max(ratios), 2)) == (0.99, 1.02)
