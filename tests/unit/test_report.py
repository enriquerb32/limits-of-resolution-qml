"""Unit tests for the protocol report (benchres.report)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchres import report as rp

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def data() -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(11)
    n, k = 380, 19
    g = np.repeat(np.arange(k), n // k)
    y = rng.integers(0, 2, n)
    base = rng.normal(size=(5, n))
    scores = {
        "A": 0.9 * y + base,
        "B": 0.6 * y + rng.normal(size=(5, n)),
        "A2": 0.9 * y + base + 0.1 * rng.normal(size=n),
    }
    return y, scores, g


def test_holm_matches_definition() -> None:
    assert rp.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert rp.holm([0.5]) == [0.5]


def test_power_and_mde_are_consistent() -> None:
    se, df = 0.01, 15.9
    m = rp.mde_t(se, df)
    assert rp.power_t(m, se, df) == pytest.approx(0.80, abs=0.01)
    assert rp.power_t(0.0, se, df) == pytest.approx(0.05, abs=1e-9)
    with pytest.raises(ValueError):
        rp.power_t(0.01, 0.0, df)


def test_report_structure_holm_and_shared(data: tuple) -> None:
    y, scores, g = data
    a = rp.Assumptions(n_boot=200, power_deltas=(0.02,), n_target=4 * y.size)
    res = rp.report(
        y, scores, g, [("A", "B"), ("A", "A2")], shared=[("A", "A2")], family=[("A", "B"), ("A", "A2")], assumptions=a
    )
    ab, aa = res["pairs"]["A-B"], res["pairs"]["A-A2"]
    assert ab["seeds_resampled"] == "independent" and aa["seeds_resampled"] == "joint"
    assert ab["p_holm"] >= ab["p_primary"] and ab["resolved_after_holm"] in (True, False)
    assert ab["ci_primary"][0] < ab["delta"] < ab["ci_primary"][1]
    pw = ab["power"]["0.02"]
    assert pw[f"at_n_{4 * y.size}"] > pw["at_this_test_set"]  # a larger test set has more power
    assert res["n_clusters"] == 19
    with pytest.raises(KeyError):
        rp.report(y, scores, g, [("A", "Z")])
    with pytest.raises(KeyError):
        rp.report(y, scores, g, [("A", "B")], family=[("A", "A2")])


def test_summary(data: tuple) -> None:
    y, scores, g = data
    a = rp.Assumptions(n_boot=50)
    res = rp.report(y, scores, g, [("A", "B"), ("A", "A2")], shared=[("A", "A2")], family=[("A", "B")], assumptions=a)
    lines = rp.summary(res).splitlines()
    ab = res["pairs"]["A-B"]
    lo, hi = ab["ci_primary"]
    assert lines[0] == f"A-B: AUC difference {ab['delta']:+.3f}, CR2 95% interval [{lo:+.3f}, {hi:+.3f}]"
    assert "after Holm" in lines[1] and lines[1].endswith(f"(MDE): {ab['mde_primary']:.3f}")
    assert lines[2].startswith("  with seed variance: [")
    # A - A2 shares its seeds: no seed interval and no Holm (outside the family)
    assert lines[3].startswith("A-A2: ") and "after Holm" not in lines[4] and len(lines) == 5


def test_seed_variance(data: tuple) -> None:
    from benchres import cluster_robust_delta, rank_auc, with_seed_variance

    y, scores, g = data
    a = rp.Assumptions(n_boot=20)
    r = rp.compare_pair(y, scores["A"], scores["B"], g, assumptions=a)
    var = sum(np.var(rank_auc(y, scores[k]), ddof=1) / 5 for k in "AB")
    assert r.se_cr2_seeds == pytest.approx(np.sqrt(r.se_cr2**2 + var), rel=1e-12)
    assert r.ci_cr2_seeds is not None
    assert r.ci_cr2_seeds[0] < r.ci_primary[0] < r.ci_primary[1] < r.ci_cr2_seeds[1]
    assert r.resolved_procedure == (r.ci_cr2_seeds[0] > 0 or r.ci_cr2_seeds[1] < 0)
    # shared seeds, or a single run that is not declared deterministic: no interval
    shared = rp.compare_pair(y, scores["A"], scores["A2"], g, shared_seeds=True, assumptions=a)
    single = rp.compare_pair(y, scores["A"], scores["B"][0], g, assumptions=a)
    for x in (shared, single):
        assert x.se_cr2_seeds is None and x.ci_cr2_seeds is None and x.resolved_procedure is None
    fixed = rp.report(
        y, {"A": scores["A"], "CLIM": scores["B"][0]}, g, [("A", "CLIM")], assumptions=a, deterministic=["CLIM"]
    )["pairs"]["A-CLIM"]
    var_a = np.var(rank_auc(y, scores["A"]), ddof=1) / 5
    assert fixed["se_cr2_seeds"] == pytest.approx(np.sqrt(fixed["se_cr2"] ** 2 + var_a), rel=1e-12)
    cr = cluster_robust_delta(y, scores["A"], scores["B"], g)
    assert with_seed_variance(cr, None, None) == cr
    assert with_seed_variance(cr, [0.6, 0.7], None).se_iid == cr.se_iid
    for bad in ([0.6], [0.6, float("nan")], [[0.6, 0.7]]):
        with pytest.raises(ValueError):
            with_seed_variance(cr, bad, None)
    with pytest.raises(KeyError):
        rp.report(y, scores, g, [("A", "B")], deterministic=["Z"])


def test_seed_variance_reproduces_the_refit() -> None:
    """CR2 + seeds of every refit contrast with stored predictions, on both metrics (S tab:cr2_seeds)."""
    import csv

    from benchres import cluster_robust_within_delta, with_seed_variance, within_auc

    v3 = ROOT / "results" / "refit_v3"
    with (v3 / "test_rows.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    y = np.array([int(r["y_te"]) for r in rows])
    years, st = np.array([int(r["year"]) for r in rows]), np.array([r["ciudad"] for r in rows])
    trees = np.load(v3 / "trees" / "results_rerun_train_only_canonical_probs.npz")
    pr = {"RF": trees["train_only_RF_probs"], "XGB": trees["train_only_XGB_probs"]}
    for f in v3.glob("final_*_probs.npz"):
        z = np.load(f)
        assert np.array_equal(z["y_te"], y), f.name
        pr[f.name[len("final_") : -len("_probs.npz")]] = z["test"]
    want = json.loads((ROOT / "results" / "local_exp75_cr2_plus_seeds.json").read_text(encoding="utf-8"))["contrasts"]
    done = 0
    for key, v in want.items():
        a, b = key.split("-")
        if a not in pr or b not in pr:
            continue
        r = rp.compare_pair(y, pr[a], pr[b], years, assumptions=rp.Assumptions(n_boot=20))
        assert r.ci_primary == pytest.approx(tuple(v["pooled"]["ci_cr2"]), abs=1e-9), key
        assert r.ci_cr2_seeds == pytest.approx(tuple(v["pooled"]["ci_cr2_seeds"]), abs=1e-9), key
        w = cluster_robust_within_delta(y, pr[a], pr[b], st, years)
        w = with_seed_variance(w, within_auc(y, pr[a], st), within_auc(y, pr[b], st))
        assert w.ci() == pytest.approx(tuple(v["within"]["ci_cr2_seeds"]), abs=1e-9), key
        done += 1
    assert done >= 13


def test_cli_writes_json(tmp_path: Path, data: tuple) -> None:
    y, scores, g = data
    f = tmp_path / "s.npz"
    np.savez(f, y=y, years=g, **scores)
    out = tmp_path / "r.json"
    assert rp.main([str(f), "--clusters", "years", "--pair", "A:B", "--n-boot", "50", "--out", str(out)]) == 0
    assert "A-B" in json.loads(out.read_text())["pairs"]


def test_cli_without_output_and_bad_pair(tmp_path: Path, data: tuple, capsys: pytest.CaptureFixture[str]) -> None:
    y, scores, g = data
    f = tmp_path / "s.npz"
    np.savez(f, y=y, years=g, **scores)
    assert rp.main([str(f), "--clusters", "years", "--pair", "A:B", "--n-boot", "20"]) == 0
    assert "A-B" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        rp.main([str(f), "--clusters", "years", "--pair", "AB"])


def test_report_reproduces_the_paper_on_the_archive() -> None:
    """Table 6, RF - LSTM+QNN: the tool gives the primary values printed in the paper."""
    h = ROOT / "results" / "json" / "results_hybrids_trainonly_fixet0_p60_28.1_probs.npz"
    c = ROOT / "results" / "json" / "results_rerun_train_only_canonical_probs.npz"
    meta = ROOT / "results" / "test_meta.csv"
    if not (h.exists() and c.exists() and meta.exists()):
        pytest.skip("archived predictions not available")
    import csv

    zh, zc = np.load(h), np.load(c)
    with meta.open(newline="") as fh:
        years = np.array([int(row["fecha"][:4]) for row in csv.DictReader(fh)])
    y = zh["y_te"].astype(int)
    r = rp.compare_pair(
        y, zc["train_only_RF_probs"], zh["LSTM_QNN_probs"], years, "RF-LSTM_QNN", assumptions=rp.Assumptions(n_boot=50)
    )
    summary = json.loads((ROOT / "results" / "local_exp42_v2_summary.json").read_text())["pairs"]["RF-LSTM_QNN"]
    assert r.delta == pytest.approx(summary["gap"], abs=1e-12)
    assert r.p_primary == pytest.approx(summary["p_cr2"], abs=1e-9)
    assert r.ci_primary == pytest.approx(tuple(summary["ci_cr2"]), abs=1e-9)
    assert r.mde_delong == pytest.approx(summary["mde_iid"], rel=1e-3)
