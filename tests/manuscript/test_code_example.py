"""The code example of the software section runs as printed, on a synthetic archive."""

from __future__ import annotations

import contextlib
import io

import numpy as np
from _archive import MAIN_TEXT


def test_example_runs(tmp_path, monkeypatch) -> None:
    code = MAIN_TEXT.split("\\begin{verbatim}")[1].split("\\end{verbatim}")[0]
    rng = np.random.default_rng(0)
    n = 200
    y = rng.integers(0, 2, n)
    scores = {k: 0.5 * y + rng.normal(size=(3, n)) for k in ("RF", "LSTM")}
    np.savez(tmp_path / "scores.npz", y=y, years=np.repeat(np.arange(20), 10), **scores)
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "example", "exec"), {})
    lines = out.getvalue().strip().splitlines()
    assert lines[0].endswith(("True", "False"))
    assert len(lines) == 8  # the report, a header, then three scenarios at two true differences
    assert lines[1].split()[0] == "dependence"
    assert all(0.8 < float(line.split()[-2]) <= 1.0 for line in lines[2:])


def test_printed_output_is_that_of_the_refit(tmp_path, monkeypatch) -> None:
    """The output printed under the example is what the example prints on the refit (RF, standalone LSTM)."""
    import pandas as pd
    from _archive import RES

    blocks = MAIN_TEXT.split("\\begin{verbatim}")
    code = blocks[1].split("\\end{verbatim}")[0]
    printed = blocks[2].split("\\end{verbatim}")[0].strip().splitlines()
    meta = pd.read_csv(RES / "refit_v3" / "test_rows.csv")
    trees = np.load(RES / "refit_v3" / "trees" / "results_rerun_train_only_canonical_probs.npz")
    lstm = np.load(RES / "refit_v3" / "final_PureLSTM_probs.npz")["test"]
    np.savez(
        tmp_path / "scores.npz", y=meta.y_te.values, years=meta.year.values, RF=trees["train_only_RF_probs"], LSTM=lstm
    )
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "example", "exec"), {})
    assert [s.rstrip() for s in out.getvalue().strip().splitlines()] == [s.rstrip() for s in printed]
