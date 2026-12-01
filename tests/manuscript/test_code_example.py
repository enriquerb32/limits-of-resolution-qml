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
    assert len(lines) == 7  # the report, then three scenarios at two true differences
    assert all(0.8 < float(line.split()[-2]) <= 1.0 for line in lines[1:])
