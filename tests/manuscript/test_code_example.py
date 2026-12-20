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
    stations = np.tile(np.array(["A", "B"]), n // 2)
    np.savez(tmp_path / "scores.npz", y=y, years=np.repeat(np.arange(20), 10), stations=stations, **scores)
    monkeypatch.chdir(tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "example", "exec"), {})
    lines = out.getvalue().strip().splitlines()
    # 2026-12-14 review: Box 2 prints with benchres.report.summary and benchres.coverage_table (about ten lines)
    assert lines[0].startswith("RF-LSTM: AUC difference") and lines[1].startswith("  resolved: ")
    assert lines[2].startswith("  with seed variance: ")
    # the summary (three lines), a blank line, a two-line title, two header lines, then one row per scenario
    # with the CR2 and DeLong coverage at the two true differences
    assert len(lines) == 12 and lines[3] == "" and lines[4].startswith("Two simulated scorers")
    assert lines[7].startswith("year effects")
    assert [line[:25].strip() for line in lines[8:]] == [
        "none",
        "shift both scorers",
        "also favor one scorer",
        "differ between stations",
    ]
    assert all(0.8 < float(x) <= 1.0 for line in lines[8:] for x in line.split()[-4:])
    assert len([s for s in code.strip().splitlines() if s.strip() and not s.lstrip().startswith("#")]) <= 10


def test_printed_output_is_that_of_the_refit(tmp_path, monkeypatch) -> None:
    """The output printed under the example is what the example prints on the refit (RF, standalone LSTM), with the
    scores.npz that scripts/make_box_scores.py writes, as the paper says."""
    import importlib.util

    from _archive import ROOT

    # 2026-12-14 review: file paths left the main text; the README maps Box 2 to its script
    assert "make_box_scores.py" not in MAIN_TEXT
    assert "`scripts/make_box_scores.py`" in (ROOT / "README.md").read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location("make_box_scores", ROOT / "scripts" / "make_box_scores.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    blocks = MAIN_TEXT.split("\\begin{verbatim}")
    code = blocks[1].split("\\end{verbatim}")[0]
    printed = blocks[2].split("\\end{verbatim}")[0].strip().splitlines()
    monkeypatch.chdir(tmp_path)
    make.main("scores.npz")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "example", "exec"), {})
    assert [s.rstrip() for s in out.getvalue().strip().splitlines()] == [s.rstrip() for s in printed]
