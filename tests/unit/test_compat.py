"""The former package name ``qml_resolution`` remains an alias of ``benchres``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import qml_resolution.resampling
from qml_resolution.resampling import _cluster_robust

import benchres
import benchres.report
import benchres.resampling
import qml_resolution
import qml_resolution.report

SRC = Path(__file__).resolve().parents[2] / "src"


def test_alias_exports_the_same_objects() -> None:
    assert qml_resolution.__all__ == benchres.__all__
    assert qml_resolution.__version__ == benchres.__version__
    for name in benchres.__all__:
        assert getattr(qml_resolution, name) is getattr(benchres, name), name


def test_alias_submodules_are_the_same_modules() -> None:
    assert qml_resolution.resampling is benchres.resampling
    assert _cluster_robust is benchres.resampling._cluster_robust
    for name in qml_resolution.report.__all__:  # a thin module, so that python -m qml_resolution.report runs
        assert getattr(qml_resolution.report, name) is getattr(benchres.report, name), name


def test_both_command_lines_run() -> None:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    for name in ("benchres", "qml_resolution"):
        out = subprocess.run(
            [sys.executable, "-W", "error::RuntimeWarning", "-m", f"{name}.report", "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        assert "usage" in out.stdout.lower(), name
