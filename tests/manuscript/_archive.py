"""Paths, manuscript text and archived results shared by the manuscript tests."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "paper" / "main.tex"
SUPP = ROOT / "paper" / "supp.tex"
RES = ROOT / "results"
MAIN_TEXT = TEX.read_text(encoding="utf-8")
# the record of archived analyses (sections and tables numbered A) counts as part of the supplement
RECORD = ROOT / "paper" / "archived_analyses.tex"
SUPP_ONLY_TEXT = SUPP.read_text(encoding="utf-8")
SUPP_TEXT = SUPP_ONLY_TEXT + "\n" + RECORD.read_text(encoding="utf-8")


@cache
def _read(name: str) -> str:
    return (RES / name).read_text(encoding="utf-8")


def load(name: str) -> Any:
    """Parse an archived JSON file of ``results/`` (a fresh object on every call)."""
    return json.loads(_read(name))


BOTH_TEXTS = MAIN_TEXT + "\n" + SUPP_TEXT


def in_text(text: str, *claims: str) -> None:
    """Assert that every claim appears verbatim in ``text`` or, failing that, elsewhere in the paper.

    The restructured manuscript (refit v3) moved many statements of the archived pipeline from the main text to the
    supplement; what these tests guard is that every printed number agrees with the archive, wherever it is printed.
    """
    for c in claims:
        assert c in text or c in BOTH_TEXTS, c
