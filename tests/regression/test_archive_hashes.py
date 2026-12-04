"""The archived files must have the bytes that their manifests and Zenodo deposits describe.

* ``results/refit_v3/MANIFEST.sha256``: SHA-256 of every output of the refit run.
* ``audit/deposits.txt``: SHA-256, MD5 and git blob ids of the files deposited on Zenodo.

CI runs this on a fresh checkout (Linux and Windows), so a pass means that a clone of the
repository reproduces the deposited bytes. ``.gitattributes`` marks ``audit/**`` and
``results/**`` as ``-text`` so that Git never rewrites their line endings.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "results" / "refit_v3" / "MANIFEST.sha256"
DEPOSITS = ROOT / "audit" / "deposits.txt"


def _manifest() -> list[tuple[str, str]]:
    rows = []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", line.strip())
        if m:
            rows.append((m.group(1), m.group(2)))
    return rows


def _git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _deposits() -> dict[str, dict[str, str]]:
    """File name -> {"sha256", "md5", "blob"} as listed in audit/deposits.txt."""
    out: dict[str, dict[str, str]] = {}
    current = None
    for line in DEPOSITS.read_text(encoding="utf-8").splitlines():
        name = re.match(r"^\s*([\w.-]+\.(?:txt|json))\s{2,}", line)
        if name:
            current = name.group(1)
            out.setdefault(current, {})
            continue
        if current is None:
            continue
        for key, pattern in (
            ("sha256", r"SHA-256\s+([0-9a-f]{64})"),
            ("md5", r"MD5\s+([0-9a-f]{32})"),
            ("blob", r"git blob\s+([0-9a-f]{40})"),
        ):
            m = re.search(pattern, line)
            if m:
                out[current][key] = m.group(1)
    return {k: v for k, v in out.items() if "sha256" in v}


def _locate(name: str) -> Path:
    for folder in ("audit", "results"):
        p = ROOT / folder / name
        if p.exists():
            return p
    raise FileNotFoundError(name)


def test_refit_manifest() -> None:
    rows = _manifest()
    assert len(rows) == 119
    bad = [rel for h, rel in rows if hashlib.sha256((MANIFEST.parent / rel).read_bytes()).hexdigest() != h]
    assert bad == []


def test_deposits_are_listed() -> None:
    assert sorted(_deposits()) == [
        "local_exp79_eupp_calibration.json",
        "plan_eupp.txt",
        "prediction_external_v2.txt",
        "refit_plan_v3.txt",
        "truth_external_v2.json",
    ]


@pytest.mark.parametrize("name", sorted(_deposits()))
def test_deposit_hashes(name: str) -> None:
    expected = _deposits()[name]
    data = _locate(name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected["sha256"]
    if "md5" in expected:
        assert hashlib.md5(data).hexdigest() == expected["md5"]
    if "blob" in expected:
        assert _git_blob(data) == expected["blob"]
