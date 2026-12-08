"""CR2 coverage by tercile of nu on the external small tests (exp93; not in the record, added after the analysis)."""

from __future__ import annotations

import re

from _archive import MAIN_TEXT, SUPP_ONLY_TEXT, load

D = load("local_exp93_external_nu_terciles.json")
S, P = D["scenarios"], D["pattern"]
CONTRASTS = ("C1", "C2", "C3", "C0")


def test_replay_and_terciles() -> None:
    assert D["replay_matches_archived_cr2"] and D["draws"] == 2000 and D["small_k"] == 19
    for v in S.values():
        assert v["n"] == 2000 and v["n_by_tercile"] == [667, 666, 667]


def test_table() -> None:
    text = SUPP_ONLY_TEXT.split("\\label{tab:external_nu}")[1].split("\\bottomrule")[0]
    rows = {line.split("&")[0].strip(): line for line in text.splitlines() if re.match(r"S\d &", line)}
    assert set(rows) == set(S)
    for k, v in S.items():
        nums = [float(x) for x in re.findall(r"\d+\.\d+", rows[k])]
        nu = [x for pair in v["nu_range_by_tercile"] for x in pair]
        cov = [x for c in CONTRASTS for x in v["contrasts"][c]["coverage_by_tercile"]]
        assert len(nums) == len(nu) + len(cov), k
        assert all(abs(a - b) <= 0.05 + 1e-12 for a, b in zip(nums[: len(nu)], nu, strict=True)), k
        assert all(abs(a - b) <= 0.0005 + 1e-12 for a, b in zip(nums[len(nu) :], cov, strict=True)), k


def test_pattern_absent_and_text() -> None:
    assert not P["appears"] and P["lowest_below_highest"] == 5 and P["cells"] == 9
    assert (round(P["coverage_lowest"], 3), round(P["coverage_highest"], 3)) == (0.949, 0.950)
    low = [x for k, c in (("S0", "C2"), ("S2", "C1")) for x in S[k]["contrasts"][c]["coverage_by_tercile"]]
    assert (round(min(low), 3), round(max(low), 3)) == (0.887, 0.919)
    assert "it is 0.949 in the lowest tercile and 0.950 in the highest" in SUPP_ONLY_TEXT
    assert "only 5 of 9 cells" in SUPP_ONLY_TEXT and "(0.887--0.919)" in SUPP_ONLY_TEXT
    # the pattern did not appear, so the main text gets no sentence (rule fixed in exp93 before the run)
    assert "exp93" not in MAIN_TEXT and "mackinnon2017" not in MAIN_TEXT and "tab:external_nu" not in MAIN_TEXT
