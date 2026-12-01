#!/usr/bin/env python3
"""
exp81_eupp_classification.py - final classification of F1-F5 of the EUPPBench case study
=====================================================================================================================
Reads results/local_exp80_eupp_analysis.json only; no statistic is recomputed and no data file is opened. The rule was
decided AFTER the results of exp80 were seen (audit/deviations_eupp.txt): section 8 of audit/plan_eupp.txt calls
exploratory the 'verdicts that change with 2-week or 4-week clusters', while section 5 and exp80 apply the label only to
differences resolved by weeks and compare verdicts before Holm. The stricter reading is used: the verdict after Holm is
compared, for every contrast.

Verdict after Holm: 'resolved' if the Holm-adjusted joint p-value is below 0.05; 'resolved before Holm only' if the
two-metric rule is met without it; otherwise the verdict of exp80 ('metric-dependent' or 'not resolved').
Exploratory: the verdict or its sign changes with 2-week or with 4-week clusters, or exp80 marked it so.

  python code/local_experiments/exp81_eupp_classification.py      Output: results/local_exp81_eupp_classification.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'results' / 'local_exp80_eupp_analysis.json'
OUT = ROOT / 'results' / 'local_exp81_eupp_classification.json'
BLOCKS = ('2 weeks', '4 weeks')


def final(c):
    """Verdict of one contrast after Holm, with the sign of a resolved difference."""
    if c['verdict'] != 'resolved':
        return c['verdict'], 0
    return ('resolved' if c['resolved_after_holm'] else 'resolved before Holm only'), c['sign']


def classify(res):
    out = {}
    for f, c in res['family'].items():
        main = final(c)
        alt = {k: res['cluster_sensitivity'][k][f] for k in BLOCKS}
        changed = [k for k, a in alt.items() if final(a) != main]
        exploratory = bool(changed) or c['exploratory']
        label = main[0] + (', exploratory' if exploratory else ', robust' if main[0] == 'resolved' else '')
        out[f] = dict(verdict=main[0], p_holm_joint=c['p_holm_joint'],
                      blocks={k: dict(verdict=final(a)[0], p_holm_joint=a['p_holm_joint']) for k, a in alt.items()},
                      changes_with=changed, exploratory=exploratory, exploratory_exp80=c['exploratory'],
                      score_dependent=c['score_dependent'], equivalent=c['equivalent'], classification=label)
    return out


def main():
    out = classify(json.loads(SRC.read_text(encoding='utf-8')))
    OUT.write_text(json.dumps(dict(source=SRC.name, rule='decided after the results of exp80; audit/deviations_eupp.txt',
                                   contrasts=out), indent=1) + '\n', encoding='utf-8', newline='\n')
    for f, c in out.items():
        print(f, c['classification'], '| changes with', c['changes_with'], '| Holm', round(c['p_holm_joint'], 4),
              {k: (v['verdict'], round(v['p_holm_joint'], 4)) for k, v in c['blocks'].items()}, '| score-dependent', c['score_dependent'])


if __name__ == '__main__':
    main()
