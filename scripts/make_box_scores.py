#!/usr/bin/env python3
"""Write scores.npz, the input of the code example of the paper (Box 2), from the archived predictions of the refit:
labels, years and stations of the 533 test rows, and the test probabilities of Random Forest and the standalone LSTM
(15 seeds each). Needs NumPy only; no statistic is computed. tests/manuscript/test_code_example.py checks that the example, run
on this file, prints exactly the output shown in the paper.

  python scripts/make_box_scores.py [output path, default scores.npz]
"""
import csv
import sys
from pathlib import Path

import numpy as np

REFIT = Path(__file__).resolve().parents[1] / 'results' / 'refit_v3'


def main(out: str = 'scores.npz') -> None:
    with open(REFIT / 'test_rows.csv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(float(r['y_te'])) for r in rows])
    years = np.array([int(r['year']) for r in rows])
    stations = np.array([r['ciudad'].replace('_', ' ') for r in rows])
    rf = np.load(REFIT / 'trees' / 'results_rerun_train_only_canonical_probs.npz')['train_only_RF_probs']
    lstm = np.load(REFIT / 'final_PureLSTM_probs.npz')['test']
    assert rf.shape[1] == lstm.shape[1] == len(y), (rf.shape, lstm.shape, len(y))
    np.savez(out, y=y, years=years, stations=stations, RF=rf, LSTM=lstm)
    print(f'{out}: {len(y)} test rows, {len(set(years))} years, {len(set(stations))} stations, '
          f'RF {rf.shape}, LSTM {lstm.shape}')


if __name__ == '__main__':
    main(*sys.argv[1:])
