#!/usr/bin/env python3
"""
export_causal_windows.py - eligible windows (station, target month) of the causal pipeline of the refit v3
==========================================================================================================
Used by scripts/make_design_plot.py. Only station names and target months are written, no data values.

  LOR_DATASET=v2 V2_CAUSAL=1 python code/local_experiments/export_causal_windows.py
Output: results/panel_causal_windows.csv (2,332 training, 516 validation and 533 test windows)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
OUT = os.path.join(ROOT, 'results', 'panel_causal_windows.csv')


def main():
    if os.environ.get('LOR_DATASET') != 'v2' or os.environ.get('V2_CAUSAL') != '1':
        raise SystemExit('needs LOR_DATASET=v2 and V2_CAUSAL=1')
    from trainonly_dataset import build_dataset
    agg, ds = build_dataset(os.path.join(HERE, 'datos_limpios_multiestacion.csv'), train_only=True, fix_et0_verano=True)
    w = agg[agg['win_ok']]
    d = pd.DataFrame({'ciudad': w['ciudad'].astype(str).values, 'fecha': pd.to_datetime(w.index)})
    d = d.sort_values(['ciudad', 'fecha']).reset_index(drop=True)
    y = d['fecha'].dt.year
    n = (int((y <= 1996).sum()), int(y.between(1997, 2007).sum()), int((y >= 2008).sum()))
    assert n == (2332, 516, 533), n
    te = set(zip(map(str, ds.meta_te['ciudad']), pd.to_datetime(pd.Series(ds.meta_te['fecha']))))
    assert te == set(zip(d.loc[y >= 2008, 'ciudad'], d.loc[y >= 2008, 'fecha']))   # the rows the refit was scored on
    d.to_csv(OUT, index=False, date_format='%Y-%m-%d', lineterminator='\n')
    print('wrote', OUT, n)


if __name__ == '__main__':
    main()
