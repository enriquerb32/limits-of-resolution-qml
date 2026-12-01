#!/usr/bin/env python3
"""
eupp_structure2.py - alignment, missing values and TRAINING base rates, before the plan is fixed (see eupp_structure.py)
=====================================================================================================================
No forecast is compared with an observation. Of the test-period observations only the missing-value mask is used.
The frost base rates come from the reforecast-period observations with valid date before 2017-01-01, and both ends of
the 20 reforecast years are reported separately because the meaning of the 'year' coordinate must be confirmed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

root = Path(sys.argv[1])
K48 = 8  # step index of 48 h (0, 6, ..., 120)
raw = xr.open_dataset(root / 'outputs' / 'ESSD_benchmark_test_data_forecasts.nc')
ids = raw.station_id.values
latlon = dict(zip(ids, zip(raw.station_latitude.values, raw.station_longitude.values)))
country = {}
mask, obs_ids = [], []
for p in sorted((root / 'stations').glob('stations_forecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p).t2m.isel(step=K48)
    c = p.name.split('_')[-1][:-5]
    m = o.isnull().transpose('station_id', 'time').values
    print(c, o.sizes, 'attrs', dict(o.attrs), 'missing share', round(float(m.mean()), 4),
          'max by station', round(float(m.mean(1).max()), 3))
    for s in o.station_id.values:
        country[int(s)] = c
    mask.append(m); obs_ids += [int(s) for s in o.station_id.values]
print('observed stations', len(obs_ids), 'unique', len(set(obs_ids)), 'all in forecasts', set(obs_ids) <= set(int(i) for i in ids))
mask = np.concatenate(mask)
t = pd.DatetimeIndex(raw.time.values)
r0 = raw.t2m.isel(step=K48).mean('number').transpose('station_id', 'time').values
print('raw step units', raw.step.attrs, raw.step.dtype, 'mean of forecasts', round(float(np.nanmean(r0)), 2))
for p in sorted((root / 'outputs').glob('*.nc')):
    ds = xr.open_dataset(p)
    d = ds.t2m.isel(step=K48).transpose('station_id', 'time', 'number').values
    sid = ds.station_id.values if 'station_id' in ds.variables else None
    note = ''
    if sid is None:
        la = ds.station_latitude.values
        note = f'no station_id; lat order equals raw: {np.allclose(la, raw.station_latitude.values, equal_nan=True)}'
        order = np.arange(ids.size)
    else:
        pos = {int(s): i for i, s in enumerate(sid)}
        note = f'same ids {set(pos) == set(int(i) for i in ids)} same order {np.array_equal(sid, ids)}'
        order = np.array([pos[int(i)] for i in ids])
    d = d[order]
    time_ok = 'time' in ds.variables and np.array_equal(ds.time.values, raw.time.values)
    step = ds.step.values[K48] if 'step' in ds.variables else None
    mean = d.mean(2)
    # alignment of station order: daily ensemble means should track the raw ones of the same station
    cc = [np.corrcoef(np.nan_to_num(mean[i], nan=np.nanmean(mean[i])), r0[i])[0, 1] if np.isfinite(mean[i]).any() else np.nan
          for i in range(ids.size)]
    off = [float(np.nanmean(mean[i] - r0[i])) if np.isfinite(mean[i]).any() else np.nan for i in range(ids.size)]
    keep = np.array([int(i) in country for i in ids])
    nan = np.isnan(d).any(2)
    sorted_members = bool(np.mean(np.diff(d[keep][:, ::50], axis=2)[~np.isnan(np.diff(d[keep][:, ::50], axis=2))] >= 0) > 0.999)
    print(p.name, '|', note, '| time', time_ok, 'step', step, '| NaN share (observed stations)', round(float(nan[keep].mean()), 4),
          'stations fully NaN', int(nan[keep].all(1).sum()), '| mean K', round(float(np.nanmean(mean[keep])), 2),
          '| corr with raw min', round(float(np.nanmin(np.array(cc)[keep])), 3), 'median offset', round(float(np.nanmedian(np.array(off)[keep])), 2),
          'max |offset|', round(float(np.nanmax(np.abs(np.array(off)[keep]))), 1), '| sorted', sorted_members)
    if 'station_id' not in ds.variables:
        print('   variables', list(ds.variables), 'time dtype', ds.time.dtype if 'time' in ds.variables else None)
    ds.close()
# cold season (valid date Nov-Mar), complete rows
valid = t + pd.Timedelta(hours=48)
cold = np.isin(valid.month, [11, 12, 1, 2, 3])
print('days', t.size, 'cold', int(cold.sum()), 'ISO weeks all', len(set(zip(*[valid.isocalendar()[c] for c in ('year', 'week')]))),
      'cold weeks', len(set(zip(valid[cold].isocalendar()['year'], valid[cold].isocalendar()['week']))))
print('rows cold with observation', int((~mask[:, cold]).sum()), 'of', mask[:, cold].size)
# ---- training base rates
rows = []
for p in sorted((root / 'stations').glob('stations_reforecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p).t2m
    print(p.name, o.sizes, {k: str(v)[:200] for k, v in o.attrs.items()}, 'year attrs', dict(o.year.attrs))
    a = o.isel(step=K48).transpose('station_id', 'time', 'year').values
    tt = pd.DatetimeIndex(o.time.values) + pd.Timedelta(hours=48)
    cm = np.isin(tt.month, [11, 12, 1, 2, 3])
    for i, s in enumerate(o.station_id.values):
        x = a[i][cm][:, 1:19].ravel()      # both end years left out until the meaning of 'year' is confirmed
        x = x[~np.isnan(x)]
        rows.append(dict(station=int(s), country=country[int(s)], n=int(x.size), frost=int((x < 273.15).sum()) if np.nanmean(x) > 200 else int((x < 0).sum()),
                         mean=float(x.mean()) if x.size else None))
df = pd.DataFrame(rows)
df['rate'] = df.frost / df.n
print(df.describe().round(3))
print('stations with <10 frost or <10 non-frost training cases', int(((df.frost < 10) | (df.n - df.frost < 10)).sum()))
print(df.groupby('country').rate.agg(['count', 'min', 'median', 'max']).round(3))
df.to_csv(root / 'training_base_rates_48h_cold.csv', index=False)
