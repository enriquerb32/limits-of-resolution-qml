#!/usr/bin/env python3
"""
eupp_structure4.py - last structural questions before the plan is fixed (see eupp_structure3.py)
=====================================================================================================================
1. Station order of ANET, whose file has no usable coordinates: every row is matched to the station of the raw ensemble
   with the most correlated day-to-day changes (forecasts only); the same check on the other methods.
2. Layout of the analysis mask at 48 h: cases, days, weeks and stations, cold season (valid date Nov-Mar) and full year,
   complete cases over the methods of the plan. Only missing-value masks of the test observations are used.
3. Frost base rates of the training observations, valid before 2017-01-01 (year 1 is 20 years back, year 20 one year
   back: eupp_structure3.py), cold season and full year.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

root = Path(sys.argv[1])
K48, ZERO = 8, 273.15
raw = xr.open_dataset(root / 'outputs' / 'ESSD_benchmark_test_data_forecasts.nc')
ids = np.array([int(i) for i in raw.station_id.values])
r = raw.t2m.isel(step=K48).mean('number').transpose('station_id', 'time').values


def z(m):
    d = np.diff(m, axis=1)
    d = np.where(np.isnan(d), np.nanmean(d), d)
    d = d - d.mean(1, keepdims=True)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


# extra discrimination between close stations: month-mean offsets keep the station altitude signal of the raw forecast
Zr = z(r)
for p in sorted((root / 'outputs').glob('1_*.nc')):
    ds = xr.open_dataset(p)
    d = ds.t2m.isel(step=K48).mean('number').transpose('station_id', 'time').values
    own = np.array([int(i) for i in ds.station_id.values]) if 'station_id' in ds.variables else None
    C = z(d) @ Zr.T
    top = C.argmax(1)
    if own is not None:
        want = np.array([np.flatnonzero(ids == s)[0] for s in own])
        print(p.name, 'own order: matched station is the best raw match', round(float((top == want).mean()), 3),
              'median corr', round(float(np.median(C[np.arange(229), want])), 3))
    else:
        for name, order in (('raw order', np.arange(229)), ('sorted ids', np.argsort(ids))):
            print(p.name, name, ': best match', round(float((top == order).mean()), 3), 'median corr',
                  round(float(np.median(C[np.arange(229), order])), 3))
        e = np.asarray(xr.open_dataset(root / 'outputs' / '1_ESSD-benchmark_DRN_v1.1.nc').station_id.values).astype(int)
        order = np.array([np.flatnonzero(ids == s)[0] for s in e])
        print(p.name, 'DRN order : best match', round(float((top == order).mean()), 3))
        print('   attrs', {k: str(v)[:80] for k, v in ds.attrs.items()}, 'NaN share of station_latitude',
              round(float(np.isnan(ds.station_latitude.values).mean()), 3))
        lags = [round(float(np.median([np.corrcoef(np.diff(d[i])[3:-3], np.diff(r[i])[3 + k:r.shape[1] - 1 - 3 + k])[0, 1]
                                       for i in range(229)])), 3) for k in (-1, 0, 1)]
        print('   day alignment (raw order), lag -1, 0, 1:', lags)
        # station-level offsets: the mean field of ANET should equal that of EMOS at the same stations
        em = xr.open_dataset(root / 'outputs' / '1_ESSD-benchmark_EMOS_v1.1.nc').t2m.isel(step=K48).mean('number').transpose('station_id', 'time').values
        mu = np.nanmean(em, 1)
        print('   corr of station-mean temperature with EMOS, raw order:', round(float(np.corrcoef(d.mean(1), mu)[0, 1]), 4),
              ' max |diff| K', round(float(np.nanmax(np.abs(d.mean(1) - mu))), 2))
# ---- mask
valid = pd.DatetimeIndex(raw.time.values) + pd.Timedelta(hours=48)
cold = np.isin(valid.month, [11, 12, 1, 2, 3])
iso = valid.isocalendar()
week = (iso['year'].astype(int) * 100 + iso['week'].astype(int)).values
ok, sid = [], []
for p in sorted((root / 'stations').glob('stations_forecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p)
    ok.append(~o.t2m.isel(step=K48).isnull().transpose('station_id', 'time').values)
    sid += [int(s) for s in o.station_id.values]
ok, sid = np.concatenate(ok), np.array(sid)
keep = np.isin(sid, ids)
ok, sid = ok[keep], sid[keep]
full = ok.copy()
for f in ('1_ESSD-benchmark_EMOS_v1.1.nc', '1_ESSD-benchmark_DRN_v1.1.nc', '1_ESSD-benchmark_MBM_v1.0.nc',
          '1_ESSD-benchmark_ASRE_v1.2.nc', '1_ESSD-benchmark_DVQR_v1.1.nc', '1_ESSD-benchmark_RC_v1.3.nc'):
    ds = xr.open_dataset(root / 'outputs' / f)
    n = ds.t2m.isel(step=K48).sel(station_id=sid).isnull().any('number').transpose('station_id', 'time').values
    print(f, 'observed cases without forecast', int((ok & n).sum()))
    full &= ~n
for name, m in (('cold', cold), ('full year', np.ones(730, bool))):
    sub = full[:, m]
    sizes = pd.Series(np.broadcast_to(week[m], sub.shape)[sub]).value_counts()
    print(name, 'stations', int((sub.sum(1) > 0).sum()), 'days', int((sub.sum(0) > 0).sum()), 'cases', int(sub.sum()), 'weeks', sizes.size,
          'cases per week min/median/max', int(sizes.min()), int(sizes.median()), int(sizes.max()),
          'cases per station min', int(sub.sum(1).min()))
print('cold spells:', [str(x.date()) for x in valid[cold][[0, -1]]], 'by winter',
      pd.Series(valid[cold]).groupby([valid[cold].year, valid[cold].month]).size().to_dict())
# ---- training base rates
rows = []
for p in sorted((root / 'stations').glob('stations_reforecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p)
    a = o.t2m.isel(step=K48).transpose('station_id', 'time', 'year').values
    t = pd.DatetimeIndex(o.time.values)
    vd = np.array([[(x - pd.DateOffset(years=int(21 - y)) + pd.Timedelta(hours=48)).to_datetime64() for y in o.year.values] for x in t])
    use = vd < np.datetime64('2017-01-01')
    month = pd.DatetimeIndex(vd.ravel()).month.values.reshape(vd.shape)
    c = use & np.isin(month, [11, 12, 1, 2, 3])
    for i, s in enumerate(o.station_id.values):
        if int(s) not in sid:
            continue
        out = {'station': int(s)}
        for nm, m in (('cold', c), ('year', use)):
            x = a[i][m]
            x = x[~np.isnan(x)]
            out[f'n_{nm}'], out[f'frost_{nm}'] = int(x.size), int((x < ZERO).sum())
        rows.append(out)
df = pd.DataFrame(rows)
df['rate_cold'], df['rate_year'] = df.frost_cold / df.n_cold, df.frost_year / df.n_year
print(df.drop(columns='station').describe().round(3).loc[['count', 'min', '25%', '50%', '75%', 'max']])
print('pooled rates', round(df.frost_cold.sum() / df.n_cold.sum(), 4), round(df.frost_year.sum() / df.n_year.sum(), 4))
print('stations with fewer than 30 frost or non-frost cold-season training cases:',
      df[(df.frost_cold < 30) | (df.n_cold - df.frost_cold < 30)].to_dict('records'))
df.to_csv(root / 'training_base_rates_48h.csv', index=False)
