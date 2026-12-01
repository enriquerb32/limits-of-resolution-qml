#!/usr/bin/env python3
"""
eupp_structure3.py - remaining structural questions before the plan is fixed (see eupp_structure2.py)
=====================================================================================================================
1. ANET has no coordinates: which station order does it use? (matched by latitude/longitude; forecasts only)
2. Which observed stations are missing from the forecasts, which have no observation, which methods lack which station.
3. Meaning of the reforecast 'year' coordinate, from duplicated TRAINING observations (same station, same valid time
   reached from a 2017 and from a 2018 reforecast date), without any valid time from 2017 on.
4. Hour of initialization: diurnal cycle of the raw ensemble mean by step (forecasts only).
5. Frost base rates of the training observations (valid before 2017-01-01, all valid dates by month).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

root = Path(sys.argv[1])
raw = xr.open_dataset(root / 'outputs' / 'ESSD_benchmark_test_data_forecasts.nc')
ids = [int(i) for i in raw.station_id.values]
print('dup ids in forecasts', len(ids) - len(set(ids)))
lat, lon = raw.station_latitude.values, raw.station_longitude.values
obs, obs_id, names, olat, olon = [], [], [], [], []
for p in sorted((root / 'stations').glob('stations_forecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p)
    m = o.t2m.isel(step=8).isnull().transpose('station_id', 'time').values
    obs.append(m); obs_id += [int(s) for s in o.station_id.values]
    names += [str(s) for s in o.station_name.values]; olat += list(o.latitude.values); olon += list(o.longitude.values)
miss = np.concatenate(obs)
for i, s in enumerate(obs_id):
    if s not in ids:
        print('not in forecasts:', s, names[i], round(olat[i], 3), round(olon[i], 3), 'missing', miss[i].mean())
    elif miss[i].mean() > 0.2:
        print('mostly missing:', s, names[i], round(float(miss[i].mean()), 3))
    else:
        j = ids.index(s)
        if abs(lat[j] - olat[i]) > 0.01 or abs(lon[j] - olon[i]) > 0.01:
            print('coordinates differ:', s, names[i], lat[j], olat[i], lon[j], olon[i])
obsset = [s for s in obs_id if s in ids]
a = xr.open_dataset(root / 'outputs' / '1_ESSD-benchmark_ANET_v1.0.nc')
la, lo = a.station_latitude.values, a.station_longitude.values
d = np.hypot(la[:, None] - lat[None], lo[:, None] - lon[None])
j = d.argmin(1)
print('ANET: max distance to nearest raw station', d.min(1).max(), 'one-to-one', len(set(j)) == len(ids),
      'duplicated coordinates in raw', len(ids) - len(set(zip(lat, lon))))
srt = np.argsort(ids)
print('ANET order = ids sorted:', np.allclose(la, lat[srt], atol=1e-4), )
for other in ('1_ESSD-benchmark_DRN_v1.1.nc', '1_ESSD-benchmark_RC_v1.3.nc'):
    sid = [int(i) for i in xr.open_dataset(root / 'outputs' / other).station_id.values]
    print('ANET order = order of', other, np.allclose(la, [lat[ids.index(s)] for s in sid], atol=1e-4))
am = a.t2m.isel(step=8).mean('number').transpose('station_id', 'time').values
r = raw.t2m.isel(step=8).mean('number').transpose('station_id', 'time').values
best = []
for i in range(0, len(ids), 4):
    c = [np.corrcoef(am[i], r[k])[0, 1] for k in range(len(ids))]
    best.append(np.argmax(c) == j[i])
print('ANET station matched by coordinates is the most correlated raw station:', np.mean(best))
for lag in (-1, 0, 1):
    x, y = am[:, 1 - min(lag, 0):-1 - max(lag, 0)], r[j][:, 1 + max(lag, 0) if lag > 0 else 1:][:, :]
c = [np.mean([np.corrcoef(np.diff(am[i])[2:-2], np.diff(r[j[i]])[2 + k:-2 + k if k < 2 else None])[0, 1] for i in range(0, 229, 10)]) for k in (-1, 0, 1)]
print('ANET day alignment, corr of day-to-day changes at lag -1, 0, +1:', np.round(c, 3))
s8 = [8]
for p in sorted((root / 'outputs').glob('1_*.nc')):
    ds = xr.open_dataset(p)
    if 'station_id' not in ds.variables:
        continue
    n = ds.t2m.isel(step=8).sel(station_id=obsset).isnull().any('number').transpose('station_id', 'time').values
    bad = {obsset[i]: round(float(n[i].mean()), 3) for i in range(len(obsset)) if n[i].any()}
    print(p.name, 'stations with NaN', bad, 'days with NaN elsewhere', int(n[[i for i in range(len(obsset)) if n[i].mean() < 0.5]].any(0).sum()))
print('raw mean by step (K):', np.round(raw.t2m.isel(time=slice(0, None, 10)).mean(('station_id', 'time', 'number')).values, 2))
# ---- meaning of 'year'
hits = {'year=k years back': [0, 0], 'year=1 oldest': [0, 0]}
tr = {}
for p in sorted((root / 'stations').glob('stations_reforecasts_observations_surface_*.zarr')):
    o = xr.open_zarr(p)
    tr[p.name] = (pd.DatetimeIndex(o.time.values), o.t2m.transpose('station_id', 'time', 'year', 'step').values, o.step.values, o.station_id.values)
t, x, st, _ = tr[[k for k in tr if 'belgium' in k][0]]
st = [int(s) for s in st]
pairs = 0
for i in range(t.size):
    for k in range(t.size):
        if t[i].year == 2017 and t[k].year == 2018:
            gap = (t[k].replace(year=2017) - t[i]).days if not (t[k].month == 2 and t[k].day == 29) else 99
            if 0 < gap <= 3 and gap * 24 + 0 in st:
                A = x[:, i, :, st.index(gap * 24)]       # valid on the calendar day of t[k], from a 2017 date
                B = x[:, k, :, st.index(0)]              # same calendar day, from a 2018 date
                for y in range(3, 17):
                    for name, shift in (('year=k years back', 1), ('year=1 oldest', -1)):
                        u, v = A[:, y], B[:, y + shift]
                        ok = ~np.isnan(u) & ~np.isnan(v)
                        hits[name][0] += int((np.abs(u - v)[ok] < 1e-6).sum()); hits[name][1] += int(ok.sum())
print({k: (v[0], v[1], round(v[0] / max(v[1], 1), 3)) for k, v in hits.items()})
