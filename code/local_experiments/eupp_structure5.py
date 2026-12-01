#!/usr/bin/env python3
"""
eupp_structure5.py - checks asked for in the review of the plan (forecasts and metadata only; no observation value)
=====================================================================================================================
1. Orography: is 'model_orography' of the raw file the IFS one, and how does it differ from 'model_altitude' (EU-DEM)?
2. Holes and fills: are missing forecasts left as NaN or filled with the direct model output (values equal to the raw
   ensemble, with or without lapse-rate correction)?
3. Range of the share of the 51 values below 273.15 K in each method.
4. Within-station ranks: Spearman correlation, per station, between the scores of two methods (if it is 1 the two have
   the same within-station AUC by construction).
5. Countries of the stations that are left out.
6. ANET: one-to-one assignment of its rows to stations by the distance between daily ensemble means and the average of
   the other methods, validated on files whose order is known.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, spearmanr

root = Path(sys.argv[1])
K48, ZERO = 8, 273.15
OUT = root / 'outputs'
raw = xr.open_dataset(OUT / 'ESSD_benchmark_test_data_forecasts.nc')
ids = np.array([int(i) for i in raw.station_id.values])
obs_id, country = [], {}
for p in sorted((root / 'stations').glob('stations_forecasts_observations_surface_*.zarr')):
    for s in xr.open_zarr(p).station_id.values:
        country[int(s)] = p.name.split('_')[-1][:-5]
sid = np.array([s for s in ids if int(s) in country])
FILES = {'EMOS': '1_ESSD-benchmark_EMOS_v1.1.nc', 'MBM': '1_ESSD-benchmark_MBM_v1.0.nc', 'DRN': '1_ESSD-benchmark_DRN_v1.1.nc',
         'ANET': '1_ESSD-benchmark_ANET_v1.0.nc', 'ASRE': '1_ESSD-benchmark_ASRE_v1.2.nc', 'DVQR': '1_ESSD-benchmark_DVQR_v1.1.nc',
         'RC': '1_ESSD-benchmark_RC_v1.3.nc', 'AR-EMOS': '1_ESSD-benchmark_AR-EMOS_v1.2.nc', 'RAW': 'ESSD_benchmark_test_data_forecasts.nc'}
X = {}
for k, f in FILES.items():
    ds = xr.open_dataset(OUT / f)
    d = ds.t2m.isel(step=K48).transpose('station_id', 'time', 'number').values
    own = ids if 'station_id' not in ds.variables else np.array([int(i) for i in ds.station_id.values])
    X[k] = d[[int(np.flatnonzero(own == s)[0]) for s in ids]]
keep = np.isin(ids, sid)
valid = pd.DatetimeIndex(raw.time.values) + pd.Timedelta(hours=48)
cold = np.isin(valid.month, [11, 12, 1, 2, 3])

print('1. orography', raw.model_orography.attrs, '| corr with model_altitude',
      round(float(np.corrcoef(raw.model_orography.values[keep], raw.model_altitude.values[keep])[0, 1]), 4))
for nm in ('model_orography', 'model_altitude'):
    v = raw.station_altitude.values[keep] - raw[nm].values[keep]
    print('   station - ', nm, ': median', round(float(np.median(v)), 1), 'p5/p95', np.round(np.percentile(v, [5, 95]), 1), 'max |.|', round(float(np.abs(v).max()), 1))
print('   |orography - EU-DEM altitude| median/max', np.round([np.median(np.abs(raw.model_orography.values - raw.model_altitude.values)[keep]),
      np.max(np.abs(raw.model_orography.values - raw.model_altitude.values)[keep])], 1), 'NaN', int(np.isnan(raw.model_orography.values[keep]).sum()))
lr = -0.0065 * (raw.station_altitude.values - raw.model_orography.values)[:, None, None]
lra = -0.0065 * (raw.station_altitude.values - raw.model_altitude.values)[:, None, None]
X['RAW-LR'] = X['RAW'] + lr.astype('float32')
print('2. fills (observed stations): share of cases whose sorted 51 values equal the sorted raw ones (tolerance 0.02 K)')
R = np.sort(X['RAW'][keep], 2)
for k in FILES:
    if k == 'RAW':
        continue
    S = np.sort(X[k][keep], 2)
    e = {n: float(np.nanmean(np.all(np.abs(S - (R + c)) < 0.02, axis=2))) for n, c in (('raw', 0), ('raw+lapse(orography)', lr[keep]), ('raw+lapse(EU-DEM)', lra[keep]))}
    nan = np.isnan(S).any(2)
    print('  ', k, {a: round(b, 5) for a, b in e.items()}, 'NaN cases', int(nan.sum()), 'in cold season', int(nan[:, cold].sum()),
          'partly NaN', int((np.isnan(S).any(2) & ~np.isnan(S).all(2)).sum()))
print('3. share of the 51 values below 273.15 K, cold season')
for k in [*FILES, 'RAW-LR']:
    f = X[k][keep][:, cold]
    ok = ~np.isnan(f).any(2)
    s = (f < ZERO).mean(2)[ok]
    print('  ', k, 'cases at exactly 0:', round(float((s == 0).mean()), 3), 'at exactly 1:', round(float((s == 1).mean()), 3), 'distinct', np.unique(s.round(6)).size)


def score(k):
    f = X[k][keep][:, cold].astype('float64')
    m, sd = f.mean(2), f.std(2, ddof=1)
    return {'-mean': -m, 'Phi': (ZERO - m) / sd, 'share': (f < ZERO).mean(2)}


sc = {k: score(k) for k in ('EMOS', 'MBM', 'DRN', 'ANET', 'RAW-LR', 'RAW', 'ASRE', 'DVQR', 'RC')}
print('4. within-station Spearman correlation of scores (median over stations [5 %, 95 %]); Phi compared before the Phi transform')
for a, b in (('EMOS', 'RAW-LR'), ('RAW', 'RAW-LR'), ('MBM', 'RAW-LR'), ('MBM', 'EMOS'), ('DRN', 'EMOS'), ('ANET', 'EMOS'), ('ANET', 'DRN'), ('DVQR', 'EMOS'), ('ASRE', 'EMOS'), ('RC', 'EMOS')):
    line = []
    for q in ('-mean', 'Phi', 'share'):
        r = [spearmanr(sc[a][q][i], sc[b][q][i], nan_policy='omit')[0] for i in range(keep.sum())]
        line.append(f'{q} {np.nanmedian(r):.4f} [{np.nanpercentile(r, 5):.4f}, {np.nanpercentile(r, 95):.4f}]')
    print('  ', a, '-', b, '|', ' | '.join(line))
print('5. stations without observations')
out = [i for i in range(ids.size) if not keep[i]]
nm = [str(n) for n in raw.station_name.values]
la, lo, alt = raw.station_latitude.values, raw.station_longitude.values, raw.station_altitude.values
box = [(45.8 <= la[i] <= 47.85) and (5.9 <= lo[i] <= 10.55) for i in out]
print('   total', ids.size, 'kept', int(keep.sum()), 'left out', len(out), 'inside the Swiss bounding box', int(np.sum(box)))
print('   left out and outside the box:', [(int(ids[i]), nm[i], round(float(la[i]), 2), round(float(lo[i]), 2)) for i, b in zip(out, box) if not b])
print('   land/ids range of the left out:', int(ids[out].min()), int(ids[out].max()), '| examples', [(int(ids[i]), nm[i]) for i in out[:8]])
print('   kept by country', pd.Series([country[int(s)] for s in sid]).value_counts().to_dict(), '| in the box but kept', [(int(ids[i]), nm[i]) for i in range(ids.size) if keep[i] and 45.8 <= la[i] <= 47.85 and 5.9 <= lo[i] <= 10.55])
print('6. assignment by daily ensemble means, all 229 stations, all 730 days')
M = {k: X[k].mean(2) for k in FILES}


def rms(a, ref):
    ok = ~np.isnan(a).any(0) & ~np.isnan(ref).any(0) if False else None  # noqa: F841
    D = np.empty((a.shape[0], ref.shape[0]))
    for i in range(a.shape[0]):
        D[i] = np.sqrt(np.nanmean((a[i][None] - ref) ** 2, axis=1))
    return D


usable = ['EMOS', 'MBM', 'DRN', 'DVQR', 'ASRE', 'RC']
for k in ('ANET', 'DRN', 'DVQR', 'MBM'):
    ref = np.nanmean(np.stack([M[u] for u in usable if u != k]), axis=0)
    D = np.where(np.isnan(rms(M[k], ref)), 1e6, rms(M[k], ref))
    _, col = linear_sum_assignment(D)
    diag = np.diag(D)
    other = np.where(np.eye(229, dtype=bool), np.inf, D).min(1)
    sub = keep
    print('  ', k, 'assignment = declared order: all', int((col == np.arange(229)).sum()), 'of 229; observed stations', int((col == np.arange(229))[sub].sum()), 'of', int(sub.sum()),
          '| nearest = own (observed)', int((D.argmin(1) == np.arange(229))[sub].sum()),
          '| RMS own: median', round(float(np.median(diag[sub])), 2), 'max', round(float(diag[sub].max()), 2),
          '| second/own ratio: min', round(float((other / diag)[sub].min()), 2), 'p5', round(float(np.percentile((other / diag)[sub], 5)), 2))
    if k == 'ANET':
        w = np.flatnonzero(sub & ((other / diag) < 1.1))
        print('     ambiguous (ratio < 1.1):', [(int(ids[i]), nm[i], round(float(other[i] / diag[i]), 2), nm[int(np.where(np.arange(229) == i, np.inf, D[i]).argmin())]) for i in w])
