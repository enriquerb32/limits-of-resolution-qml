#!/usr/bin/env python3
"""
eupp_structure6.py - two last checks before the plan is fixed (forecasts and metadata only; no observation value)
=====================================================================================================================
1. 'model_orography' of the raw file against the surface geopotential of the stations record divided by 9.80665.
2. ANET station order with all 21 lead times: one-to-one assignment by the RMS distance between daily ensemble means,
   with the same test on files whose order is known; margin of each station against a swap with any other station.

  python -I code/local_experiments/eupp_structure6.py data/external/eupp code/local_experiments
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.optimize import linear_sum_assignment

root = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import eupp_download as dl  # noqa: E402

OUT = root / 'outputs'
raw = xr.open_dataset(OUT / 'ESSD_benchmark_test_data_forecasts.nc')
ids = np.array([int(i) for i in raw.station_id.values])
observed = set()
for p in (root / 'stations').glob('stations_forecasts_observations_surface_*.zarr'):
    observed |= {int(s) for s in xr.open_zarr(p).station_id.values}
keep = np.array([int(i) in observed for i in ids])

f = next(x for x in dl.record(7708362)['files'] if x['key'] == 'EUPPBench-stations.zip')
z = zipfile.ZipFile(io.BufferedReader(dl.RangeFile(f['links']['self']), 1 << 20))
names = [i.filename for i in z.infolist()]
stores = sorted({n.split('/')[0] for n in names})
geo = [s for s in stores if 'static' in s or 'surface_' in s and any(n.startswith(s + '/z/') for n in names)]
print('stores with static fields or z:', [s for s in stores if 'static' in s], '| surface z:', [s for s in geo if 'static' not in s][:6])
meta = {}
for s in stores:
    if any(n.startswith(s + '/z/') for n in names) and 'pressure' not in s:
        m = json.loads(z.read(s + '/.zmetadata'))['metadata'] if s + '/.zmetadata' in names else {}
        meta[s] = {k: (v.get('shape'), v.get('chunks')) for k, v in m.items() if k.endswith('z/.zarray')}
print(meta)
for c in ('austria', 'belgium', 'france', 'germany', 'netherlands'):
    s = next((x for x in meta if x.endswith(c + '.zarr') and 'ensemble_forecasts' in x), None) or next((x for x in meta if x.endswith(c + '.zarr')), None)
    if s is None:
        print(c, 'no geopotential store'); continue
    for n in names:
        if n.startswith((s + '/z/', s + '/station_id/', s + '/.z')) and not n.endswith('/') and not (root / 'stations' / n).exists():
            dl.safe_extract(z, n, str(root / 'stations_static'))
    for n in names:
        if n.startswith(s + '/station_id/') and not n.endswith('/'):
            dl.safe_extract(z, n, str(root / 'stations_static'))
    ds = xr.open_zarr(root / 'stations_static' / s, consolidated=False, drop_variables=[v for v in ()])
    v = ds['z'].values.reshape(ds.sizes['station_id'], -1) if ds['z'].dims[0] == 'station_id' else np.moveaxis(
        ds['z'].values, ds['z'].dims.index('station_id'), 0).reshape(ds.sizes['station_id'], -1)
    h = np.nanmean(v, 1) / 9.80665
    pos = [np.flatnonzero(ids == int(q))[0] if int(q) in ids else -1 for q in ds.station_id.values]
    d = np.array([h[i] - raw.model_orography.values[p] for i, p in enumerate(pos) if p >= 0])
    print(c, s, 'z/g - model_orography: max |.|', round(float(np.nanmax(np.abs(d))), 3), 'm over', d.size, 'stations')

FILES = {'EMOS': '1_ESSD-benchmark_EMOS_v1.1.nc', 'MBM': '1_ESSD-benchmark_MBM_v1.0.nc', 'DRN': '1_ESSD-benchmark_DRN_v1.1.nc',
         'ANET': '1_ESSD-benchmark_ANET_v1.0.nc', 'DVQR': '1_ESSD-benchmark_DVQR_v1.1.nc', 'ASRE': '1_ESSD-benchmark_ASRE_v1.2.nc'}
M = {}
for k, fn in FILES.items():
    ds = xr.open_dataset(OUT / fn)
    d = ds.t2m.mean('number', skipna=False).transpose('station_id', 'step', 'time').values
    own = ids if 'station_id' not in ds.variables else np.array([int(i) for i in ds.station_id.values])
    M[k] = d[[int(np.flatnonzero(own == s)[0]) for s in ids]][keep].reshape(keep.sum(), -1)
n = int(keep.sum())
for k in ('ANET', 'DRN', 'DVQR', 'MBM'):
    ref = np.nanmean(np.stack([M[u] for u in FILES if u not in (k, 'ANET')]), axis=0)
    D2 = np.empty((n, n))
    for i in range(n):
        D2[i] = np.nanmean((M[k][i][None] - ref) ** 2, axis=1)
    _, col = linear_sum_assignment(np.sqrt(D2))
    _, col2 = linear_sum_assignment(D2)
    dg = np.diag(D2)
    swap = D2 + D2.T - dg[:, None] - dg[None]          # cost of exchanging two stations (positive: declared order is better)
    np.fill_diagonal(swap, np.inf)
    rel = swap.min(1) / dg
    print(k, '| assignment = declared order (RMS, MSE):', int((col == np.arange(n)).sum()), int((col2 == np.arange(n)).sum()), 'of', n,
          '| own RMS K median/max', np.round(np.sqrt([np.median(dg), dg.max()]), 2), '| any pairwise swap that lowers the cost:', int((swap < 0).sum() // 2),
          '| smallest swap cost / own MSE: min', round(float(rel.min()), 2), 'p5', round(float(np.percentile(rel, 5)), 2))
