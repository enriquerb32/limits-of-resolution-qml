"""Loading of the EUPPBench inputs for exp79 (calibration) and exp80 (analysis); plan in audit/plan_eupp.txt.

``design`` reads only the missing-value mask of the test observations and the training observations; ``labels`` is the
only function that reads values of the test observations, and only exp80 --real calls it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'external' / 'eupp'
OUT = DATA / 'outputs'
STEP, ZERO, LAPSE = 8, 273.15, 0.0065     # step index of 48 h; K; K/m
COLD = (11, 12, 1, 2, 3)
RAW_FILE = 'ESSD_benchmark_test_data_forecasts.nc'
FILES = {'EMOS': '1_ESSD-benchmark_EMOS_v1.1.nc', 'MBM': '1_ESSD-benchmark_MBM_v1.0.nc',
         'DRN': '1_ESSD-benchmark_DRN_v1.1.nc', 'ANET': '1_ESSD-benchmark_ANET_v1.0.nc',
         'ASRE': '1_ESSD-benchmark_ASRE_v1.2.nc', 'DVQR': '1_ESSD-benchmark_DVQR_v1.1.nc',
         'RC': '1_ESSD-benchmark_RC_v1.3.nc', 'AR-EMOS': '1_ESSD-benchmark_AR-EMOS_v1.2.nc', 'RAW': RAW_FILE}


def _obs(kind):
    for p in sorted((DATA / 'stations').glob(f'stations_{kind}_observations_surface_*.zarr')):
        yield p, xr.open_zarr(p)


def _valid(raw):
    return pd.DatetimeIndex(raw.time.values) + pd.Timedelta(hours=48)


def training_rates(stations):
    """Frost rate of each station in the training observations valid before 2017-01-01 (cold season / full year)."""
    out = {}
    for _, o in _obs('reforecasts'):
        a = o.t2m.isel(step=STEP).transpose('station_id', 'time', 'year').values
        t = pd.DatetimeIndex(o.time.values)
        vd = np.array([[(x - pd.DateOffset(years=int(21 - y)) + pd.Timedelta(hours=48)).to_datetime64()
                        for y in o.year.values] for x in t])
        use = vd < np.datetime64('2017-01-01')
        cold = np.isin(pd.DatetimeIndex(vd.ravel()).month.values.reshape(vd.shape), COLD)
        for i, s in enumerate(o.station_id.values):
            r = []
            for m in (use & cold, use):
                x = a[i][m]
                x = x[~np.isnan(x)]
                r.append((x < ZERO).mean() if x.size else np.nan)
            out[int(s)] = r
    return np.array([out[int(s)] for s in stations])


def design():
    """Cases with an observation at the 120 stations: station, valid date, ISO week, spell, cold flag, training rates."""
    raw = xr.open_dataset(OUT / RAW_FILE)
    ids = np.array([int(i) for i in raw.station_id.values])
    valid = _valid(raw)
    rows = []
    for _, o in _obs('forecasts'):
        m = ~o.t2m.isel(step=STEP).isnull().transpose('station_id', 'time').values
        for i, s in enumerate(o.station_id.values):
            if int(s) in ids:
                d = np.flatnonzero(m[i])
                rows.append(pd.DataFrame({'station': int(s), 'day': d}))
    df = pd.concat(rows, ignore_index=True).sort_values(['day', 'station'], kind='stable').reset_index(drop=True)
    df['valid'] = valid[df.day]
    iso = df.valid.dt.isocalendar()
    df['week'] = iso.year.astype(int) * 100 + iso.week.astype(int)
    df['cold'] = df.valid.dt.month.isin(COLD)
    df['spell'] = np.select([df.valid < '2017-04-01', df.valid < '2018-04-01'], [0, 1], 2)
    st = np.array(sorted(df.station.unique()))
    r = pd.DataFrame(training_rates(st), index=st, columns=['rate_cold', 'rate_year'])
    df = df.join(r, on='station')
    c = df[df.cold]
    assert (c.station.nunique(), c.day.nunique(), c.week.nunique(), len(c), len(df)) == (120, 302, 45, 35935, 86742)
    return df


def blocks(df, k):
    """Clusters of k consecutive weeks within each cold spell."""
    code = np.empty(len(df), dtype=int)
    for s in (0, 1, 2):
        m = (df.spell == s).to_numpy()
        wk = np.unique(df.week[m])
        code[m] = s * 1000 + np.searchsorted(wk, df.week[m]) // k
    return code


def forecasts(df):
    """(n, 51) values of every method at the cases of df, plus RAW-LR."""
    raw = xr.open_dataset(OUT / RAW_FILE)
    ids = np.array([int(i) for i in raw.station_id.values])
    pos = {int(s): i for i, s in enumerate(ids)}
    x = {}
    for k, f in FILES.items():
        ds = xr.open_dataset(OUT / f)
        d = ds.t2m.isel(step=STEP).transpose('station_id', 'time', 'number').values.astype('float64')
        if 'station_id' in ds.variables:
            own = {int(s): i for i, s in enumerate(ds.station_id.values)}
            assert np.array_equal(ds.time.values, raw.time.values), k
        else:
            assert k == 'ANET'                # no coordinates: order of the raw file (plan, section 1)
            own = pos
        x[k] = d[df.station.map(own).to_numpy(), df.day.to_numpy()]
    dz = raw.station_altitude.values - raw.model_orography.values
    x['RAW-LR'] = x['RAW'] - LAPSE * dz[df.station.map(pos).to_numpy()][:, None]
    for k, v in x.items():
        assert k == 'AR-EMOS' or not np.isnan(v).any(), k
    return x


def scores(v):
    """Primary score Phi((273.15 - m) / s), S1 (minus the mean) and S2 (share of the 51 values below 273.15 K)."""
    from scipy.stats import norm
    m, s = v.mean(1), v.std(1, ddof=1)
    with np.errstate(invalid='ignore'):
        share = np.where(np.isnan(v).any(1), np.nan, (v < ZERO).mean(1))
    return {'phi': norm.cdf((ZERO - m) / s), 'mean': -m, 'share': share}


def labels(df):
    """Frost labels of the test period. Reads the test observations: only for the single run of the analysis."""
    out = np.full(len(df), np.nan)
    for _, o in _obs('forecasts'):
        a = o.t2m.isel(step=STEP).transpose('station_id', 'time').values
        own = {int(s): i for i, s in enumerate(o.station_id.values)}
        m = df.station.isin(list(own)).to_numpy()
        out[m] = a[df.station[m].map(own).to_numpy(), df.day[m].to_numpy()]
    assert not np.isnan(out).any() and 200 < out.min() and out.max() < 330
    return (out < ZERO).astype(int)
