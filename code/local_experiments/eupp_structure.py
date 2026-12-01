#!/usr/bin/env python3
"""
eupp_structure.py - structure of the EUPPBench inputs, BEFORE the plan is fixed
=====================================================================================================================
Prints dimensions, coordinates, missing-value patterns and alignment of the forecasts, of the test-period observations
and of the TRAINING observations. It joins no forecast with any observation, computes no score of any method, and does
not look at the values of the test-period observations (only whether they are missing).
Training observations (reforecast period) are used for base rates, as the plan needs them.

  python -I code/local_experiments/eupp_structure.py data/external/eupp   (environment with xarray, netCDF4, zarr)
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

root = Path(sys.argv[1])
STEP48 = np.timedelta64(48, 'h')


def brief(name, da):
    print(f'  {name}: dims {dict(da.sizes)} dtype {da.dtype} attrs {({k: v for k, v in da.attrs.items() if len(str(v)) < 80})}')


print('== forecasts')
ref = None
for p in sorted((root / 'outputs').glob('*.nc')):
    ds = xr.open_dataset(p)
    print(p.name)
    for k, v in ds.data_vars.items():
        brief(k, v)
    for k, v in ds.coords.items():
        if v.ndim == 1:
            print(f'    coord {k} ({v.size}): {v.values[:3]} ... {v.values[-2:]}')
        else:
            print(f'    coord {k} dims {v.dims}')
    ds.close()
print('== stations')
for p in sorted((root / 'stations').glob('*.zarr')):
    try:
        ds = xr.open_zarr(p)
    except Exception as e:  # noqa: BLE001
        print(p.name, 'NOT OPENED', repr(e)[:200])
        continue
    print(p.name)
    for k, v in ds.data_vars.items():
        brief(k, v)
    for k, v in ds.coords.items():
        if v.ndim == 1 and k != 'land_usage':
            print(f'    coord {k} ({v.size}): {v.values[:3]} ... {v.values[-2:]}')
    ds.close()
