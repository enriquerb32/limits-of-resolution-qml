#!/usr/bin/env python3
"""
exp79_eupp_calibration.py - step A of audit/plan_eupp.txt: calibration on the EUPPBench mask, without test labels
=====================================================================================================================
qml_resolution.calibrate_design on the 35,935 cold-season cases (45 weeks as ordered clusters, 120 stations as strata,
base rates = training frost rates), with the settings fixed in the plan. Reads no value of a test observation.

  python code/local_experiments/exp79_eupp_calibration.py      (environment with xarray, netCDF4, zarr)
Output: results/local_exp79_eupp_calibration.json (refuses to overwrite)
"""
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import eupp_common as ec  # noqa: E402
from qml_resolution import __version__, calibrate_design, default_scenarios  # noqa: E402

OUT = ec.ROOT / 'results' / 'local_exp79_eupp_calibration.json'


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists')
    df = ec.design()
    df = df[df.cold]
    t0 = time.time()
    sc = default_scenarios(stratified=True, ordered=True, rho=0.97)
    rows = calibrate_design(df.week.to_numpy(), df.rate_cold.to_numpy(), df.station.to_numpy(), scenarios=sc, auc=0.95,
                            deltas=[0.0, 0.01, 0.02], reps=1000, random_state=2026)
    ind = [r for r in rows if not r.scenario.startswith('AR(1)')]
    ok = all(0.93 <= c <= 0.97 for r in ind for c in (r.coverage_cr2, r.coverage_cr2_within))
    thr = next(r for r in rows if r.scenario == 'independent' and r.delta == 0.0)
    res = dict(version=__version__, n=len(df), weeks=int(df.week.nunique()), stations=int(df.station.nunique()),
               mean_training_rate=float(df.rate_cold.mean()), scenarios=[asdict(s) for s in sc],
               rows=[asdict(r) for r in rows], calibrated=ok,
               floor_threshold=dict(pooled=thr.ratio_q05, within=thr.ratio_q05_within), seconds=time.time() - t0)
    OUT.write_text(json.dumps(res, indent=1), encoding='utf-8')
    for r in rows:
        print(f'{r.scenario:28s} d={r.delta:.2f} CR2 {r.coverage_cr2:.3f} within {r.coverage_cr2_within:.3f} | DeLong '
              f'{r.coverage_delong:.3f} {r.coverage_delong_within:.3f} | q05 {r.ratio_q05:.3f} {r.ratio_q05_within:.3f} '
              f'| both {r.resolved_both:.3f} disc {r.discarded}')
    print('calibrated', ok, res['floor_threshold'], round(res['seconds']), 's')


if __name__ == '__main__':
    main()
