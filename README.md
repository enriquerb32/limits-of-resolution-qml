# When Can a Benchmark Tell Two Models Apart?

Code, data and reproducibility package for **"When Can a Benchmark Tell Two Models Apart? A Protocol and Software for Clustered Test Sets" (formerly "Limits of Resolution in Small Machine-Learning Benchmarks", the name that the repository and the earlier Zenodo records keep)** (Enrique Real, ORCID [0009-0006-3862-9797](https://orcid.org/0009-0006-3862-9797)).

The reusable software is the Python package **`benchres`** (for *benchmark resolution*; in `src/benchres/`), which is not specific to quantum models. The repository keeps its original QML-specific name, `limits-of-resolution-qml`, for provenance, and the package keeps its former name, `qml_resolution`, as an alias, because the deposited plans, archived scripts and logs use it. New code should `import benchres`.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24451522.svg)](https://doi.org/10.5281/zenodo.24451522)
[![CI](https://github.com/enriquerb32/limits-of-resolution-qml/actions/workflows/ci.yml/badge.svg)](https://github.com/enriquerb32/limits-of-resolution-qml/actions/workflows/ci.yml)
[![Reproducibility](https://github.com/enriquerb32/limits-of-resolution-qml/actions/workflows/reproducibility.yml/badge.svg)](https://github.com/enriquerb32/limits-of-resolution-qml/actions/workflows/reproducibility.yml)
[![Coverage: 100%](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)](pyproject.toml)
[![Typed: mypy strict](https://img.shields.io/badge/types-mypy%20strict-blue.svg)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![PennyLane 0.45](https://img.shields.io/badge/PennyLane-0.45-blueviolet.svg)](https://pennylane.ai/)
[![Code: MIT](https://img.shields.io/badge/Code-MIT-yellow.svg)](LICENSE)
[![Data and text: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Text-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

> [!IMPORTANT]
> This is **version 2** of the paper and code (corrected data pipeline, tuned baselines, pinned environment; see [What changed in v2](#2-what-changed-in-v2)). The archived results of the original version (v1) are kept unchanged in `results_v1/`.
>
> **Paper:** [`paper/main.pdf`](paper/main.pdf) · **Supplement:** [`paper/supp.pdf`](paper/supp.pdf) · **Archived analyses:** [`paper/archived_analyses.pdf`](paper/archived_analyses.pdf)

The repository has two parts:

* **`benchres`** (`src/`): a small, typed and fully tested Python library for the inference the paper relies on: rank AUC, seed-averaged paired DeLong tests, cluster bootstrap and jackknife for clustered test sets, and minimum detectable differences. It depends only on NumPy and SciPy and can be used in any benchmark that stores test-set scores. It was called `qml_resolution` until December 2026; that name is kept as an alias (`src/qml_resolution/`, the same modules), so the archived scripts in `code/`, the deposited plans and the logs that name it still run, but new code should `import benchres`.
* **The research pipeline** (`code/`, `scripts/`, `results/`): data processing, the classical and hybrid quantum models (PennyLane + PyTorch), the 15-seed experiments, and every analysis behind the tables of the paper, with the archived per-seed test probabilities.

---

## 1. What the paper asks and finds

How large an AUC difference can a benchmark with grouped test cases resolve, and how much does the verdict depend on the interval? The paper gives a ten-item protocol and software, tests them where the truth is known, and applies them to two case studies.

* **Validation.** In simulations, the number of groups, not of rows, sets the floor of resolution. On a semi-synthetic benchmark with known truth, the cluster-robust (CR2) intervals covered the true difference at 0.90–0.98 and DeLong at 0.51–0.89.
* **First case study: wet months.** Classical and quantum–classical models at four Western Mediterranean stations (533 test station-months, 19 years), refitted under a deposited plan. The detectable differences are 0.010–0.039 AUC between models and 0.032–0.059 against the climatology. No learned model is resolved above the climatology, nor the circuit above its classical controls.
* **Second case study: archived frost forecasts.** EUPPBench (35,935 cases, 120 stations, 45 weeks), under a plan deposited before any observed label was read. Three of five differences are resolved after Holm; only one keeps its verdict with longer clusters.

The *archived pipeline* (529 test station-months) is an earlier run of the first case study. Its results are kept and used in the sections below that name it.

---

## 2. What changed in v2

v2 changes the data pipeline and the environment, not the models or the statistics.

| Issue (v1) | v2 |
|---|---|
| Daily inner join of five files: a missing pressure or wind day removed that day's rain; 23 % of the test months incomplete; Valencia and San Javier almost absent after 2012 | `code/etl_v2.py`: full calendar per station; the label is the monthly sum of the precipitation file alone, defined when at most `V2_MAX_MISSING` (3) days are missing |
| Missing precipitation and sunshine set to 0; covariates forward/backward filled over any gap | missing stays missing; monthly means over observed days (>= 10); gaps of at most `V2_INTERP_MONTHS` (2) months interpolated; windows without features or lags are dropped, not filled |
| Months with < 10 joined days dropped and the rest concatenated (windows could jump over gaps) | every calendar month kept; windows are calendar-contiguous |
| ET0 with a constant wind (u2 = 2 m/s) | ET0 with the observed wind, u2 = 0.748 u10 (FAO-56 eq. 47) |
| JJA ET0 total summed over whatever summer months were present | JJA total requires the three months |
| Tree baselines with manual hyperparameters; XGBoost without search or early stopping | `exp40_v2_tune.py`: Optuna (TPE, 50 trials, declared spaces) for both; XGBoost stops early on the validation AUC |
| Mixed environments (scikit-learn 1.6.1 on Colab, 1.9.1 locally; XGBoost version not recorded) | one environment, `requirements-v2.lock` (hashes), `results_v2_environment.txt`, fixed thread count |

New analyses in v2: `QTL_TENSOR1` in `exp27_controls.py` (the 81-function tensor basis that spans the R_Y-embedding head exactly), the angle distribution and a random-weight R² reference in `exp34_circuit_spectrum.py --part A`, the teacher-circuit positive control `exp38_teacher_control.py`, the cancellation diagnostic `exp37_cancellation.py`, the SEAS5 reference `exp33_seas5_reference.py` and the second panel `exp32_second_panel.py`.

**Switch.** Every script is selected by the environment variable `LOR_DATASET=v2`; without it the scripts behave as v1. The analyses read the v1 archive names (`..._fixet0_p60_28.1_...`); in v2 these files hold v2 results (the v2 $P_{60}$ is stored in the archive JSON as `threshold`). `results/` holds the v2 archives and `results_v1/` the unchanged v1 archives.

---

## 3. Using the library

```bash
pip install -e .            # library only: NumPy + SciPy
pip install -e ".[dev]"     # + test, lint and type-check tools
```

```python
import numpy as np
from benchres import paired_delong, cluster_bootstrap_delta, percentile_ci, jackknife_delta, mde

z = np.load("results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz")
y, years = z["y_te"], np.load("results/years_te.npy")
rf, hybrid = z["RF_2273_probs"], z["LSTM_QNN_probs"]          # archived pipeline: (15 seeds, 529 rows) each

test = paired_delong(y, rf, hybrid)                              # seed-mean difference, iid rows
print(f"delta={test.delta:+.4f}  se={test.se:.4f}  p={test.p_value:.3f}  MDE={mde(test.se):.3f}")

block = cluster_bootstrap_delta(y, rf, hybrid, years, n_boot=2000, random_state=0)
two_way = cluster_bootstrap_delta(y, rf, hybrid, years, n_boot=2000, resample_seeds=True)
print("year-block CI", percentile_ci(block), "years x seeds CI", percentile_ci(two_way))
print("jackknife", jackknife_delta(y, rf, hybrid, years).ci())
```

How well does the interval cover on this test design, under the simulated forms of dependence? (No model needed; about 10 s on a laptop for the 533-row, 19-year layout of the paper, without strata.)

```python
from benchres import calibrate_design, stratum_base_rates

# Base rates from the test labels make this a diagnostic of the finished test set;
# before training, take them from training or historical data.
for c in calibrate_design(years, y.mean()):                      # 1,000 simulated test sets per row
    print(f"{c.scenario:26s} delta={c.delta:.2f}  coverage CR2 {c.coverage_cr2:.3f}  DeLong {c.coverage_delong:.3f}")
# With strata, e.g. stations: calibrate_design(years, stratum_base_rates(y, stations), stations, ordered=True)
# also gives the within-stratum AUC and the rule that needs both metrics.
```

From any estimator with the scikit-learn interface (scikit-learn, XGBoost, LightGBM, skorch for PyTorch) to a comparison on a grouped test set, for the AUC or for any mean of per-case losses (MSE, MAE, log-loss, Brier score, 0-1 loss):

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from benchres import case_losses, cluster_robust_loss_delta, save_scores, seed_predictions

# one row of test predictions per training seed; random_state is set to each seed
rf = seed_predictions(RandomForestRegressor(), x_train, y_train, x_test, seeds=range(5), method="predict")
ridge = seed_predictions(Ridge(), x_train, y_train, x_test, seeds=range(5), method="predict")
res = cluster_robust_loss_delta(case_losses(y_test, rf), case_losses(y_test, ridge), groups_test)  # MSE
print(res.delta, res.ci())                                       # negative: RF has the lower error
save_scores("scores.npz", y_test, groups_test, {"RF": rf, "Ridge": ridge}, clusters_key="groups")
```

`examples/sklearn_losses.py` runs this on synthetic grouped data, for a regression and a classification, and prints next to each CR2 interval what an interval that treats the test cases as independent would conclude.

| Module | Contents |
|---|---|
| `benchres.collect` | `seed_predictions` (per-seed test predictions from any estimator with `fit`), `case_losses` (squared, absolute, log and 0-1 losses), `save_scores` / `load_scores` (the `.npz` archive that `python -m benchres.report` reads) |
| `benchres.auc` | `rank_auc`, `delong_components`, `delong_covariance`, `paired_delong` (one run or S seeds per model) |
| `benchres.resampling` | `cluster_bootstrap_aucs`, `cluster_bootstrap_delta` (paired; optional seed resampling), `jackknife_delta`, `percentile_ci`, `cluster_robust_loss_delta` (CR2 for any mean of per-case losses; from 2.4.0) |
| `benchres.calibration` | `calibrate_design` (coverage, false positives and power of CR2 and DeLong on simulated test sets with the layout of the study; item 3 of the protocol), `Scenario`, `default_scenarios`, `stratum_base_rates` |
| `benchres.decision` | `holm`, `joint_holm` (Holm on the joint p-value of several co-primary metrics within a declared family; `JointVerdict`) |
| `benchres.verdict` | `decide`, `explain` (from 2.5.0: each verdict of a declared family in plain words, with the protocol's labels before and after Holm; adds no test), `clusters_needed` |
| `benchres.power` | `mde`, `mde_factor`, `hanley_mcneil_se`, `paired_mde_hanley_mcneil`, `seed_share` |

---

## 4. Installation of the full pipeline

Python 3.12 is the version used for the Docker image and the reported results.

```bash
git clone https://github.com/enriquerb32/limits-of-resolution-qml.git
cd limits-of-resolution-qml

# Option A: uv with the hashed lockfile (recommended, exact versions)
uv venv .venv --python 3.12
source .venv/bin/activate       # Windows: .venv\Scripts\activate
uv pip install --require-hashes -r requirements-v2.lock     # v2 environment (v1: requirements.lock)
uv pip install --no-deps -e .

# Option B: pip with version ranges
python -m venv .venv && source .venv/bin/activate
pip install -e ".[pipeline,dev]"

# Option C: conda
conda env create -f environment.yml && conda activate qml-resolution
```

The lockfile fixes exact versions with SHA-256 hashes (`requirements-v2.lock` from `requirements-v2.in`; the versions used for the v2 results are recorded in `results_v2_environment.txt`). Hardware and BLAS threading can still change floating-point summation order in the last digits; for the closest match set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

---

## 5. Reproducing the paper

Everything except model training runs from the archived results in `results/` and needs no GPU.

The headline v2 quantities and tables are computed from the archives, without training, by:

```bash
python code/local_experiments/exp42_v2_summary.py results   # AUCs, paired DeLong, cluster SEs, bootstraps, MDEs -> results/local_exp42_v2_summary.json
python code/local_experiments/exp43_v2_tables.py results    # noise budget, Brier, within-station AUC, resolution curve -> results/local_exp43_v2_tables.json
```

To rerun any other script on the v2 data, set `LOR_DATASET=v2` first (PowerShell: `$env:LOR_DATASET = "v2"`; bash: `export LOR_DATASET=v2`).

```bash
make check       # figures, partition table, parameter counts, traceability audits and manuscript tables
make manuscript  # every number in the main-text tables of paper/main.tex against the archived v2 results
make test        # full test suite (library, quantum circuit and controls, manuscript, archived-result regressions)
```

How the claims of the manuscript are tied to the archives:

* `tests/manuscript/test_v2_tables.py` reads the numbers **as printed** in the numerical main-text tables, the abstract and the running text of `paper/main.tex` and checks that each one is the rounding of the archived value (`results/local_exp42_v2_summary.json`, `local_exp43_v2_tables.json`, `local_exp33_seas5_orig.json`, `local_exp32_panel2_med2v2.json`, `test_meta.csv`). Editing a number in the paper without changing the archive, or the reverse, fails the suite.
* `tests/test_reproducibility.py` regenerates `local_exp42_v2_summary.json` and `local_exp43_v2_tables.json` from the archived per-seed probabilities and requires agreement to $10^{-12}$ (about 10 minutes).
* `tests/regression/` checks the `benchres` library against those archives (its DeLong, AUC and jackknife implementations are independent of the scripts).
* `scripts/build_traceability_v2.py` writes `audit/03_traceability_v2.csv` (47 claims of the v2 text and the Supplement). `scripts/build_traceability.py` writes `audit/01_traceability_v1.csv` for the v1 manuscript against `results_v1/` (98 claims).

### Retraining (long-running, optional)

```bash
python code/main.py --use-checkpoints --output out         # statistics and figures from stored checkpoints
python code/main.py --skip-qml --force-retrain             # classical baselines only
python code/main.py --force-retrain                        # full canonical pipeline including the circuits
python code/local_experiments/exp17_hybrids_multiseed.py --fix-et0 --p60 28.1 \
    --models RF_2273 PureLSTM CTRL_LINEAR4D LSTM_QNN LSTM_PIQNN LBL_QNN LSTM_QTL   # core experiment (Table 5)
```

Noiseless circuit simulation is CPU-bound and the 15-seed core experiment takes hours on a workstation. Retrained results can differ slightly from the archived ones (hardware, library versions), so the statistics of the paper are computed from the archived probabilities.

### Docker

```bash
docker build -t limits-qml .
docker run --rm -v "$PWD/out:/app/out" limits-qml                                   # figures from results/
docker run --rm -v "$PWD/audit:/app/audit" limits-qml python scripts/build_traceability.py
docker run --rm limits-qml python -m pytest tests/unit tests/regression tests/quantum
```

The image contains `src/`, `code/`, `scripts/`, `results/` and `tests/`; checkpoints and raw data are not baked in.

---

## 6. Mapping paper items to code

Commands run from the repository root.

### 6.1 Refit under the deposited plan (primary results of the case study)

Plan: `audit/refit_plan_v3.txt` (doi:10.5281/zenodo.24466944). The run used a clean worktree and `python code/local_experiments/refit_v3_run.py --phase trees|search|final|teacher|analysis`, each phase followed by its date audit (`scripts/refit_audit.py`); outputs, audits, logs and a SHA-256 manifest are archived in `results/refit_v3/`. Every row is checked by `tests/manuscript/test_refit_v3.py`.

| Paper item (LaTeX label) | What it is | Archived output | Computed by |
|---|---|---|---|
| S `tab:budget` (a) | Noise budget of one pooled AUC | `results/refit_v3/analysis.json` (`noise_budget`; block fields over all 15 seeds, replaced after the run, Supplement deviation ix) | `exp68_refit_v3_analysis.py` |
| M `fig:external_coverage` (Figure 4) | Coverage on the semi-synthetic benchmark by scenario, contrast and procedure | `results/json/results_exp65_external_v2_score.json`, `results/local_exp86_external_cr1z.json`, `results/local_exp87_external_jackknife_wild.json` | `scripts/make_validation_figs.py` (seconds) |
| M `fig:eupp` (Figure 5) | EUPPBench F1-F5, DeLong and CR2 intervals on both metrics | `results/local_exp80_eupp_analysis.json` | `scripts/make_validation_figs.py` (seconds) |
| S `tab:primary_cal` (b) | Calibration with 5 and 8 clusters, low prevalence, clusters without positives, AUC 0.97 (added after the results, not in the plan) | `results/local_exp91_extended_grid.json` | `exp91_extended_grid.py` (a few minutes, 6 processes) |
| S `tab:precip_years`, `app:noise_budget`, `app:external`; M `tab:two_cases` | Statistics review: lag-1 autocorrelation of the yearly cluster sums, class-weighted leverage in CR2, Monte Carlo bias on the semi-synthetic test sets, design effects and implied within-cluster correlation (added after the results, not in the plan) | `results/local_exp96_review_checks.json` | `exp96_review_checks.py` (seconds; reads saved predictions and outputs only) |
| M `fig:power_planning`; S `app:refit_plan` | Software review: power of the two-metric rule on the 533-case design (calibrate_design, 2,000 test sets per cell), planning MDE against K, m and rho, and the spread of validation AUC with and without the three starts (added after the results, not in the plan) | `results/local_exp97_power_planning.json` | `exp97_power_planning.py` (about 5 min); figure: `scripts/make_power_planning_fig.py` |
| S `tab:eupp_weeks` | EUPPBench: autocorrelation of the weekly cluster sums and coverage with blocks of 1, 2 and 4 weeks (added after the results, not in the plan) | `results/local_exp90_eupp_week_dependence.json` | `exp90_eupp_week_dependence.py` (needs xarray, netcdf4 and zarr and the EUPPBench forecast files; reads the saved labels of exp80) |
| M `sec:eupp`; S `app:eupp` | Meteorology review: shape of each method's 51 values (EMOS, DRN and AR-EMOS are normal quantiles at fixed levels, so the primary score ranks their cases as their own distributions do) and the declared family with each method's own distribution (added after the results, not in the plan) | `results/local_exp99_eupp_quantile_shape.json` | `exp99_eupp_quantile_shape.py` (a few minutes; needs xarray, netcdf4 and zarr and the EUPPBench forecast files; reads the saved labels of exp80) |
| M `sec:eupp`; S `app:eupp` | Second review round: the own-distribution variant with the members of MBM, ANET and RAW-LR interpolated into a continuous distribution (positions k/52, normal-shaped tails), so that no case ties, and the share of frost and other cases whose share score is exactly 0 (added after the results, not in the plan) | `results/local_exp100_eupp_interpolated_members.json` | `exp100_eupp_interpolated_members.py` (a few minutes; needs xarray, netcdf4 and zarr and the EUPPBench forecast files; reads the saved labels of exp80) |
| M `sec:reference`; S `app:verdicts`, `app:refs` | Meteorology review: AUC over pairs of the same station and calendar month, where the climatology is constant, against the climatology (CR2, calendar years; added after the results, not in the plan) | `results/local_exp98_station_month_auc.json` | `exp98_station_month_auc.py` (seconds; reads the archived refit predictions only) |
| M `tab:eupp` (Brier column) | EUPPBench: Brier differences of the declared family with unadjusted CR2 intervals (planned secondary metric; a supplement table until 2026-12-13) | `results/local_exp80_eupp_analysis.json` (`brier`) | `scripts/make_eupp_tables.py` (prints the cells) |
| S `tab:budget` (b); M `sec:budget` | Noise budget of the paired difference: seed share for one run and for 15-seed means, declared families, both co-primary metrics (added after the results, not in the plan) | `results/local_exp89_noise_budget_paired.json` | `exp89_noise_budget_paired.py` (about a minute; reads the archived refit predictions only) |
| M `tab:paired_ci`, S `fig:paired_ci` | Primary families on both co-primary metrics; forest plot of every family, interface controls included (in the supplement since 2026-12-14) | `results/refit_v3/analysis.json` (`families`, `secondary`) | `exp68_refit_v3_analysis.py`; figure: `scripts/make_forest_v3.py` |
| S `tab:teacher_main` | Planted circuit signals, recovery criterion | `results/refit_v3/teacher_summary.json` | `exp67_teacher_v3.py --combine` |
| `tab:refit_search` | Selected settings and epochs run | `results/refit_v3/search_*.json`, `final_*.json` | `exp66_refit_v3.py --step search/final` |
| `tab:refit_models`, `tab:refit_interface`, `tab:refit_secondary`, `tab:refit_clim`, `tab:refit_brier` | Full refit tables of the supplement | `results/refit_v3/analysis.json` | `exp68_refit_v3_analysis.py`; rows: `scripts/make_refit_tables.py` |
| — | Station, month, year and label of the 533 test rows, in prediction order (added after the run, not in the manifest) | `results/refit_v3/test_rows.csv` | `export_refit_v3_test_rows.py` (needs the raw daily records; checks the order against `analysis.json`) |
| `tab:paired_delong` | DeLong p-values and MDEs of the main paired table | `results/refit_v3/analysis.json` | `exp68_refit_v3_analysis.py` |
| `tab:cr2_seeds` | CR2 with the seed variance added, on the refit contrasts (not in the plan) | `results/local_exp75_cr2_plus_seeds.json` | `exp75_cr2_plus_seeds.py` (seconds; reads `analysis.json` only) |
| `tab:refit_vs_archived` | Archived pipeline against the refit on the 529 common windows | `results/local_exp69_archived_vs_refit_v3.json` | `exp69_archived_vs_refit_v3.py --v3 <refit results/>` |
| §3.4, §5.4, S deviation (viii) | Joint-$p$ Holm sensitivity (max of the two co-primary $p$-values; not in the plan) | `results/local_exp70_joint_holm.json` | `exp70_joint_holm.py` (reads `results/refit_v3/analysis.json` only) |
| S `app:two_stations`, deviation table | Declared families on Alicante and Barcelona only (441 test cases; not in the plan, added after the results) | `results/local_exp82_two_stations.json` | `exp82_two_stations.py` (seconds; archived predictions only) |
| S `sec:lookahead` (label completeness), deviation table | Missing days in the target months of the 533 test cases of the refit (all complete; exp47 covered the 529 of the archived pipeline) | `results/local_exp83_label_completeness_533.json` | `exp83_label_completeness_533.py` with `LOR_DATASET=v2` (about a minute) |
| §5.2, S `tab:deviations` | Trees re-tuned with 30 trials, the neural models' budget (protocol item 6; not in the plan, added after the results): same settings, same test predictions | `results/local_exp85_trees_30_trials.json`, `results/exp85_trees_30/` | `exp85_trees_30_trials.py` with `LOR_DATASET=v2 V2_CAUSAL=1` and the v2 environment (about 3 min; writes nothing to `results/json` or `results/refit_v3`) |

### 6.1.1 Feature names (Supplement, `tab:glossary`)

The supplement names the 35 predictors descriptively; the code uses these tokens (`code/local_experiments/dataset_v2.py`).

| Feature in `tab:glossary` | Code token |
|---|---|
| Precipitation lags (12) | `precip_lag_1` … `precip_lag_12` |
| Pressure variability | `dp_std` |
| Mean pressure | `pmed` |
| Diurnal temperature range | `t_rango` |
| Mean wind speed | `veloc_ms` |
| Evapotranspiration | `et0_sum` |
| Summer evapotranspiration | `et0_verano_prev` |
| Evapotranspiration lags | `et0_lag1m`, `et0_lag3m` |
| Evaporative deficit | `fao_evapo_deficit` |
| Pressure-variability ratio × wind speed | `vuln_costera` |
| Pressure anomaly | `iap` |
| Wind-gust anomaly | `ia_racha` |
| Temperature anomaly | `t_anomaly` |
| Pressure-variability ratio | `ib` |
| Relative sunshine | `iir` |
| Three-month change in temperature anomaly | `choque_clausius` |
| Summer ET₀ × pressure variability | `potencial_convectivo` |
| Target month (sine, cosine) | `mes_sin`, `mes_cos` |
| Station indicators | `ciudad_*` |

### 6.2 Archived pipeline, design calibrations and external benchmark

Items are given by their LaTeX label in `paper/main.tex` (M), `paper/supp.tex` (S) or the record of archived analyses `paper/archived_analyses.tex` (A), so that they do not change when tables are renumbered. `run_v2.ps1` runs the whole chain (training needs the raw AEMET records). Each row is checked by `tests/manuscript/test_v2_tables.py` unless stated.

| Paper item | What it is | Archived output | Computed by (no training) | Predictions from (training) |
|---|---|---|---|---|
| S `tab:station_coverage` | Test windows and prevalence by station | `results/test_meta.csv`, `results/panel_v2_monthly.csv` | `scripts/make_partition_table.py` | `export_test_meta.py` |
| archived counterpart of S `tab:budget` | Noise budget: SE of one AUC, seed SD, seed share | `results/local_exp43_v2_tables.json` (`noise_budget`) | `exp43_v2_tables.py results` | `exp17`, `exp41`, `exp27` |
| archived counterpart of M `tab:paired_ci` | Paired comparisons of the classical models | `results/local_exp42_v2_summary.json` (`pairs`) | `exp42_v2_summary.py results` | `exp41_v2_classical.py` |
| M `fig:inference_map`; S `fig:architecture` | Inference map; hybrid and its interface controls | TikZ in `paper/main.tex` and `paper/supp.tex` | — | — |
| S `fig:design` | Study design: windows per station and year, test-year clusters | `results/panel_causal_windows.csv`, `paper/figs/fig_design.pdf` | `scripts/make_design_plot.py` | `LOR_DATASET=v2 V2_CAUSAL=1 export_causal_windows.py` (needs the daily data) |
| Earlier forest plot (archived pipeline; replaced by S `fig:paired_ci`, see 6.1) | Forest plot of the archived paired tables | not in the paper | `scripts/make_forest_plot.py` | — |
| M `fig:calibration` | Calibration of the candidate procedures | `paper/figs/fig_calibration.pdf` | `scripts/make_calibration_plot.py` | — |
| M `box:example` (Box 2) | Code example and its output: RF against the standalone LSTM, and `calibrate_design` on the 533-case design | `scores.npz` (labels, years, stations, 15-seed probabilities of both models) | `scripts/make_box_scores.py`, then the code of Box 2; checked by `tests/manuscript/test_code_example.py` | — |
| CI check of CR2 against R clubSandwich | Implementation check (S `app:package`) | — | `.github/workflows/ci.yml` | — |
| A `fig:sensitivity` | Sensitivity of the resolved verdicts to the robustness checks | `paper/figs/fig_sensitivity.pdf` | `scripts/make_sensitivity_plot.py` | — |
| M `sec:design`, `fig:clusters_rows`; S `app:clusters_rows` | Clusters against rows: normal-approximation MDE (Monte Carlo SD) by number of clusters and rows per cluster | `results/local_exp54_power_clusters_rows.json` | `exp54_power_clusters_rows.py`; figure: `scripts/make_clusters_rows_plot.py` | — |
| A `tab:seas5`, `tab:seas5_blends` | References under the primary procedure: models against the climatology (`tab:seas5`); SEAS5 at both leads, incremental and replacement combinations (`tab:seas5_blends`) | `results/local_exp55_review_closing.json` (`seas5`), `local_exp42_v2_summary.json`, `local_exp49_review_minor.json` | `exp55_review_closing.py` | — |
| S `tab:panel2`, MDE CR2 column | CR2 resolution of the second panel against the scaled first-panel value | `results/local_exp55_review_closing.json` (`panel2_mde`) | `exp55_review_closing.py` | — |
| A `tab:causal`, Linear-4D row of `tab:lookahead` | Primary families on the causal refits (529 common and 533 own rows), Holm, 1–3-year clusters | `results/local_exp55_review_closing.json` (`causal`) | `exp55_review_closing.py` | `run_v2.ps1` steps `03b_core_causal`, `03c_linear4d_causal` |
| S `app:panel2` (lookahead); M `sec:replication` | Truncation test of the second panel; `tab:panel2` without the two windows eligible only with later data | `results/local_exp56_panel2_truncation.json`, `results/exp56_panel2_truncation_rows.csv` | `LOR_DATASET=v2 exp56_panel2_truncation.py` (~1.5 h) | — |
| S `tab:verdicts` | Summary of the verdicts: evidence, robustness and status | — (compiled from the tables and figures it cites) | — | — |
| M `sec:design`; A `tab:mde_ci`, `tab:tost` | Uncertainty of the CR2 MDE ($\chi^2_\nu$ and year bootstrap); TOST at $\pm0.01$ of the circuits against their interface controls | `results/local_exp57_mde_ci_equivalence.json` | `exp57_mde_ci_equivalence.py` (~1 min) | — |
| S `tab:hm_mde` | Hanley–McNeil MDE by test size and prevalence | — | `benchres.paired_mde_hanley_mcneil` | — |
| A `fig:resolution`, `tab:resolution` | Empirical resolution curve (supplement) | `results/local_exp43_v2_tables.json` (`resolution_curve`) | `exp43_v2_tables.py results`; figure: `scripts/make_resolution_plot.py` | as `tab:case_all` |
| A `tab:case_all` | 15-seed AUC of every model and control | `results/local_exp42_v2_summary.json` (`models`) | `exp42_v2_summary.py results` | `exp17`, `exp27_controls.py`, `exp30_fourier_full.py` |
| A `tab:controls`, `tab:controls_more`, `tab:qtl_paired` | `LSTM+QNN` against Random Forest, the LSTM, Linear-4D, Fourier surrogates and frozen circuits (`tab:controls`, `tab:controls_more`); `LSTM+QTL` and its controls (`tab:qtl_paired`) | `results/local_exp42_v2_summary.json` (`pairs`) | `exp42_v2_summary.py results` | as `tab:case_all` |
| A `tab:teacher_single` | Positive control: heads given the angles of a teacher circuit | `results/local_exp38_teacher_control_interface.json` | — | `exp38_teacher_control.py --mode interface --seeds 5` |
| A `tab:brier` | Brier score, skill and calibration, raw and Platt | `results/local_exp43_v2_tables.json` (`brier_raw`, `recal_orig`) | `exp43_v2_tables.py results` | `exp28_labels_recalibration.py --label orig` |
| A `tab:within` | Pooled and within-station AUC | `results/local_exp43_v2_tables.json` (`within_station`) | `exp43_v2_tables.py results` | as `tab:case_all` |
| A `tab:stationmonth` | Station × month label | `results/local_exp43_v2_tables.json` (`recal_stationmonth`) | `exp43_v2_tables.py results` | `exp28_labels_recalibration.py --label stationmonth` |
| A `tab:seas5_full`; inputs of `tab:seas5` and `tab:seas5_blends` | SEAS5 scores, DeLong and block intervals | `results/local_exp33_seas5_orig.json` | `exp33_seas5_reference.py --label orig --step analyze` | `--step score` (members in `data/seas5/`) |
| S `tab:panel2`, A `tab:panel2_sm` | Second panel | `results/local_exp32_panel2_med2v2.json` (`pooled`), `results/panel2/med2v2/panel_monthly.csv` | `exp32_second_panel.py --tag med2v2 --step analyze` | `--step etl`, `--step train` |
| A `tab:controls`, `tab:qtl_paired`: primary column | CR2 interval and $p$ with Bell–McCaffrey df | `results/local_exp42_v2_summary.json` (`ci_cr2`, `p_cr2`) | `exp42_v2_summary.py results` | — |
| S `sec:lookahead`, A `tab:lookahead` | Truncation test, interpolation reach, label completeness, causal refits | `results/local_exp47_truncation_audit.json`, `results/exp47_truncation_rows.csv` | `exp47_truncation_audit.py` (~1.5 h), then `exp51_review_extras.py` | causal neural runs: `exp17 ... --out-dir results/causal` with `V2_CAUSAL=1` |
| S `tab:primary_cal` | Calibration of the primary procedure; two-year clusters | `results/local_exp48_primary_calibration.json`, `..._2yr.json` | `exp48_primary_calibration.py --reps 600 --B 299` (~2.5 h) | — |
| M `sec:simulation`; S `tab:within_cal` | Calibration of the within-station AUC and the intersection–union rule on the 533-row refit mask (not in the plan) | `results/local_exp71_within_calibration.json` | `exp71_within_calibration.py --reps 4000` (~7 min) | `LOR_DATASET=v2 V2_CAUSAL=1` (builds the refit test mask) |
| M `sec:reference`; A `app:baserates`, `app:seas5`; S `app:noise_budget` | Within station×month AUC, SEAS5 + climatology increments, analytic population AUC | `results/local_exp49_review_minor.json` | `exp49_review_minor.py` | — |
| A `tab:teacher_archived` | Teachers × strengths × draws, null | `results/local_exp50_teacher_grid.json` | `exp50_teacher_grid.py --seeds 5` (~3 h) | — |
| M `sec:reference`, `sec:replication`; S `app:fewclusters` | CR2 for the SEAS5 contrasts and for the second panel; clusters of 1–3 consecutive years | `results/local_seas5_cr2.json`, `results/local_panel2_cr2.json`, `results/local_cr2_block_sensitivity.json` | `exp51_review_extras.py` | — |
| A `app:emulation`, `tab:common_angles` | Exact emulation of the 15 trained circuits from a 9⁴ grid; heads trained on the frozen angles of each seed | `results/local_exp52_emulation_substitution.json`, `results/json/results_exp52_common_angles_probs.npz` | `exp52_emulation_substitution.py --part E S` (~2.5 h; needs `checkpoints/exp31/`) | — |
| M `sec:external`; S `app:external`; A `tab:external` | External benchmark (California Housing, spatial cells); design recorded in `audit/prediction_external.txt` before any fit | `results/local_exp53_external_benchmark.json` | `exp53_external_benchmark.py` (~10 min; data downloaded to `data/external/`, not redistributed) | — |
| M `sec:external`; S `tab:mde_decomp` | Post hoc decomposition of the a priori MDE of the semi-synthetic benchmark: unequal cluster sizes (`benchres.design_effect`), Hanley–McNeil vs DeLong, implied intraclass correlation (not in the record) | `results/local_exp72_mde_unequal_clusters.json` | `exp72_mde_unequal_clusters.py` (seconds; reads the archived exp65 outputs only) | — |
| S `app:fewclusters` (influential years); `tab:panel2`, primary column | Influential years for the primary verdicts; CR2 on the second panel | `results/local_cr2_leave_one_year.json`, `results/local_panel2_cr2.json` | `exp51_review_extras.py` | — |
| A `tab:brier_inference` | CR2 inference on the Brier score, as trained and after Platt recalibration; Holm within the primary families | `results/local_exp58_brier_inference.json` | `exp58_brier_inference.py` (`benchres.cluster_robust_brier_delta`) | — |
| M `sec:conclude`; S `tab:literature`, A `tab:literature_screened` | Published QML-versus-classical AUC comparisons: approximate 95 % interval, smallest equivalence margin and MDE (paired Hanley–McNeil at the printed test size); search, inclusion and studies screened but not usable | `results/local_exp60_literature_reanalysis.json` | `exp60_literature_reanalysis.py` (values transcribed from the arXiv versions and search queries, listed in the script) | — |
| **Limitations** (pressure records) | AEMET OpenData against the datosclima-based panel: daily pressure of San Javier and Valencia, 2008–2026 | `results/local_exp59_aemet_opendata_pressure.csv` | — | `exp59_aemet_opendata_check.py` (needs an AEMET OpenData key in `~/.aemet_key` and network access) |
| S `app:cancellation_sim`, `tab:cancellation_sim` | Cancellation mechanisms between stations; coverage of DeLong, CR1, CR2 and floored CR2 conditional on the observed cluster/iid ratio | `results/local_exp61_cancellation_calibration.json` | `exp61_cancellation_calibration.py --reps-search 1000 --reps 20000` (~20 min) | — |
| S `app:cancellation_sim` | Floored CR2, SE = max(SE_CR2, SE_iid), on every contrast of the paper (sensitivity) | `results/local_exp62_floored_cr2_observed.json` | `exp62_floored_cr2_observed.py` | — |
| M `sec:simulation`; S `app:cancellation_sim` | Trigger of the DeLong-floor check (5th percentile of the cluster/iid ratio with independent cases, 0.71), coverage of the triggered rule, verdicts and MDE of the deciding procedure on the AUC and Brier contrasts | `results/local_exp63_floor_threshold.json` | `exp63_floor_threshold.py` (~25 min) | — |
| M `sec:simulation`; S `tab:hc_cal` | CR2, DeLong and the decision rule with scorers as correlated as the fitted models (not in the plan) | `results/local_exp74_high_correlation_calibration.json` | `exp74_high_correlation_calibration.py --reps 4000` (~4 min) | `LOR_DATASET=v2 V2_CAUSAL=1` (builds the refit test mask) |
| M `sec:sampling`; S `tab:two_way_cal` | Calibration of the years × seeds bootstrap and of CR2 with the seed variance added (not in the plan) | `results/local_exp73_two_way_calibration.json` | `exp73_two_way_calibration.py --reps 4000 --B 999` (~30 min) | — |
| M `sec:simulation`; S `tab:sign_flip` | Sign-flip test over years on the declared contrasts of the refit, always-floored CR2 and conditional coverage of a *t* interval in normal theory (not in the plan) | `results/local_exp76_sign_flip_conditional.json` | `exp76_sign_flip_conditional.py` (seconds) | — |
| S `tab:sign_flip` (jackknife columns) | Delete-one-year jackknife ($t_{18}$) on the declared contrasts of the refit, both co-primary metrics (added after the results, not in the plan) | `results/local_exp88_jackknife_refit.json` | `exp88_jackknife_refit.py` (seconds; reads the archived refit predictions only) | — |
| S `tab:years_needed`; M `sec:design_implications` | Test years needed for an 80 %-power MDE of 0.01 and 0.02 AUC (planning arithmetic, not in the plan) | `results/local_exp77_years_needed.json` | `exp77_years_needed.py` (seconds) | — |
| S `app:fewclusters` (package function) | `benchres.calibrate_design` against the archived calibrations (not in the plan) | `results/local_exp78_package_calibration.json` | `exp78_package_calibration.py --reps 4000` (~11 min) | — |
| M `tab:software` | What the closest existing tools cover | — (compiled from their documentation) | — | — |
| M `sec:eupp`, `tab:eupp`; S `app:eupp`, `tab:eupp_sens` | EUPPBench frost case study (plan `audit/plan_eupp.txt`; deviations `audit/deviations_eupp.txt`) | `results/local_exp79_eupp_calibration.json`, `results/local_exp80_eupp_analysis.json`, `results/local_exp81_eupp_classification.json`, `results/eupp/cases.csv.gz` | `exp81_eupp_classification.py`, `scripts/make_eupp_tables.py` (seconds) | `exp79_eupp_calibration.py`, `exp80_eupp_analysis.py --real` (data: `eupp_download.py`; exp80 refuses to run again) |
| M `sec:external`; S `tab:external-v2` | Semi-synthetic external benchmark; design and reference values deposited before the small tests | `audit/truth_external_v2.json`, `results/json/results_exp65_external_v2_score.json` | `exp65_external_v2.py --step truth`, then `--step score` | — |
| M `sec:external`, `sec:software`; S `tab:external-cr1z` | CR1 with a normal reference (and with $t_{K-1}$) on the same small tests of the external benchmark; replays exp65 exactly and checks its CR2 results (added after the analysis, not in the record) | `results/local_exp86_external_cr1z.json` | `exp86_external_cr1z.py` (about 1 min; reads the archived exp65 outputs only) | — |
| M `sec:external`; S `tab:external-cr1z` | Delete-one-cell jackknife ($t_{K-1}$) and studentized wild cluster bootstrap (Webb weights) on the same small tests; replays exp65 exactly and checks its CR2 results (added after the analysis, not in the record) | `results/local_exp87_external_jackknife_wild.json` | `exp87_external_jackknife_wild.py` (about 4 min; reads the archived exp65 outputs only) | — |
| M `sec:external`; S `tab:external-cr1z` | Percentile cluster bootstrap (19 cells resampled, $B=2{,}000$) on the same small tests; replays exp65 exactly and checks its CR2 results (added after the results on 2026-12-18, not in the record) | `results/local_exp101_external_block_bootstrap.json` | `exp101_external_block_bootstrap.py` (about 4 min; system Python, needs scikit-learn for the exp65 import) | — |
| S `app:eupp` (Reading the sensitivities) | CR2 with discrete scores with ties (52 levels; also 60 % at zero and AUC near 0.965), as the share score of EUPPBench; generic design of 19 clusters, 4,000 test sets per setting (added after the results, not in the plan) | `results/local_exp94_discrete_scores.json` | `exp94_discrete_scores.py` (about 3 min) | — |
| S `tab:external_nu` | CR2 coverage by tercile of the Bell–McCaffrey df on the same small tests; replays exp65 exactly and checks its CR2 results; pattern rule fixed in the script before the run (added after the analysis, not in the record) | `results/local_exp93_external_nu_terciles.json` | `exp93_external_nu_terciles.py` (about 2 min; reads the archived exp65 outputs only) | — |
| M `sec:data` | How often $P_{60}$ is exceeded, by station and calendar month, in the 2,847 labeled months up to 1996 (descriptive; added after the results, not in the plan; checked by `tests/manuscript/test_wet_months.py`) | `results/local_exp95_wet_months.json` | `exp95_wet_months.py` (seconds; reads `results/panel_v2_monthly.csv`) | — |
| M `tab:protocol` | Full wording of the ten-item protocol | `docs/protocol.md` | — | — |
| M `tab:protocol` | Template of a pre-analysis plan | `docs/pre_analysis_plan_template.md` | — | — |
| M `tab:protocol` as a tool; code example of `sec:software` | Protocol report from archived predictions | — | `python -m benchres.report scores.npz --clusters years --pair A:B ...` | — |
| **Supplement** | Tuning (`exp40_v2_tune.py` → `results/json/v2_tuned_params.json`), shot noise (`exp31`), circuit spectrum (`exp34`), few-cluster inference (`exp35`), cancellation (`exp37`), teacher-circuit control (`exp38`), panel-matched simulation (`exp15` → `results/json/results_exp15_panel_sim.json`), known-truth simulation figure (`scripts/make_paper_figs.py --results results_v1 --only sim`); further checks: XGBoost trees per seed (`exp44_xgb_iterations.py` → `results/json/xgb_best_iterations.json`; needs the daily data), cluster/iid by period and without 2026 (`exp45_cluster_periods.py` → `results/local_exp45_cluster_periods.json`), empirical AUC correlations and validation resolution (`exp46_auc_correlation.py` → `results/local_exp46_auc_correlation.json`) | `results/local_exp3*.json` | see the script names | — (checked by `scripts/build_traceability_v2.py`, not by the table tests) |

The lookahead, calibration and primary-procedure rows are checked by `tests/manuscript/test_lookahead_calibration_primary.py`. `V2_CAUSAL=1` switches `dataset_v2.py` to the causal imputation (default 0 reproduces the archived results).

### v1 manuscript

The table and figure numbers below refer to the **v1** manuscript and its archives, now in `results_v1/` (the commands write to `results/`; pass the `results_v1/` inputs to reproduce v1).

| Paper item | What it is | Command | Output |
|---|---|---|---|
| **Table 1** | Windows by station and partition | `python scripts/make_partition_table.py` | `results/json/partition_counts.json` |
| **Table 3, Table S1** | Noise budget, seed variance, MDEs | `python code/local_experiments/exp7_noise_budget.py` | `results/local_exp7_noise_budget.json` |
| **Table 4, Figure 1** | Paired DeLong and bootstrap CIs, classical models | `python code/local_experiments/exp10_paired_ci.py --probs results/json/results_rerun_train_only_canonical_probs.npz --prefix train_only` | `out/results_exp10_paired_ci.json` (archived: `results/json/results_exp10_paired_ci.json`) |
| **Table 5, Figure 2, Table S4** | Known-truth simulation, scenarios B–E | `python code/local_experiments/exp11_simulation_known_truth.py --reps 500 --B 300` | `results/json/sim*.json` |
| **Supplement, panel-matched simulation** | Simulation with the real year sizes | `python code/local_experiments/exp15_panel_matched_simulation.py --probs results/json/results_rerun_train_only_canonical_probs.npz --meta results/test_meta.csv` | `results/json/results_exp15_panel_sim.json` |
| **Table 6** | Matched 15-seed core experiment, seven models (long-running; RF needs scikit-learn 1.6.1) | `python code/local_experiments/exp17_hybrids_multiseed.py --fix-et0 --p60 28.1 --models RF_2273 PureLSTM CTRL_LINEAR4D LSTM_QNN LSTM_PIQNN LBL_QNN LSTM_QTL` | `results/json/results_hybrids_trainonly_fixet0_p60_28.1.json`, `..._probs.npz` |
| **Table 7** | Paired comparisons with `LSTM+QNN` | `python code/local_experiments/exp10_paired_ci.py --probs results/json/results_rerun_train_only_canonical_probs.npz --prefix train_only --extra results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz --out results/json/results_exp10_paired_ci_fixet0.json` | `results/json/results_exp10_paired_ci_fixet0.json` |
| **Table 8** | Paired comparisons with the other three hybrids | `python code/local_experiments/exp10_paired_ci.py --extra results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz --pairs RF_2273-LSTM_PIQNN RF_2273-LBL_QNN RF_2273-LSTM_QTL CTRL_LINEAR4D-LSTM_PIQNN CTRL_LINEAR4D-LBL_QNN CTRL_LINEAR4D-LSTM_QTL PureLSTM-LSTM_PIQNN PureLSTM-LBL_QNN QTL_EXTRACTOR-LSTM_QTL --out results/json/results_exp10_hybrids_fixet0.json` | `results/json/results_exp10_hybrids_fixet0.json` |
| **Table 9** | 15-seed Brier score, skill against climatology, ECE | `python code/local_experiments/exp21_brier_trainonly.py` | `results/local_exp21_brier_trainonly.json` |
| **Table 10** | Pooled and within-station AUC | `python code/local_experiments/exp23_within_station_auc.py` | `results/local_exp23_within_station_auc.json` |
| **Table 11** | Hanley–McNeil MDE by test size and prevalence | `benchres.paired_mde_hanley_mcneil` (checked in `tests/unit/test_power.py`) | — |
| **Table 12** | Empirical resolution curve from subsets of test years (~15 min) | `python code/local_experiments/exp24_resolution_curve.py` | `results/local_exp24_resolution_curve.json` |
| **Section 4 seed shares, jackknife** | Seed shares of differences, year jackknife, extra climatologies | `python code/local_experiments/exp16_block_c.py --core results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz --out results/local_exp16_block_c_fixet0.json` | `results/local_exp16_block_c_fixet0.json` |
| **Limitations (block length)** | Circular moving-block bootstrap, blocks of 1–4 years | `python code/local_experiments/exp19_block_length.py --core results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz --out results/local_exp19_block_length_fixet0.json` | `results/local_exp19_block_length_fixet0.json` |
| **Table S2, Figure S1** | Positive control (imposed AUC reduction) | `python code/local_experiments/exp8_positive_control.py` | `results/local_exp8_positive_control.json` |
| **Table S10** | Parameter accounting (2,613 vs 2,609) | `python scripts/verify_parameter_counts.py` | `results/json/results_wp3_accounting.json` |
| **Table S14** | Monthly coverage audit | `python code/local_experiments/exp12_monthly_coverage_audit.py --csv code/local_experiments/datos_limpios_multiestacion.csv --out results/json/results_exp12_coverage.json` | `results/json/results_exp12_coverage.json` |
| **Tables S15–S17** | Fixed predictors under label scenarios S0–S7 | `python code/local_experiments/exp13_label_sensitivity.py --probs results/json/results_rerun_train_only_canonical_probs.npz --prefix train_only --extra results/json/results_hybrids_trainonly_fixet0_p60_28.1_probs.npz --rows code/local_experiments/month_rows_raw.csv --pairs RF-XGB RF-LSTM XGB-LSTM RF_2273-LSTM_QNN CTRL_LINEAR4D-LSTM_QNN PureLSTM-LSTM_QNN --out results/json/results_exp13_label_sensitivity_fixet0.json` | `results/json/results_exp13_label_sensitivity_fixet0.json` |
| **Table S20** (historical) | Single-run Brier score and reliability (canonical, seed 42) | `python code/local_experiments/exp3_brier_and_reliability.py` | `results/local_exp3_brier_reliability.json` |
| **Inner-join audit** | Effect of the five-file inner join on the test partition | `python code/local_experiments/exp14_innerjoin_audit.py --csv code/local_experiments/datos_limpios_multiestacion.csv --precip_raw code/local_experiments/precip_raw.csv --rows code/local_experiments/month_rows.csv --out results/json/results_exp14_innerjoin.json` | `results/json/results_exp14_innerjoin.json` |
| **Single-seed pairings** | Same-architecture seed pairs of the core models | `python code/local_experiments/exp22_same_arch_core.py` | `results/local_exp22_same_arch_core.json` |
| **Section 2.2, leakage appendix** | Random Forest by pipeline and fitting rows | `python code/local_experiments/exp20_rf_fitting_rows.py` | `results/local_exp20_rf_fitting_rows.json` |

> [!NOTE]
> `exp12`, `exp13` and `exp14` need the raw daily station records (`datos_limpios_multiestacion.csv`, `precip_raw.csv`, `month_rows*.csv`), which are not redistributed (AEMET Open Data via datosclima.es; see `LICENSE-DATA`). The v2 test partition metadata (`results/test_meta.csv`, `results/years_te.npy`) and the per-seed validation and test probabilities of every model are tracked; the v1 monthly panel is in `results_v1/panel_checkpoint.csv`.

---

## 7. Architecture

```
.
├── src/benchres/      reusable inference library (typed, 100 % test coverage)
│   ├── auc.py               rank AUC, DeLong components, (seed-averaged) paired DeLong
│   ├── resampling.py        cluster bootstrap (one- and two-way), jackknife, percentile CIs
│   └── power.py             MDE, Hanley-McNeil, seed share
├── code/                    research pipeline (frozen; see below)
│   ├── main.py              orchestrator of the canonical pipeline
│   ├── etl.py, fisica.py, features.py              ingestion, physical features, windows, split
│   ├── modelos_clasicos.py, modelos_cuanticos.py   RF / XGBoost / LSTM; variational circuits (PennyLane)
│   └── local_experiments/   one script per analysis; statistics delegate to benchres (through its former name, qml_resolution)
├── tests/
│   ├── unit/                library vs independent oracles (scikit-learn AUC, O(mn) DeLong, paper values)
│   ├── regression/          library vs archived results of the paper (DeLong, bootstrap, jackknife)
│   ├── quantum/             circuit physics: bounds, parameter-shift = backprop, Fourier spectrum
│   └── test_*.py            end-to-end reproduction checks (slow)
├── results/                 archived v2 results (JSON, CSV, NPZ) and the v2 monthly panels
├── results_v1/              archived v1 results, unchanged
├── checkpoints/             model weights and preprocessed dataset (checksums in CHECKSUMS.sha256)
├── scripts/                 figures, traceability audit, parameter-count check
├── paper/                   main.tex, supp.tex, archived_analyses.tex (tables of the archived pipeline), compiled PDFs and figures
└── audit/                   traceability matrices and the predictions recorded before the analyses
```

**Why `code/` is frozen.** The checkpoints in `checkpoints/` are PyTorch pickles that reference the module names of `code/` (Spanish names such as `modelos_cuanticos`, matching the feature glossary of the Supplement). Renaming or restructuring those modules would break the archived checkpoints, so new, reusable functionality lives in `src/benchres` and the pipeline calls into it. The refactor of the statistical scripts was checked against the archived outputs: `exp7`, `exp8`, `exp10`, `exp13`, `exp16` and `exp22` reproduce their archived JSON files to within $5 \times 10^{-14}$.

---

## 8. Quality checks

| Check | Command | Scope |
|---|---|---|
| Lint and format | `make lint` (ruff) | whole repository; strict rules for `src/` and `tests/` |
| Static types | `make typecheck` (mypy `--strict`) | `src/` |
| Library tests | `make test-fast` | unit + regression, 100 % line and branch coverage |
| Quantum tests | `make test-quantum` | circuits of the hybrid models and their classical controls |
| Manuscript | `make manuscript` | every number in the main-text tables of `paper/main.tex` against the archives |
| Reproduction | `make check`, `make test` | figures, traceability audits, end-to-end scripts, regeneration of the v2 tables |

The quantum tests check properties that follow from quantum mechanics rather than from the implementation: Pauli-Z expectations lie in $[-1, 1]$; batched and per-sample evaluation agree; backpropagated gradients equal the exact parameter-shift rule; each model output is a truncated Fourier series in every input angle with frequencies up to $2L$ for $L$ re-uploading layers (Schuld, Sweke & Meyer, 2021), and the top frequency 4 of the two-layer circuit is actually reached; and the hybrid has the 2,613 trainable parameters (24 quantum) stated in the paper. For the v2 controls (`tests/quantum/test_controls_v2.py`): the $R_Y$-embedding head of `LSTM+QTL` lies exactly (residual below $10^{-10}$, for arbitrary weights) in the span of the 81-function tensor basis $\prod_j\{1,\cos q_j,\sin q_j\}$ used by `QTL tensor-81` and `Full Fourier-1`, while the separable basis does not span it; and the parameter counts of the Linear-4D, Fourier and frozen-circuit controls equal the sizes printed in the Supplement (`tab:core_spec`).

Continuous integration (`.github/workflows/`) runs lint, type checks and the library tests on Linux and Windows with Python 3.11 and 3.12, and a separate reproducibility job that installs the hashed lockfile and runs the full suite. Pre-commit hooks are in `.pre-commit-config.yaml` (`make dev` installs them).

---

## 9. Checkpoints

`checkpoints/*.pt` are PyTorch pickles. Load them only from this repository's verified release (`sha256sum -c checkpoints/CHECKSUMS.sha256`) and with `torch.load(..., weights_only=True)` where the file contains only tensors.

---

## 10. Compiling the manuscript

```bash
cd paper
for i in 1 2 3; do pdflatex main && pdflatex supp && pdflatex archived_analyses; done
```

`main.tex`, `supp.tex` and `archived_analyses.tex` reference each other through `xr`, so the first passes report undefined cross-references until the three have been compiled.

---

## 11. Data provenance

Meteorological observations are from the historical archives of the Spanish State Meteorological Agency (AEMET), obtained through *datosclima.es* under AEMET's open-data reuse framework. Only aggregated monthly data are redistributed (CC BY 4.0, see `LICENSE-DATA`), with the attribution AEMET's legal notice requires for value-added products: "Source: AEMET. Information elaborated using, among others, data from the Agencia Estatal de Meteorología." The daily records are not part of the repository.

| File | Content |
|---|---|
| `results/panel_v2_monthly.csv` | v2 monthly panel of the first panel (4 stations, 4,325 station-months, 1924-03 to 2026-05): label (monthly precipitation sum), lag value, the nine monthly covariates, completeness counts and window flags |
| `results/panel2/med2v2/panel_monthly.csv` | the same for the second panel (3,661 station-months) |
| `results_v1/panel_checkpoint.csv` | v1 monthly panel (3,363 station-months, 1938-03 to 2026-02) |
| `results/refit_v3/test_rows.csv` | station, month, year and label of the 533 test cases of the primary pipeline |
| `results/eupp/cases.csv.gz` | second case study: station, valid date, week, frost label and forecast scores of 35,935 cases; no temperature |
| `data/seas5/seas5_station_members.csv` | ECMWF SEAS5 monthly precipitation, 25 members interpolated to the four stations, leads 1–2 (Copernicus Climate Change Service, [doi:10.24381/cds.68dd14c3](https://doi.org/10.24381/cds.68dd14c3)) |

The SEAS5 file and the SEAS5 archives derived from it (`results/json/results_exp33_seas5_*`) are distributed under the [Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/), not CC BY 4.0. Generated using Copernicus Climate Change Service information 2026; neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

The EUPPBench scores derive from the ESSD benchmark output data (CC BY 4.0, [doi:10.5281/zenodo.7798350](https://doi.org/10.5281/zenodo.7798350)). The frost labels derive from station observations ([doi:10.5281/zenodo.7708362](https://doi.org/10.5281/zenodo.7708362); sources RMIB, Météo-France, ZAMG, KNMI and DWD) and are not covered by CC BY 4.0; see `LICENSE-DATA`.

Both v2 panels are written by `scripts/export_monthly_panel.py` from the daily files of `code/etl_v2.py` with the aggregation of the pipeline (`dataset_v2.agregar_mensual_v2`). `tests/manuscript` rebuilds from them the partitions (archived pipeline: 2,332 / 516 / 529 windows; second panel 1,694 / 528 / 884), the thresholds ($P_{60}$ = 29.9 mm and 28.2 mm) and every test label of the archived predictions.

---

## 12. Citation and licenses

Cite the manuscript and the archived release on Zenodo: [doi:10.5281/zenodo.24451522](https://doi.org/10.5281/zenodo.24451522) (all versions; v2.0.0 is [doi:10.5281/zenodo.24451523](https://doi.org/10.5281/zenodo.24451523)). See `CITATION.cff`.

* **Code:** [MIT License](LICENSE)
* **Data and text:** [CC BY 4.0](LICENSE-DATA), subject to the AEMET attribution above
* **SEAS5 data** (`data/seas5/`, `results/json/results_exp33_seas5_*`): Licence to Use Copernicus Products (see `LICENSE-DATA`)
* **EUPPBench case study** (`results/eupp/`): scores derived from CC BY 4.0 forecasts; frost labels not covered by CC BY 4.0 (see `LICENSE-DATA`)
