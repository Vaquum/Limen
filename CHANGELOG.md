# Changelog

Note: add all new changelog entries to the bottom of this file.

## [0.7.9] - 2025-05-25

- Add `klines_size` as input argument to `get_klines_data` to define size of window in seconds
- Rename `n_rows` input parameter to `n_latest` in `get_trades_data` for getting latest rows
- Add `n_sample` input parameter to `get_trades_data` for random sampling
- Add ability to pass `params`, `prep`, or `model` as input parameters to `limen.UniversalExperimentLoop.run` to allow quickly iterating through development and research workflows without having to compromise `uel` as a base

## [0.8.0] - 2025-05-28

- Move database connection init to inside `uel.run`
- Add `utils.metrics` with classification metrics an experimental regression metrics
- Add `uel.extras` for storing any arbitrary artifacts in `round_results` in `uel.run`
- Add `uel.models` for storing model as part of each permutation
- Add `models.xgboost` as a placeholder for further XGBoost explorations
- Modularize testing suite in `tests.py`

## [0.8.1] - 2025-05-30

- Add `prep_each_round` to `uel.run` for executing `sfm.prep` for each round individually
- Add `random_search` to `uel.run` for turning random search on or off (with off being grid search)
- Separated parameter space handling into pure polars based utility in `utils.param_space`
- Move data splitters out from `limen.HistoricalData` and into `utils.splits`
- Add `splits.split_data_to_prep_output` for a clean way to get the classic 6-fold split data dictionary
- Add reference model `models.random`

## [0.8.2] - 2025-05-31

- Improve `n_permutations` handling in `uel.run` so that if `None` the whole space is searched
- Add `reports.quantiles` for getting quantile ranges for a column
- Add several indicators including RSI
- Add `generators.generate_parameter_range` for convenient params management
- Add `maintain_details_in_params` as input argument to `uel.run` for keeping experiment info in `sfm.params`
- Add `quantile_flag`, `atr`, `rsi`, `ema_breakout`, `ppo`, `wilder_rsi`, `kline_imbalance`, `vwap`, and `macd`

## [0.8.3] - 2025-06-03

- Remove data splitting corner cases from `utils.splits.split_sequential`
- Generalize `reports.log_df.corr_df` and add several improvements to it
- Fix the issue in `utils.get_klines_data` which caused open and close being always same

## [0.8.4] - 2025-06-05

- Make `uel` move `round_params['_scaler']` to `uel.scaler` for post run descaling
- Added `fpr`, `positive_rate`, and `negative_rate` to `utils.metrics.metrics_for_classification`
- Removed `f1score` from `utils.metrics.metrics_for_classification`
- Add `models.logreg` as a base model for logistic regression modeling
- Add `transforms.logreg_transform` for bespoke data scaling for `models.logreg`
- Add `reports.confusion_matrix_plus` for post-experiment benchmarking
- Add `reports.results_df`for post-experiment analysis (e.g. input for `reports.confusion_matrix_plus`)
- Add `reports.experiment_benchmarking` as an experimental post-experiment model comparison loop

## [0.8.5] - 2025-06-05

- Fix `transforms.logreg_transform.inverse_transform` use in `reports.experiment_benchmarking`
- Eliminate tensorflow import warnings from `import limen`
- Allow `uel` uel to move `round_results[_preds]` from `sfm.model` to `uel.preds` for post run use

## [0.8.6] - 2025-06-06

- Generalize `reports.results_df` to work with any experiment using `get_historical_klines`
- Use `x` for axis label in `reports.confusion_matrix_plus`
- Add liquidity-based signals to `get_historical_klines`
- Add `start_date_limit` to `get_historical_klines` for limiting the start date of the data

## [0.8.7] - 2025-06-06

- Add `start_date_limit` as an input parameter to `historical.get_historical_klines`

## [0.8.8] - 2025-06-07

- Add `futures=False` input argument to `HistoricalData.get_klines_historical` for getting futures data klines

## [0.8.9] - 2025-06-07

- Add `context_params` dictionary input in `uel.run` for passing context parameters through `round_params` for logging

## [0.9.0] - 2025-06-12

- Add statistical metrics (`mean`, `std`, `median`, and `iqr`) to `data.HistoricalData.get_historical_klines` endpoint for richer data analysis

## [0.9.1] - 2025-06-17

- Add simple lag based indicators `lag_column`, `lag_columns` and `lag_range`

## [0.9.2] - 2025-06-22

- Add `breakout_features` indicators for comprehensive breakout signal generation.

## [0.9.3] - 2025-06-25

- Fix datetime bucketing logic in `get_klines_data` to use epoch-based intervals instead of minute-boundary resets, ensuring continuous kline intervals across time boundaries
- Add several updates to `models.logreg`
- Reduce pulled datasizes in tests
- Disabled test for `reports.experiment_benchmarking` due to the requirement to manually close the opening plot window

## [0.9.4] - 2025-06-26

- Added `utils` for breakout labeling.

## [0.9.5] - 2025-06-28

- Added `MegaModelDataSampler` class in lightgbm `utils` for megamodels via data sampling

## [0.9.6] - 2025-06-30

- Added lightgbm based `regime_multiclass` SFM for breakout regime classification

## [0.9.7] - 2025-07-01

- Added confidence filter utils for all models; megamodel preds for lightgbm base model

## [0.9.8] - 2025-07-02

- Added quantile model and moving average correction for lightgbm base model

## [0.9.9] - 2025-07-03

- Added lightgbm based `breakout_regressor` SFM for predicting breakout magnitude

## [1.0.0] - 2025-07-05

- Added lightgbm based `regime stability` SFM - better regime prediction via regime stability

## [1.1.0] - 2025-07-05

- Add a plotting function for visualizing decile means in datasets.
- Introduce detailed performance metrics and trade simulation in backtesting
- Add standard backtesting library `Bactest.py`
- Add standard book keeping library `Account.py`
- Improve input validation and overflow protection in `Account`
- Add conviction tests for `Account` and `Backtest`
- Updated `limen.reports` namespace

## [1.1.1] - 2025-07-21

- Fix data leakage in quantile flag calculation by adding cutoff parameter
- Rename logreg.py to logreg_example.py for clarity
- Reorganize logreg models to match lightgbm structure with dedicated folder
- Add breakout_regressor_ridge.py model for ridge regression breakout prediction
- Add regime_multiclass.py and breakout_regressor_ridge.py in logreg folder

## [1.2.0] - 2025-07-23

- Add `limen.metrics` as a standard metrics sub-module
- Move `utils.safe_ovr_auc.py` to `limen.metrics`
- Move `utils.metrics` to `limen.metrics.metrics`
- Refactor `limen.metrics.metrics` functions to separate files in `limen.metrics`
- Rename `limen.models` to `limen.sfm`
- Refactor `limen.sfm`
- Refactor the test suite
- Make tests fail hard
- Remove all printouts (except PASSED/FAILED)

## [1.3.0] - 2025-07-25

- Update `sfm.reference.lightgbm` to data scaling and output standard
- Update `sfm.lightgbm.breakout_regressor` to data scaling and output standard
- Update `sfm.lightgbm.regime_multiclass` to data scaling and output standard
- Update `sfm.logreg.breakout_regressor_ridge` to data scaling and output standard
- Update `sfm.logreg.regime_multiclass` to data scaling and output standard
- Refactor test suite to fully modular
- Add all of the above into `tests.test_sfm`
- Add guideline/template comments in `logreg.regime_multiclass`

## [1.3.1] - 2025-07-25

- Fix CSV reading issue where string values had leading spaces in `reports.log_df.read_from_file`

## [1.4.0] - 2025-07-31

- Add tests to CI
- Set `n_permutations` to `10000` in `uel.run` by default, and require an int as input
- Add `n_permutations` as input argument to `utils.ParamSpace`
- Make writing to sqlite optional in `uel.run` with `save_to_sqlite` having `False` as default
- Disable `test_regime_stability`

## [1.4.1] - 2025-07-31

- Update `params` in `sfm.reference.logreg`
- Remove redundant code from `model` in `sfm.reference.logreg`
- Remove redundant logic/code from `prep` in `sfm.reference.logreg`
- Refactor `sfm.reference.logreg` to work with standard data handling

## [1.4.2] - 2025-08-01

- Fix dataframe column orders in `sfm.logreg.breakout_regressor_ridge` and `sfm.lightgbm.breakout_regressor`
- Update `sfm.lightgbm.breakout_regressor` and `sfm.lightgbm.regime_multiclass` to data scaling
- Fix reference models verbosity configuration
- Refactor `test_mega_model` to use CSV data instead of live data fetching.

## [1.4.3] - 2025-08-02

- Update `sfm.lightgbm.regime_stability` to output standard
- Add `sfm.lightgbm.regime_stability` to test suite

## [1.5.0] - 2025-08-04

- Create `sfm.lightgbm.tradeable_regressor` decoder
- Add `sfm.lightgbm.tradeable_regressor` to test suite

## [1.5.1] - 2025-08-05

- Fix Polars schema error in regime_multiclass SFM by handling None values in params

## [1.6.0] - 2025-08-05

- Rename `limen.data` to `limen.historical_data`
- Split `get_historical_klines` into `get_spot_klines` and `get_futures_klines`
- Rename `get_historical_trades` to `get_spot_trades`
- Rename `get_historical_agg_trades` to `get_spot_agg_trades`
- Rename `get_historical_futures_trades` to `get_futures_trades`
- Make `get_futures_trades` create `self.data` instead of returning `pl.DataFrame`

## [1.7.0] - 2025-08-06

- Add `limen.features` sub-module
- Add `features.conserved_flux_renormalization`
- Add `transform.mad_transform` for Median Absolute Deviation scaling
- Add `utils.check_if_has_header` to check Binance Market Data files for header

## [1.8.0] - 2025-08-07

- Add `lightgbm.tradeline_multiclass` sfm
- Add test for the above SFM

## [1.9.0] - 2025-08-07

- Refactor `limen.indicators` sub-module (no code changes except imports)
- Refactor `limen.features` sub-module (no code changes except imports)
- Make docstrings cohesive and coherent across `limen.indicators` and `limen.features`
- Add comprehensive docs for `limen.indicators` and `limen.features`

## [1.10.0] - 2025-08-08

- Add `rules_based.momentum_volatility` sfm
- Add test for the above SFM

## [1.12.0] - 2025-08-13

- Add `maker_volume` and `maker_liquidity` columns to `get_klines_data` output
- Add/Update test and doc for the above

## [1.13.0] - 2025-08-14

- Rename `uel.log_df` to `uel.experiment_log`
- Improve data plumbing in `uel.run`
- Add `limen.backtest` sub-module
- Move `limen.backtest` to `limen.backtest.backtest_sequential`
- Add `limen.backtest.backtest_snapshot`
- Add `limen.log` sub-module
- Add `limen.log.experiment_backtest_results`
- Add `limen.log.experiment_confusion_metrics`
- Add `limen.log.experiment_parameter_correlation`
- Add `limen.log.permutation_confusion_metrics`
- Add `limen.log.permutation_prediction_performance`
- At end of `uel.run` add the above `limen.log` functions as properties
- Add test for the above SFM
- Improve `utils.split_data_to_prep_output` to support latest end-to-end features
- Update all the SFMs to support latest end-to-end features
- Add the latest features to tests
- **NOTE**: Temporarily disables tests `reference.lightgbm` and`lightgbm.test_regime_stability`

## [1.13.1] - 2025-08-16

- Remove lightgbm regime_multiclass and regime_stability models
- Remove tests for the above
- Cleanup all lightgbm utils/sfms (except megamodel code) docstrings, comments, prints, imports

## [1.13.2] - 2025-08-16

- Port sfm.reference.lightgbm to Loop standards
- Update `tests.test_sfm` to enable the above
- Removed util function not in use anymore

## [1.13.3] - 2025-08-16

- Standardize `limen.indicators` inputs and outputs
- Fix `limen.indicators.price_change_pct` calculation
- Format code style for `limen.indicators`
- Update docs for `limen.indicators`

## [1.14.0] - 2025-08-17

- Refactor data sampler code to generic form in `limen.utils.data_sampler`
- Remove data sampler class from lightgbm.utils
- Refactor mega model code to generic form in `limen.utils`
- Remove mega model code from lightgbm.utils, tests
- Add docs for data sampler, mega model

## [1.15.0] - 2025-08-18

- Follow the column naming pattern from `experiment_backtest_results` in `experiment_confusion_metrics`
- Organize `experiment_confusion_metrics` columns based on actual use pattern
- Pre-compute `experiment_confusion_metrics` and `experiment_backtest_results` (**NOTE**: `experiment_parameter_correlation` remains callable)
- Clean `uel` object namespace

## [1.15.1] - 2025-08-19

- Add Ichimoku Cloud feature to `limen.features`

## [1.16.0] - 2025-08-24

- Simplify `lightgbm.tradeable_regressor` - remove deadwood, genericize, etc

## [1.16.1] - 2025-09-04

- Use deterministic and stable SQL functions in `get_klines_data()` to minimize
  data mismatch
- Update datasets for test data

## [1.16.2] - 2025-08-31

- Fix Streamlit explorer launch path by injecting project root into `PYTHONPATH` for the subprocess in `limen.explorer.limen_explorer`, ensuring `limen` is importable when started via tools/Playwright

## [1.17.0] - 2025-09-09

- Add `linear_transform.py` under `limen.transforms`
- Add `ridge_classifier.py` under `limen.sfm.ridge`
- Fix `limen.features.ichimoku_cloud` not added into `limen.features.__init__`
- Add test for the above SFM

## [1.18.0] - 2025-09-13

- Add `limen.explorer` data visualization toolkit
- Add `features.breakout_percentile_regime`
- Add `features.hh_hl_structure_regime`
- Add `features.ma_slope_regime`
- Add `features.price_vs_band_regime`
- Add `features.window_return_regime`
- Add `indicators.sma_deviation_std`
- Add `indicators.window_return`
- Add `transforms.quantile_trim_transform`
- Add `transforms.winsorize_return`
- Add `transforms.zscore_transform`
- Add new module `snippets` as a home for various dev workflow snippets specific to Loop
- Add `snippets.get_uel_run_object`
- Add `snippets.test_explorer_locally`
- Update project CLAUDE.md and Project.md

## [1.19.0] - 2025-09-19

- Add `limen.manifest` for experiment configuration
- Add method chaining API for manifest configuration
- Fix parameter space explosion in `utils.param_space` with mixed radix sampling
- Added a test for sampling from large param space
- Update `sfm.reference.logreg` to use new manifest API
- Add comprehensive docs for `limen.manifest` including integration examples
- Update `Single-File-Model.md` and `Universal-Experiment-Loop.md` to include manifest support

## [1.19.1] - 2025-09-22

- Add `limen.data` sub-module for computing time and information-based bars from base klines data.
- Add fixed threshold trade, volume and liquidity bars to `limen.data.bars`
- Add test cases for the above
- Add documentation `docs/Data-Bars.md`

## [1.19.2] - 2025-09-24

- Refactor datetime alignment to work with manifest based bar data.
- Fix `snippets/test_explorer_locally.py` to work with manifest based logreg.

## [1.19.3] - 2025-09-30

- Refactor `sfm.reference.random` to use manifest system
- Refactor `sfm.reference.lightgbm` to use manifest system
- Add `features.lagged_features` to consolidate all lagged features with vectorized Polars implementations
- Remove pandas dependency from `utils.log_to_optuna_study` and `utils.confidence_filtering_system`
- Refactor `utils.add_breakout_ema` to pure Polars implementation
- Update `docs/Features.md` with consolidated lagged features documentation under single section

## [1.19.4] - 2025-10-10

- Enhance color consistency, typography & spacing in Explorer

## [1.20.0] - 2025-10-11

- Refactor `limen.manifest`, `limen.universal_experiment_loop`, `limen.log` to remove prep() and model() functions
- Add `limen.sfm.model` that contains sfm model files
- Use latest Manifest on `limen.sfm.ridge.ridge_classifier` and `limen.sfm.reference.logreg`
- Update `limen.universal_experiment_loop` to support fully Manifest, partial Manifest and legacy modes.

## [1.20.1] - 2025-10-18

- Modify `requirement.txt` with newer package dependencies for `pandas>=2.3.1`, `scikit-learn>=1.6.1`, and `numpy>=2.2.6`
- Fix package dependencies versioning for `numpy`, `scikit-learn` and `pandas` in JupyterLab.

## [1.20.2] - 2025-10-23

- Refactor `limen.sfm.logreg.regime_multiclass` and `limen.sfm.logreg.breakout_regressor_ridge` to use manifest.
- Fix a data alignment bug in `limen/log/log.py` when there are no missing datetime values.
- Refactor manifest for `limen.sfm.reference.lightgbm.py` to include model assignment.

## [1.21.0] - 2025-10-30

- Add strategy logic to `lightgbm.tradeline_multiclass`
- Simplify `lightgbm.tradeline_multiclass` - remove deadwood, genericize, etc
- Add `lightgbm.tradeline_long_binary` based on the multiclass SFM

## [1.21.1] - 2025-10-31

- Add `indicator.bollinger_bands`, `indicator.cci`, and `indicator.stochastic_oscillator`
- Add `features.sma_crossover`
- Refactor `sfm.ridge.ridge_classifier` with richer parameter ranges
- Fix `limen.universal_experiment_loop` to provide manifest support for `sfm.reference.empty`
- Add scaling for all klines data in `transform.linear_transform`
- Fix padkage dependencies versioning for `numpy`, `scikit-learn` and `pandas` in JupyterLab.

## [1.22.0] - 2025-11-26

- Implement Regime Diversified Opinion Pools (RDOP) system in `limen.regime_diversified_opinion_pools.py`
- Fix `limen.sfm.reference.xgboost` parameter issue with missing round_params in UniversalExperimentLoop
- Fix `limen.universal_experimental_loop` issue with support for `prep_each_round=False`
- Move `get_klines_data_fast()`, `get_klines_data_medium()`, `get_klines_data_large()`, and `get_klines_data_small_fast()` from `limen.tests.test_sfm` to `limen.tests.utils.get_data`
- Add comprehensive RDOP testing suite in `tests.test_regime_diversified_opinion_pools.py`
- Create documentation `docs/Regime-Diversified-Opinion-Pools.md`

## [1.23.0] - 2025-11-22

- Add `lightgbm.tradeline_directional_conditional` SFM
- Fix type compatibility in tradeline_multiclass trading metrics

## [1.24.0] - 2025-12-08

- Refactor xgboost reference sfm to use manifest
- Refactor rule based sfms to use manifest
- Refactor `lightgbm/tradeable_regressor` sfm to use manifest

## [1.24.1] - 2025-12-09

- Modify `limen.sfm.model.ridge_binary` to add combination of frozenestimator and cv folds params
- Add use_frozen_estimator parameter to mimic prefitted calibration behavior using sklearn's FrozenEstimator
- Add ensemble parameter to control ensemble calibration in CalibratedClassifierCV

## [1.25.0] - 2025-12-19

- Add declarative data fetching to manifest
- Add data source configuration to all manifest-based SFMs

## [1.26.0] - 2025-12-25

- Remove all but foundational SFDs
- Prune unused code
- Update tests and docs to incorporate the standard glossary
- Add local file-based endpoint to `historical_data.py`

## [1.27.0] - 2025-12-26

- Organize files in root into respective modules
- Move all data related code from `limen/utils` to `limen/data`

## [1.28.0] - 2025-12-28

- Move scalers from `limen.transforms` to new sub-module `limen.scalers`
- Update documentations for the above
- Refactor `limen.utils` and `limen.transforms`

## [1.28.1] - 2025-12-29

- Add missing indicator exports in `limen.indicator.__init__`
- Add missing feature exports in `limen.feature.__init__`
- Update `Indicators.md` and `Features.md` to the latest

## [1.29.0] - 2025-12-29

- Remove `limen.reports` sub-module entirely

## [1.30.0] - 2025-12-29

- Add `tabpfn_binary` foundational SFD with validation-based dynamic threshold tuning
- Add `bollinger_position` indicator
- Add `forward_breakout_target` feature
- Add `balanced_metric` for threshold optimization

## [1.31.0] - 2025-12-31

- Refactor generic endpoints for querying Clickhouse data
- Update docs for the above

## [1.32.0] - 2026-01-09

- Move data endpoint creds to input argument

## [1.32.1] - 2026-01-22

- Configure strict Ruff linting rules in `pyproject.toml` to enforce code style and architectural guidelines
- Replace all `print()` statements with `logging` in library code
- Replace usage of `os.path` and `open()` with `pathlib.Path` across the codebase
- Extract magic numbers into named constants in `limen/` modules
- Add comprehensive type hints to `experiment_core`, `account`, and `backtest` modules
- Clean up unused arguments and imports
- Update GitHub Actions workflow to enforce linting checks

## [1.32.2] - 2026-02-05

- Made naming of all PR check workflows consistent

## [1.33.0] - 2026-02-24

- Add `ParamDomain` mutable parameter space with observer pattern
- Add `SearchStrategy` abstract base class for search strategy implementations
- Add `MSQ` (Mutable Search Queue) intervention orchestrator with priority queue, custom filters, trim budget, and checkpoint support
- Add ruff per-file ignores for test files

## [1.34.0] - 2026-02-24

- Add `PruningStrategy` abstract base class for experiment reducers

## [1.35.0] - 2026-02-25

- Add `FeedbackController` orchestrator for feedback loop interventions from pruning strategies and user defined custom rules
- Add `_create_temp_log` and `_trigger_feedback` methods to `UniversalExperimentLoop` for future integration with feedback loop
- Refactor test stubs for feedback loop into shared `tests/stubs/` module

## [1.36.0] - 2026-02-26

- Add `CheckpointManager` for saving, loading, and validating experiment state across MSQ, domain, and metadata
- Add `get_state` / `set_state` to `ParamDomain` for checkpoint serialization and restore
- Add `_initialize_fresh`, `_checkpoint`, `_resume_from_checkpoint`, and `_register_shutdown_handler` methods to `UniversalExperimentLoop`
- Add `_shutdown_requested` and `_pause_requested` flags to `UniversalExperimentLoop` for graceful signal handling

## [1.37.0] - 2026-03-01

- Add `indicators.midpoint` implementing TA-Lib MIDPOINT (Midpoint Over Period)

## [1.38.0] - 2026-03-01

- Add `indicators.avgprice` (TA-Lib AVGPRICE): average of open, high, low, close
- Add `indicators.medprice` (TA-Lib MEDPRICE): (high + low) / 2
- Add `indicators.midprice` (TA-Lib MIDPRICE): rolling midpoint of high/low over period
- Add `indicators.typprice` (TA-Lib TYPPRICE): (high + low + close) / 3
- Add `indicators.wclprice` (TA-Lib WCLPRICE): (high + low + 2 * close) / 4
- Add `indicators.var` (TA-Lib VAR): rolling sample variance
- Add `indicators.linearreg` (TA-Lib LINEARREG): rolling linear regression end value
- Add `indicators.linearreg_slope` (TA-Lib LINEARREG_SLOPE): rolling OLS slope
- Add `indicators.linearreg_intercept` (TA-Lib LINEARREG_INTERCEPT): rolling OLS intercept
- Add `indicators.linearreg_angle` (TA-Lib LINEARREG_ANGLE): rolling OLS slope angle in degrees

## [1.39.0] - 2026-03-04

- Add `_run_with_msq` method to `UniversalExperimentLoop` for MSQ-based experiment execution with feedback and checkpoint integration
- Add `_finalize` method for post-experiment Log creation and metrics computation
- Refactor `UniversalExperimentLoop.__init__` to accept search strategy, pruning strategies, feedback, and checkpoint configuration
- Refactor `run()` to dispatch to MSQ-based flow when search strategy is configured
- Extend `CheckpointManager` to persist `FeedbackController` and `PruningStrategy` states alongside MSQ and domain
- Add round data persistence via `round_data.jsonl` for full experiment integrity across shutdown and resume

## [1.40.0] - 2026-03-09

- Add `SanityReducer` pruning strategy with NaN detection and suggestion system (zero-metric, execution timeout, warning detectors)
- Add advisory suggestion flow to `FeedbackController` — suggestions are logged in audit trail but not dispatched to MSQ

## [1.41.0] - 2026-03-10

- Implement 106 TA-Lib indicators in `limen.indicators` and align behavior with TA-Lib references.
- Add Volume Indicators: `indicators.ad`, `indicators.adosc`, `indicators.mfi`, `indicators.obv`
- Add Volatility Indicators: `indicators.atr`, `indicators.bbands`, `indicators.natr`, `indicators.trange`
- Add Momentum Indicators: `indicators.apo`, `indicators.bop`, `indicators.cci`, `indicators.cmo`, `indicators.macd`, `indicators.macdext`, `indicators.macdfix`, `indicators.mom`, `indicators.ppo`, `indicators.roc`, `indicators.rocp`, `indicators.rocr`, `indicators.rocr100`, `indicators.rsi`, `indicators.stoch`, `indicators.stochf`, `indicators.stochrsi`, `indicators.trix`, `indicators.ultosc`, `indicators.willr`
- Add Overlap Studies: `indicators.dema`, `indicators.ema`, `indicators.ht_trendline`, `indicators.kama`, `indicators.ma`, `indicators.mama`, `indicators.sar`, `indicators.sarext`, `indicators.sma`, `indicators.t3`, `indicators.tema`, `indicators.trima`, `indicators.wma`
- Add Cycle Indicators: `indicators.ht_dcperiod`, `indicators.ht_dcphase`, `indicators.ht_phasor`, `indicators.ht_sine`, `indicators.ht_trendmode`
- Add Statistic Functions: `indicators.linearreg`, `indicators.linearreg_angle`, `indicators.linearreg_intercept`, `indicators.linearreg_slope`, `indicators.stddev`, `indicators.tsf`, `indicators.var`
- Add Price Transform: `indicators.avgprice`, `indicators.medprice`, `indicators.midpoint`, `indicators.midprice`, `indicators.typprice`, `indicators.wclprice`
- Add Pattern Recognition (Candlesticks): `indicators.cdl2crows`, `indicators.cdl3blackcrows`, `indicators.cdl3inside`, `indicators.cdl3linestrike`, `indicators.cdl3starsinsouth`, `indicators.cdl3whitesoldiers`, `indicators.cdlabandonedbaby`, `indicators.cdladvancedblock`, `indicators.cdlbelthold`, `indicators.cdlclosingmarubozu`, `indicators.cdlconcealbabyswall`, `indicators.cdlcounterattack`, `indicators.cdldarkcloudcover`, `indicators.cdldoji`, `indicators.cdldragonflydoji`, `indicators.cdlengulfing`, `indicators.cdlgravestonedoji`, `indicators.cdlhammer`, `indicators.cdlhangingman`, `indicators.cdlharami`, `indicators.cdlharamicross`, `indicators.cdlhighwave`, `indicators.cdlhikkake`, `indicators.cdlhikkakemod`, `indicators.cdlhomingpigeon`, `indicators.cdlidentical3crows`, `indicators.cdlinvertedhammer`, `indicators.cdlladderbottom`, `indicators.cdllongleggeddoji`, `indicators.cdllongline`, `indicators.cdlmarubozu`, `indicators.cdlmatchinglow`, `indicators.cdlmathold`, `indicators.cdlonneck`, `indicators.cdlpiercing`, `indicators.cdlrickshawman`, `indicators.cdlrisefall3methods`, `indicators.cdlseparatinglines`, `indicators.cdlshootingstar`, `indicators.cdlshortline`, `indicators.cdlspinningtop`, `indicators.cdlstalledpattern`, `indicators.cdlsticksandwich`, `indicators.cdltakuri`, `indicators.cdlthrusting`, `indicators.cdltristar`, `indicators.cdlunique3river`
- Add TA-Lib parity test file `tests/test_indicators_vs_talib.py`.

## [1.41.1] - 2026-03-11

- Add `CorrelationReducer` pruning strategy with wrong-direction removal and low-impact suggestions
- Add named filter infrastructure to `MSQ` with `set_filter`/`clear_filter` for reversible domain restrictions
- Add declarative filter specs (`FILTER_EXCLUDE_VALUE`, `FILTER_KEEP_VALUES`, `FILTER_KEEP_BETWEEN`, `FILTER_SAMPLE`) with builder registry in `FeedbackController`
- Add `SaturationReducer` pruning strategy with CV-based saturation detection and partial pruning via sample filters
- Add `FocusReducer` pruning strategy with breakthrough detection, parameter space narrowing, variation injection, and timeout snap-back
- Add `BudgetReducer` pruning strategy with walltime projection, permutation counting, and random/worst_first trim strategies
- Add ta-lib to `pyproject.toml` dependencies for testing purpose

## [1.42.0] - 2026-03-12

- Add `ReferenceModel` abstract base class for class-based reference architecture with shared `_compute_confusion()` and `_compute_backtest()` helpers
- Refactor `XGBoostRegressor`, `LogRegBinary`, `RandomBinary`, `TabPFNBinary` from standalone functions to classes with `.train()` / `.evaluate()` interface
- Legacy function wrappers preserved for backward compatibility

## [1.43.0] - 2026-03-13

- Add `price_data_for_backtest` to `prepare_data()` output with raw OHLC from test split after bar formation
- Add `with_params_override()` method to `Manifest` for creating deep copies with overridden split_config or data source parameters

## [1.44.0] - 2026-03-16

- Enable inline metrics (`confusion_*`, `backtest_*` columns) in all reference architecture function wrappers by default

## [1.45.0] - 2026-03-17

- Add `metadata.json` to experiment directory, written on experiment start with SFD module path and version
- Add `Trainer` class for retraining selected permutations from a completed experiment
- Add `Sensor` class as callable wrapper around trained models

## [1.46.0] - 2026-03-20

- Add Pass 2 full-data retraining to Trainer with `split_config=(1,0,0)`
- Add `ReconstructionError` exception raised when Pass 1 metrics deviate beyond tolerance
- Add `deterministic` class attribute to `ReferenceModel` for per-model tolerance selection
- Sensor now wraps trained `ReferenceModel` and is callable for inference

## [1.47.0] - 2026-03-23

- Replace `FeatureEntry` tuple with `TransformEntry` dataclass supporting `group` and `include_if` metadata
- Add feature group filtering via `feature_groups` round_params key
- Add conditional feature inclusion via `include_if` round_params key
- Add `set_feature_ablation()` for random Drop-N feature column ablation with deterministic seeding
- Rename `FeatureEntry` to `PipelineStep` for pre-split and bar formation pipeline steps

## [1.48.0] - 2026-03-24

- Add `RobustScaler` with median and IQR scaling
- Add `RankGaussScaler` with rank-to-normal Gaussian transformation
- Add `SCALER_REGISTRY` and `set_scaler_from_params()` for params-based scaler selection

## [1.49.0] - 2026-03-26

- Add `fractional_diff` feature using Fixed-Width Fractional Differentiation (FFD) method
- Add `adf_test` wrapper for Augmented Dickey-Fuller stationarity testing
- Add `find_min_d` utility for finding minimum differentiation order achieving stationarity
- Add split validation in `set_split_config` (train must be positive, val/test non-negative)
- Add column consistency check across splits in `prepare_data`
- Add `statsmodels` as project dependency

## [1.50.0] - 2026-03-31

- Add `REDUCER_REGISTRY` for params-based reducer selection
- Migrate `logreg_binary` SFD to params-based scaler and feature groups

## [1.51.0] - 2026-04-03

- Add `RandomStrategy` for lazy random parameter sampling with dedup
- Add `GridStrategy` with index-based modular arithmetic and optional shuffle
- Add `STRATEGY_REGISTRY` for params-based strategy selection
- Add `_param_hash` dedup infrastructure to `SearchStrategy` base class
- Add strategy metadata (`_param_hash`, `_generation_index`, `_search_strategy`) to MSQ yield
- Add `_seen` set rebuild from experiment log on resume
- Migrate foundational SFD tests from legacy path to MSQ path

## [1.52.0] - 2026-04-07

- Remove `log_to_optuna_study` from `limen.utils` and drop `optuna` from the project dependencies
- Remove the legacy `save_to_sqlite` path from `UniversalExperimentLoop.run`
- Remove the unused top-level `reports` export from `limen`
- Remove legacy non-core dependencies (`matplotlib`, `seaborn`, `streamlit`, `plotly`, `ipython`, `mcp`, and `playwright`) from `pyproject.toml`
- Replace temp-file based `Log.read_from_file()` loading with in-memory CSV parsing while preserving duplicate-header cleanup
- Add regression coverage for file-backed log loading and whitespace trimming in `tests.run`

## [1.53.0] - 2026-04-13

- Switch Limen spot raw-trade and kline queries from `tdw.binance_trades` to `tdw.binance_trades_complete` so `HistoricalData` sees the daily overlay view while preserving finalized monthly history

## [2.0.0] - 2026-04-15

- Replace `HistoricalData`'s ClickHouse-backed surface with a file-backed surface
- Reduce `HistoricalData` to `get_spot_klines()`, `get_binance_file()`, and `get_any_file()`
- Make `HistoricalData` methods return `polars.DataFrame` directly while still updating `self.data`
- Source `get_spot_klines()` from the daily Hugging Face BTCUSDT 1-minute dataset by default
- Remove `_get_data_for_test()` and update manifests, tests, and docs to use file-based ingestion
- Remove the old `_internal/generic_endpoints.py` ClickHouse helper
- Drop the `clickhouse_connect` dependency and declare `requests` explicitly
- Remove `median` and `iqr` from `get_spot_klines()` output because the canonical dataset no longer carries them

## [2.1.0] - 2026-04-18

- Split time-based feature extraction into `calendar_time_features` and `cyclical_time_features`
- Remove `time_features`, so `from limen.features.time_features import time_features` no longer works; migrate to `calendar_time_features`, `cyclical_time_features`, or call both if you previously relied on the combined output
- Add discrete calendar fields including `hour`, `weekday`, `day_of_month`, `day_of_year`, `week_of_year`, `month`, `quarter`, and `is_weekend`
- Add sine/cosine encodings for cyclical calendar context including hour, minute, weekday, month, quarter, and related date fields

## [2.1.1] - 2026-04-18

- Remove `wrangle` dependency by replacing `wrangle.col_to_multilabel` with inline `pd.get_dummies` in `limen/log/log.py`

## [2.2.0] - 2026-04-18

- Add range-based volatility features: `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`, and `yang_zhang_volatility`
- Add OHLCV liquidity and impact features: `dollar_volume`, `amihud_illiquidity`, `return_per_dollar_volume`, `range_per_dollar_volume`, and `illiquidity_shock`
- Add realized risk and tail features: `realized_semivariance`, `realized_skewness`, `realized_kurtosis`, `jump_variation_proxy`, `tail_event_intensity`, and `volatility_of_volatility`
- Add hour-of-week normalized OHLCV features: `relative_volume_seasonality`, `relative_range_seasonality`, and `relative_volatility_seasonality`
- Add candle-structure and auction-style features: `body_to_range`, `wick_imbalance`, `range_overlap`, `rejection_intensity`, and `absorption_intensity`
- Add cross-timescale state features: `trend_coherence` and `volatility_term_structure`
- Add documentation and full behavioral test coverage for the new OHLCV feature families

## [2.3.0] - 2026-04-18

- Change snapshot backtests to execute predictions on the immediate next execution row by default, with `execution_lag_bars=0` available for legacy same-row behavior
- Change snapshot `trade_*` metrics to run-level by default, add explicit `bar_*` metrics, and retain `trades_count_mode='bars'` for legacy-style bar metrics
- Apply the new snapshot defaults explicitly to experiment backtest summaries and SFD inline backtest metrics so the behavior change is intentional and visible in outputs
- Add confusion-bucket mean return columns (`tp/fp/tn/fn_mean_return_pct`) to snapshot backtest summaries when aligned `actuals` are available
- Populate inline snapshot confusion-bucket return metrics from the aligned test labels, with regression SFDs passing directional actuals explicitly
- Align regression experiment/log snapshot backtests with the same directional binary convention as inline reference-architecture backtests
- Add `mean_kelly_pct` to snapshot backtest summaries using the active trade/bar return distribution with breakeven observations kept in the Kelly sample
- Add direct snapshot tests to the canonical `python -m tests.run` path and extend docs for the updated snapshot semantics

## [2.3.1] - 2026-04-19

- Revert v2.3.0 snapshot backtest alignment and trade metric changes in full, restoring the pre-v2.3.0 behavior and output surface

## [2.3.2] - 2026-04-19

- Add `mean_kelly_pct` back to snapshot backtests without changing the restored legacy execution semantics
- Add TP/FP/TN/FN mean return percentage columns to the existing confusion metrics surfaces, both inline and post-run, using the existing aligned `open` and `price_change` data

## [2.3.3] - 2026-04-19

- Fix `backtest_snapshot()` execution alignment for completed-bar pipelines by evaluating prediction row `t` on the immediate next execution row while preserving the existing HOLD-WHILE-1 semantics
- Apply the same snapshot execution alignment explicitly to inline reference-architecture backtests and post-run experiment backtest summaries
- `bars_total`, `bars_in_market_pct`, and `sharpe_per_bar` in `backtest_snapshot()` are now computed on the tradable evaluation window, so trailing `execution_lag_bars` rows and any non-tradable rows are excluded from denominators

## [2.3.4] - 2026-04-19

- Align inline and post-run confusion mean-return metrics to the same immediate-next-execution-row contract used by snapshot backtests for completed-bar pipelines
- Make post-run snapshot backtests raise explicitly on unsupported multiclass logged outputs while keeping the existing binary and directional-regression contracts

## [2.3.5] - 2026-04-19

- Fix legacy `ParamSpace` sampling for huge discrete spaces so `n_permutations < total_space` no longer overflows when `total_space > sys.maxsize`
- Preserve exact legacy `random.sample(range(N), k)` ordering and downstream RNG-state semantics in the huge-space fallback path
- Add regression coverage for stdlib-equivalent range sampling, large-space reproducibility, prefix stability, and exhaustion behavior on the legacy `ParamSpace` path

## [2.4.0] - 2026-04-19

- Remove the repo-root `datasets/` fixture from the supported `HistoricalData` surface
- Drop `HistoricalData.DEFAULT_TEST_FILE_PATH` and `HistoricalData.DEFAULT_TEST_FILE_URL`
- Move historical-data regression coverage to a small checked-in test fixture under `tests/fixtures`
- Update first-run and historical-data examples to use `get_spot_klines()` or explicit caller-owned file paths

## [2.4.1] - 2026-04-20

- Harden standard-path experiment CSV serialization so commas, quotes, and embedded newlines in logged string fields are emitted safely
- Make standard-path reruns with the same `experiment_name` write the CSV header only when the file is new or empty, preventing duplicate mid-file headers
- Add regression coverage for special-string round-trips and reruns against an existing standard-path results CSV

## [2.4.2] - 2026-04-20

- Add structured runtime profiling to `tests/run.py`, including per-test JSON output, suite totals, and a sorted slowest-tests summary on the canonical coverage-enabled test path
- Add a committed suite runtime budget in `tests/runtime_budget.json` based on recent green `main` CI runs and enforce it in the new `PR Checks Runtime` workflow job
- Publish the runtime profile as a GitHub Actions artifact and render a runtime job summary with threshold counts and slowest tests during `PR Validation`
- Add regression coverage for runtime profile emission plus pass/fail runtime-gate behavior without touching `limen/` package code

## [2.4.3] - 2026-04-22

- Add `limen.sfd.loop` subpackage to compile Loop web UI payloads into Limen SFD objects, runnable through UEL
- Export `forward_breakout_target` from `limen.features`
- Drop NaN rows alongside nulls in `Manifest.prepare_data`

## [2.5.0] - 2026-04-24

- Add `Cohort` constructor with strict experiment source resolution and permutation ID validation
- Enforce single-architecture selection across all requested `permutation_ids`
- Set Cohort aggregation mode at construction from architecture capability hints
- Add `Cohort.predict()` probability-weighted aggregation path with tie-to-0 behavior
- Add `Cohort.predict()` majority-vote fallback aggregation path with tie-to-0 behavior
- Add single-decoder passthrough short-circuit for direct member prediction parity
- Add `return_probs` option in `predict()` for per-member P(1) outputs
- Add `return_meta` option in `predict()` for structured inference metadata
- Add probability range validation on decoder `_probs` outputs
- Raise explicit error when `return_probs=True` is requested in fallback mode
- Add comprehensive Cohort tests for constructor validation, aggregation behavior, passthrough behavior, and output-option contracts
- Add integration test coverage validating Cohort as a decoder-compatible replacement at inference

## [2.5.1] - 2026-04-25

- Return `Cohort.predict(..., return_probs=True)` probability traces in sample-major order `(n_samples, n_members)` so per-bar cohort inspection matches the supported consumer contract
- Add regression coverage for sample-major probability traces, `permutation_ids` column ordering, and single-member fallback vote conversion on the canonical `tests.run` path

## [2.5.2] - 2026-04-25

- Compact the legacy standard-path `experiment_log` during long-running `UniversalExperimentLoop.run()` executions so repeated one-row `vstack()` growth does not degrade throughput as chunk fragmentation accumulates
- Preserve the existing live in-memory log and live CSV write behavior while keeping the standard-path log physically compact with an internal rechunk threshold
- Add regression coverage proving standard-path row ordering and CSV output stay intact while live log chunk growth remains bounded after threshold crossings

## [2.5.3] - 2026-04-27

- Add rule-based SFD framework (RFC-1014): boolean predicate logic over TA indicators producing per-bar long/flat signals without writing Python code
- Add predicate library (`limen.sfd.rule_based.predicates`) with threshold, relative, crossover, slope, and `sql_expr` escape-hatch types plus persistence and recency temporal modifiers
- Add `Manifest.with_strategy()` builder for rule-based strategy configuration with per-round predicate template substitution
- Add `RuleBasedStrategy` reference architecture with no-op training, boolean logic tree evaluation, and per-split backtesting
- Add `rule_based_metrics` computing Tier 1 position stats, Tier 2 per-split backtest metrics, and Tier 3 cross-split stability metrics (`sharpe_std`, `drawdown_std`, `sharpe_degradation`, `is_stable`)
- Add `limen.sfd.foundational_sfd.rule_based` foundational SFD with RSI oversold + EMA trend filter strategy and sweepable parameter domain
- Guard `UEL._finalize()` so ML-specific metrics (`experiment_confusion_metrics`, `experiment_backtest_results`) are set to `None` for rule-based runs

## [2.5.4] - 2026-04-28

- Apply snapshot backtest fee and slippage costs multiplicatively on entry and exit fills while preserving the fixed bps cost abstraction
- Compute snapshot `trade_*` metrics from compounded HOLD-WHILE-1 trade runs instead of individual in-market bars
- Seed snapshot max drawdown with starting equity so first-trade losses register against the initial high-water mark

## [2.5.5] - 2026-04-28

- Enforce strict direct snapshot backtest input contracts for non-empty data, binary `0/1` predictions, numeric price columns, and `price_change == close - open`
- Remove the snapshot bars-count mode so `trades_count` and `mean_kelly_pct` are always computed from compounded consecutive in-market runs
- Add direct snapshot regression coverage for empty input, invalid predictions, missing predictions, non-numeric prices, and inconsistent `price_change`

## [2.5.6] - 2026-04-28

- Make standard-path `UniversalExperimentLoop` writes honor `experiment_dir` by storing `<experiment_name>.csv` under the requested directory
- Preserve legacy standard-path CSV placement when `experiment_dir` is not set and keep MSQ artifact filenames unchanged
- Add regression coverage for standard-path `experiment_dir` CSV placement and rerun header behavior

## [3.0.0] - 2026-04-29

- Rename `Manifest.with_model()` to `with_reference_architecture()` and fields `model_function` → `architecture_function`, `model_params` → `architecture_params` for RFC-1004 alignment
- Rename `Manifest.with_target()` to `with_target_label()` for RFC-1004 alignment
- Remove `Manifest.fetch_data_for_env()` and `LOOP_ENV` environment variable dispatch
- Add `test_mode: bool = False` to `UniversalExperimentLoop.__init__()`: when `True` and a test data source is configured, `fetch_test_data()` is used instead of `fetch_data()`
- Trainer now always calls `manifest.fetch_data()` directly when no explicit data is provided

## [3.0.1] - 2026-04-29

- Add `limen.targets` module with `QuantileBinaryTarget`, `ForwardBreakoutTarget`, `ThresholdBinaryTarget`, `NextReturnTarget`, `RandomBinaryTarget`, and `IdentityTarget` class-based target transforms following the fit-on-train, transform-on-all-splits pattern
- Add `Manifest.with_target_label()` builder method for declarative target configuration; add `TargetClassConfig` dataclass and `_apply_class_based_target()` helper; harden with defensive copy of params and `RuntimeError` on wrong split order
- Migrate `logreg_binary`, `tabpfn_binary`, and `xgboost_regressor` foundational SFDs to `with_target_label()`
- Remove `compute_quantile_cutoff`, `quantile_flag`, and `forward_breakout_target` from `limen.features` (target computation is not a feature transform)
- Remove `with_target_function()`, old `with_target_label()` builder pattern (`TargetBuilder`, `FittedTransformBuilder`, `target_transforms`), and `set_target_column()`
- Add `docs/Targets.md` documenting all six built-in target classes and the custom target class convention
- Remove `limen.sfd.loop` temporary integration package (superseded by RFC-1005 YAML compiler)

## [3.0.2] - 2026-04-30

- Add `limen.calibration` submodule with sklearn-based probability calibration and vectorized grid threshold optimization utilities
- Add `CalibrationBuilder` fluent API to `Manifest` for declarative calibration configuration; supports four modes — raw model, calibration-only, threshold-only, or both — controlled by per-round flags
- Add explicit callable protocols for plug-and-play custom calibrators and threshold optimizers
- Add calibration support to `LogRegBinary` and `TabPFNBinary` reference architectures; results include `optimal_threshold` and `val_score` when calibration is configured
- Remove old calibration utilities from `limen.transforms` (superseded by `limen.calibration`)
- Fix CSV column alignment when rounds return variable result keys; fix graceful shutdown on SIGINT during a round

## [3.0.3] - 2026-05-06

- Add `_load_sfd_module` helper to `Trainer.__init__`: prefers a `<sfd_module_name>.py` file inside `experiment_dir` (no `sys.path` mutation, SFD module not registered in `sys.modules`), falls back to `importlib.import_module` for fully-qualified package paths
- Add path-traversal hardening to `_load_sfd_module`: rejects any `sfd_module` name whose dot-separated segments are not valid Python identifiers
- Add `docs/TechnicalDebt.md` with TD-001 documenting residual `import_module` fallback hardening needed before live-trade deploy
- Update `docs/Trainer.md` to describe the two-stage SFD load, path-traversal validator, and trust contract on `experiment_dir`
- Add 3 test groups in `tests/test_trainer.py` pinning the SFD loader contract

## [3.0.4] - 2026-05-06

- Split the manifest class into a shared base with separate ML and rule-based subclasses; all foundational SFDs retain the same uniform interface
- `Manifest.prepare_data()` now raises `NotImplementedError` — replace any direct `Manifest()` usage for data preparation with `MLManifest()` (ML pipelines) or `RuleBasedManifest()` (rule-based pipelines)

## [3.0.5] - 2026-05-07

- `Trainer._load_sfd_module` registers the experiment-local SFD module in `sys.modules` so `_resolve_model_class`'s `importlib.import_module(architecture_function.__module__)` resolves to the same instance
- Save-and-restore semantics on `exec_module` failure: any prior `sys.modules` entry under the same name is preserved
- Fixes self-contained bundles (architecture function defined inside the SFD file) failing sensor wiring with `ModuleNotFoundError`

## [3.0.6] - 2026-05-07

- Rename spot-kline row limiting to `row_count_limit`; keep `n_rows` as a legacy alias
- Make row limiting return the latest rows after filtering and aggregation
- Add `end_date_limit` and reject `row_count_limit` when both date limits define a closed window

## [3.1.0] - 2026-05-17

- Fix look-ahead leak in `limen.features.ichimoku_cloud` `senkou_a`/`senkou_b` by changing `shift(-displacement)` to `shift(displacement)`
- Move `ema_breakout` from `limen.features` to `limen.targets.EmaBreakoutTarget` (forward-looking label)
- Move `exit_quality` from `limen.features` to `limen.targets.ExitQualityTarget` (post-trade outcome label)
- Move `risk_reward_ratio` from `limen.features` to `limen.targets.RiskRewardRatioTarget` (consumes forward-looking columns)
- Unify `limen.features.active_quantile_count` half-open interval to `end_idx + 1` matching `active_lines`
- Unify `limen.features.hours_since_big_move` boundary to `<=` matching `hours_since_quantile_line`
- Parameterize `limen.features.quantile_line_density` output column name as `quantile_line_density_{lookback_hours}h`
- Reseed `limen.indicators.wilder_rsi` via canonical `rsi` implementation
- Fix `limen.indicators.bollinger_bands` to use population stddev (`ddof=0`) matching `bbands` and TA-Lib
- Add flat-window zero guard to `limen.indicators.stochastic_oscillator` matching `stoch`/`stochf`
- Guard `limen.features.conserved_flux_renormalization` against zero/null mean flux
- Remove silent `except (ValueError, IndexError)` suffix fallback from `limen.features.breakout_features`
- Add EPSILON guard to divisions in `range_pct`, `spread`, `spread_percent`, `sma_ratios`, `trend_strength`, `volume_ratio`, `volume_regime`, `volume_spike` (ratio branch), `volume_trend`, `volume_weight`, `vwap`, `close_to_extremes` features and `body_pct` indicator
- Add negative-index break to inner accumulator loop in `limen.indicators.ht_trendline` and `limen.indicators.ht_trendmode`
- Update `tests/test_feature_library_primitives.py::test_ichimoku_cloud_builds_shifted_components` to the corrected leak-free senkou values
- Update `tests/test_feature_library_context.py::test_active_quantile_count_tracks_quantile_filtered_spans` and `test_quantile_line_density_counts_recent_line_endings_within_lookback` to reflect unified boundary and parameterized column name
- Move `test_ema_breakout_labels_future_moves_above_ema_threshold`, `test_exit_quality_distinguishes_good_bad_and_neutral_exits`, `test_risk_reward_ratio_uses_absolute_drawdown_with_epsilon_guard` to `tests/test_targets.py` against the new target classes
- Update `docs/Features.md` to drop the moved `ema_breakout` row and `docs/Targets.md` to document `EmaBreakoutTarget`, `ExitQualityTarget`, `RiskRewardRatioTarget`
- Raise `tests/runtime_budget.json` ceiling from 180s to 195s to accommodate the small per-test overhead introduced by the added `when/then/EPSILON` guards across the indicator/feature surface
- `ExitQualityTarget` and `RiskRewardRatioTarget` drop their forward-looking source columns (`exit_reason`, `exit_net_return` and `capturable_breakout`, `max_drawdown` respectively) after computing the target so they cannot re-enter `x_train`/`x_val`/`x_test` via the manifest's all-columns-except-target convention

## [3.1.1] - 2026-05-17

- Add canonical decoder outcome targets `NextBarUpTarget`, `NextBarDownTarget`, and `VolNormalizedReturnTarget`
- Add Parkinson-volatility normalized return labeling with prior-bar sigma shift, dirty OHLC row filtering, zero-volatility nulling, and train-split Parkinson-to-close volatility sanity gate
- Document the downstream-only bucketing contract for `vol_normalized_return`: fit train `q33`/`q66` of `abs(z)`, persist boundaries, and never refit online
- Export the canonical outcome targets from `limen.targets` and add direct plus manifest-path regression coverage

## [3.2.0] - 2026-05-17

- Add `Manifest.set_split_dates(train_start, train_end, val_start, val_end, test_start, test_end)` and `limen.data.utils.split_by_dates` for absolute-date train/val/test splits. When `split_dates` is set it takes precedence over `split_config` in both `_run_prepare_setup` (used by `MLManifest.prepare_data` and `RuleBasedManifest.prepare_data`) and `Manifest.compute_test_bars`; otherwise the existing ratio-based `split_sequential` path runs unchanged. Windows are half-open `[start, end)` and the setter validates non-decreasing ordering (`train_start <= train_end <= val_start <= val_end <= test_start <= test_end`) so non-overlap is mechanical; gaps between adjacent windows are allowed and any rows in those gaps are intentionally excluded from all three splits. Use this when temporal split boundaries must land on specific datetimes (e.g. honoring a deployment date), in preference to ratio-based splits whose absolute boundary depends on the input row count. `with_params_override(split_config=...)` clears any previously-pinned `split_dates` so a downstream ratio override (e.g. `Trainer.train_sensors` retraining on all data via `(1, 0, 0)`) is never silently shadowed by an earlier date pin. Both `set_split_dates` and `split_by_dates` validate that every bound is a `date` / `datetime` instance at the API boundary; non-datetime values raise `TypeError` rather than failing later inside Polars.

## [3.2.1] - 2026-05-17

- Add optional `MLManifest.set_pca_compression(...)` for manifest-level PCA feature compression after existing scaling and split-column alignment
- When enabled, PCA requires a fitted `RobustScaler`, fits on train only, projects validation and test with the frozen rotation, and replaces `x_train`/`x_val`/`x_test` with `pc_*` columns
- Preserve current behavior when PCA is not configured or when its enable flag is absent or false
- Store only fitted PCA transform state and feature-name audit metadata; no parallel raw-feature dataset is retained

## [3.3.0] - 2026-05-18

- Replace snapshot backtest output with the 22-column decoder metric ledger: quantiles for edge per signal, net trade PnL, cost drag, rolling net return, return on exposure, drawdown depth, and drawdown duration, plus `cvar_95_return_bps`
- Report return and risk outputs in basis points and carry `datetime` through prediction-performance and reference-architecture backtest inputs for clock-window metrics
- Update rule-based stability output to use `drawdown_std_bps`, with legacy Sharpe thresholds retained only for call compatibility
- Update backtest, log, reference-architecture, and trainer docs plus regression coverage for the new ledger surface

## [3.4.0] - 2026-05-20

- Use the native Hugging Face BTCUSDT 15m, 30m, 1h, 2h, and 4h kline datasets for matching `HistoricalData.get_spot_klines(kline_size=...)` calls
- Preserve the existing 1m-source aggregation path for all other `kline_size` values and for custom `DEFAULT_SPOT_KLINES_DATASET_REPO` overrides

## [3.5.0] - 2026-05-20

- Add `limen/yaml/` module: YAML experiment definition format with parser, resolver, schema, validator, and compiler
- Add `limen/cli/` entry point with `limen validate` and `limen run` CLI commands (Click); `limen run --dry-run` validates and compiles without executing
- YAML experiments are fully declarative: `sfd.manifest` compiles to `MLManifest` or `RuleBasedManifest`; `sfd.params` defines the parameter search space; `uel` configures the `UniversalExperimentLoop`
- `{param_name}` syntax passes round_param references through as strings at compile time; `limen.*` dotted paths are resolved to callables
- Validator collects all errors without fail-fast: required fields, schema version, resolvable `limen.*` paths, param coverage, calibration cross-references
- `split_config` (ratio-based) and `split_dates` (absolute ISO-date bounds) are mutually exclusive alternatives in the manifest; exactly one is required
- `pca_compression` optional dict in the manifest wires `MLManifest.set_pca_compression()` with all four params defaulted
- `logreg_binary.yaml` template added to `limen/yaml/templates/`
- Results directory copies the source YAML for reproducibility; `uel.output_path` supports `{name}` and `{datetime}` placeholders

## [3.5.1] - 2026-05-20

- Add `include_if` support on indicators and features in YAML manifests — a round_params key name that gates feature inclusion at runtime
- YAML validator type-checks `uel.feedback_interval` and `uel.checkpoint_interval` as integers
- `UniversalExperimentLoop` accepts `yaml_reference` dict and stores it in `metadata.json` for reproducibility; wired automatically by `limen run`

## [3.5.2] - 2026-05-20

- Add `tabpfn_binary.yaml`, `xgboost_regressor.yaml`, and `rule_based.yaml` YAML experiment templates
- Rule-based YAML manifests now support `indicators` — wired into `RuleBasedManifest.feature_transforms` at compile time

## [3.6.0] - 2026-05-21

- Expose the full sklearn `LogisticRegression` constructor surface through the `logreg_binary` reference-architecture wrapper
- Add the same LogReg model parameters to the foundational SFD `params()` and `logreg_binary.yaml` template so Python and YAML manifests stay aligned
- Preserve the legacy numeric `class_weight` shorthand while allowing sklearn-native string and dict values

## [3.7.0] - 2026-05-21

- Add `CausalRollingRobustScaler` to `limen.scalers` — a robust scaler that computes each row's median and IQR from a strictly trailing rolling window (`.shift(1)`, no look-ahead) and falls back to train-fitted statistics during warmup
- Register the new scaler in `SCALER_REGISTRY` under the key `causal_rolling_robust`

## [3.8.0] - 2026-05-21

- Add `HistoricalData.get_spot_dollar_klines()` for Vaquum Hugging Face BTCUSDT dollar-bar snapshots
- Resolve native 100k, 1M, 2M, 4M, 8M, 15M, 16M, 30M, 32M, 60M, 120M, and 240M dollar-bar datasets directly, with non-native multiples aggregating from the largest lower native dollar-bar source
- Normalize dollar-bar snapshots to the existing Limen OHLCV-plus-liquidity schema and repair the current HF second-encoded datetime export to UTC `datetime`

## [3.9.0] - 2026-05-21

- Add the missing feature and target surface from issue #535, including per-feature modules for rolling z-score, native microstructure, calendar session, structural OHLCV, range volatility, and realized-risk helpers
- Add `ForwardVolNormalizedReturnTarget` for forward log-return labels normalized by current Parkinson volatility
- Route new regression coverage into the existing feature-library and target test suites
- Require code-changing PRs to include both a CHANGELOG entry and package version update

## [3.9.1] - 2026-05-21

- Make `Trainer` reconstruct YAML CLI experiment artifacts directly from `metadata.json["yaml_reference"]`, so `sfd_module: yaml:<name>` metadata no longer blocks promotion.

## [3.9.2] - 2026-05-21

- Wrap YAML reference resolution failures in `Trainer` as stable `ValueError` messages that point to `metadata.json["yaml_reference"]`.

## [3.10.0] - 2026-05-21

- Add `limen list-templates` CLI command — lists all available YAML experiment templates with descriptions
- Add `limen init <output.yaml> --template <name>` CLI command — scaffolds a new experiment file from a template
- Add `limen run --resume <results-dir>` CLI command — resumes an experiment from a checkpoint directory using `yaml_reference` and `target_permutations` from the checkpoint

## [3.11.0] - 2026-05-22

- Change `UniversalExperimentLoop.run()` to skip terminal post-processing by default and retain `post_processing=True` as an explicit opt-in.

## [3.11.1] - 2026-05-23

- Stop retaining post-processing inputs in memory during default `post_processing=False` UEL runs while preserving persisted round data for resume and promotion workflows.
- Batch standard UEL experiment-log construction to avoid row-count-dependent slowdown from per-round Polars `vstack`.

## [3.12.0] - 2026-05-23

- Add Cohort selector support with the `select(context, **params) -> list[int | str]` contract.
- Add built-in single-file Cohort selectors under `limen.cohort.sfc`: `all`, `top_n`, `backtest_pareto`, and `diverse_metrics`.
- Make `all` the default selector, preserving existing Cohort behavior when `permutation_ids` is omitted.
- Remove `RegimeDiversifiedOpinionPools`; its reusable metric-diversity selection idea now lives in `diverse_metrics`, while replay and per-regime output behavior are no longer part of the public package.

## [3.12.1] - 2026-05-24

- Make `Cohort` resolve YAML CLI artifacts through `metadata.json["yaml_reference"]` before falling back to `sfd_module`, preserving Trainer sensor probability output for manifest-based runs.

## [3.12.2] - 2026-05-24

- Fix: add missing `random_state` param to `xgboost_regressor.yaml` template
- Add `limen profile` CLI command — profiles a YAML experiment's permutation space (total count, per-parameter cardinalities, complexity rating) and, when `test_data_source` is configured, runs a randomised strength-1 covering array to estimate per-permutation runtime
- Add `limen/yaml/profiler.py` with `ProfileResult`, `make_covering_array`, and `profile()` — profiler core usable independently of the CLI

## [3.13.0] - 2026-05-27

- Add `limen new <project-name>` CLI command — scaffolds a new Limen project by cloning the official project template and optionally setting a backup remote
- Add `limen commit <yaml>` CLI command — content-addresses a YAML manifest into `manifests/committed/`, injects a `lineage` block, updates `index.json`, and git-commits the store; gates on `metadata.mode: production`
- Add `limen ls` CLI command — lists all committed manifests with copy-pasteable `manifest://sha256:<short>` URIs
- Add `manifest://sha256:<hex>` URI support to `limen run` — resolves a committed manifest by full or unambiguous short hash, verifies `lineage.id` integrity, and routes results to `results/<short_id>/<timestamp>/`
- Route development-mode results to `results/dev/` (gitignored in project template) and production-mode results to `results/`
- Add `limen/yaml/config.py` with `find_project_root()`, `read_limen_toml()`, and `get_store_path()`
- Add `limen/cli/git_utils.py` with `git_executable()` and `git_add_and_commit()`

## [3.14.0] - 2026-06-02

- Refactor `Trainer` to a single training pass: drop the second all-data retraining run; the validated training-run model is promoted directly to a `Sensor`; enforce YAML-only experiment input
- Add `sensor_input_prep` to `MLManifest` — the canonical preparation step for sensor inference: applies fitted scaler/PCA, drops ablated features, and preserves null rows so datetime alignment is maintained
- Rewrite `Sensor` with a YAML-only constructor; `predict()` and `predict_all()` both wrap `sensor_input_prep` so feature preparation is never done outside the sensor; training-window and lookback guards live in the sensor methods
- Add `Sensor.predict_all(raw_klines)` — returns one `BarPrediction` per input bar with `reason` set for warm-up, inside-training-window, and null-features bars; valid bars carry `prediction` and `probability`
- Add `decoder_lookback` to the YAML schema, validator, compiler, and `MLManifest`; only `decoder_lookback: 1` (the default) is currently supported — values greater than 1 are rejected at validation time
- Fix calibration at inference: `LogRegBinary` and `TabPFNBinary` fit the calibrator once during training evaluation and store it on the model; subsequent sensor inference calls reuse the stored calibrator without requiring validation data
- Add `fit_calibrator` to `limen.calibration` as a public API separating the calibrator fit step from the apply step
- Add `random_state` parameter to `RandomBinaryTarget` for reproducible label generation
- Remove split_config percentage-based splits from the YAML layer; all experiments use explicit `split_dates`
- Add `HistoricalData.get_arrow_file(file_path, row_count_limit, start_date_limit, end_date_limit)` — a true zero-copy reader for local single-record-batch Arrow IPC files. The file is memory-mapped, so `df[col].to_numpy(allow_copy=False)` returns a numpy view straight onto the mapping (no deserialize, no copy). A `datetime` column is added as a zero-cost reinterpret of the `Int64`-nanosecond `ts` index, and date-range and row limits stay zero-copy by slicing the sorted index. Input mirrors `get_spot_klines`; usable as a YAML/CLI `data_source` (`method: limen.data.HistoricalData.get_arrow_file`); multi-batch or compressed files raise rather than silently copying.

## [3.15.0] - 2026-06-05

- Add `manifest_id` (SHA-256 content hash of YAML manifest) to `metadata.json`, `Sensor`, and `Cohort` for end-to-end traceability
- Add `permutation_id` to `Sensor` as the stable SHA-256 hash of the parameter combination — replaces integer round index; `id` column in `results.csv` carries the same hash
- Remove `_param_hash` internal key; consolidate to `_id` as the single internal round_params hash key
- Add `cohort_id` to `Cohort` — SHA-256 hash of `manifest_id` + sorted `permutation_ids`, stable across rebinds
- Refactor `Sensor.predict()` and `Sensor.predict_all()` to return `BarPrediction` for all conditions instead of raising: warm-up, inside-training-window, and null-features return the corresponding `reason`; unexpected exceptions return `reason='sensor-error'`
- Remove `_raise_if_inside_training_window` from `Sensor`; inside-training-window detection in `predict()` now reuses `_inside_training_window_mask`
- Add `sensor-error` graceful degradation to `Cohort._aggregate_bar_predictions`: sensor-error members are excluded before aggregation; only when all members error does the cohort return `reason='sensor-error'`
- Fix flaky `test_e2e_label_control_trainer_sensor` by adding `seed: 42` to YAML search strategy; fix `build_search_strategy` compiler to pass `seed` through to `RandomStrategy`
- Extend `test_e2e_label_control_trainer_sensor` to cover full cohort prediction path: `Cohort` construction, `set_members`, `predict_all`, `predict`, and probability mean verification

## [3.15.1] - 2026-06-06

- Prefix every parameter-validation error message in `limen/indicators` and `limen/features` with the indicator/feature name, so each message names its own context (e.g. `period must be between 2 and 100000` becomes `ema period must be between 2 and 100000`) — 107 messages across 54 files

## [3.15.2] - 2026-06-06

- Extend the error-message context convention across the rest of `limen`: prefix raised messages that lacked a clear source with their component name (class name for methods, function/file name for module-level functions), so the origin is unambiguous in logs no matter where the message surfaces — 200 messages across 35 files
- Disambiguate previously-identical messages duplicated across files (e.g. selector errors shared by `top_n`, `diverse_metrics`, `backtest_pareto`; `min_observations must be > 0` shared by three reducers)
- Replace the `ERROR:` prefix anti-pattern in `Account` and `BacktestSequential` with the component name
- Leave messages that already name their source untouched (e.g. `CheckpointManager` checkpoint errors, `manifest` store/URI errors, `round_params[...]` and `Condition {id}` validations)

## [3.15.3] - 2026-06-06

- Fix macOS-only failures in `test_yaml_config` and `test_yaml_store`: resolve the temporary directory before comparing it against the canonicalized output of `find_project_root`/`get_store_path`/`resolve_manifest_uri`, so the `/tmp` vs `/private/tmp` symlink no longer causes a spurious path mismatch. Test-only change; no library behavior affected

## [3.15.4] - 2026-06-06

- Make remote dataset fetches in `HistoricalData` resilient to transient HTTP failures: the HuggingFace `latest.json` lookup and the dataset download (`.parquet`, `.csv`, and `.zip`, including the default Parquet datasets) each run through a `requests` session with exponential backoff that retries on 429/5xx and honours `Retry-After`. Fixes intermittent CI failures when HuggingFace rate-limits the test-data fetch

## [3.16.0] - 2026-06-06

- Add `TripleBarrierTarget` to `limen.targets` — Lopez de Prado's triple-barrier label. Each bar is labelled by the first barrier its forward close path touches over the next `max_horizon` bars: `1` for the upper (profit-taking) barrier, `-1` for the lower (stop-loss) barrier, and `0` for the vertical (time) barrier when neither is touched. The horizontal barriers are volatility multiples — `upper_multiple`/`lower_multiple` times the EWMA standard deviation of close-to-close returns — so they adapt to the local regime rather than using a fixed percentage. Bars are null during the volatility warmup, on zero volatility, and when the vertical barrier extends past the available data with no touch

## [3.17.0] - 2026-06-06

- Add `bulk_volume_classification` to `limen.features` — bulk-volume classification (Easley, Lopez de Prado, and O'Hara): splits each bar's `volume` into `bvc_buy_volume` and `bvc_sell_volume` by passing the close-to-close log return, standardized by its rolling volatility, through the standard normal CDF. Infers trade direction from price alone, so it needs only `close` and `volume`
- Add `order_flow_imbalance` to `limen.features` — rolling net BVC-classified signed flow as a share of volume, in `[-1, 1]`; a bar-level order-flow imbalance proxy, not the level-2 OFI of Cont, Kukanov, and Stoikov. Composes `bulk_volume_classification`
- Add `vpin` to `limen.features` — Volume-synchronized Probability of Informed Trading (Easley, Lopez de Prado, and O'Hara): the rolling absolute BVC buy/sell imbalance over total volume, a flow-toxicity gauge in `[0, 1]`. Composes `bulk_volume_classification`; feed volume bars for canonical equal-volume buckets
- Add `cusum_filter` to `limen.features` — Lopez de Prado's symmetric CUSUM event gate on the close log-return path, emitting an Int8 `cusum_event` flag (`1` up, `-1` down, `0` none) that samples only moves whose cumulative magnitude breaches `threshold`
- Add `time_to_funding` to `limen.features` — continuous hours until the next funding settlement (default cadence every `8` hours from `0` UTC), complementing the existing `is_funding_hour` flag

## [3.18.0] - 2026-06-06

- Add a manifest-level backtest cost config: `Manifest.set_backtest_config(fee_bps, slip_bps)` stores a `BacktestConfig` that `run_model` resolves against the round's params (a number is fixed; a string is a search-param reference, so `set_backtest_config(fee_bps='fee')` sweeps cost via `params()`), validates non-negative and finite, and injects into the prepared `data` dict. `ReferenceModel._compute_backtest` and the rule-based backtest forward the resolved cost to `backtest_snapshot`, defaulting to the existing `5.0`/`5.0` when no config is set. The model architectures are untouched — cost stays off the model surface. Towards #534

## [3.19.0] - 2026-06-06

- Add a YAML `backtest:` block that compiles to `Manifest.set_backtest_config`, making the manifest-level cost config reachable from CLI/YAML manifests. The block sits under `sfd.manifest` (sibling to `target:`/`scaler:`) with `fee_bps`/`slip_bps`, each a fixed number or a `"{param}"` reference into `sfd.params` — `fee_bps: "{fee}"` sweeps cost across the search exactly like indicator and target params. It is optional and shared across `ml` and `rule_based` manifests via the compiler's `_apply_base` seam; omitting it keeps the `5.0`/`5.0` default. `validate` rejects a non-mapping block, an unknown key (hard error), a negative or non-finite cost, and a `"{param}"` reference missing from `sfd.params`. Towards #534, completes the YAML surface (#579)

## [3.20.0] - 2026-06-07

- Rewrite `backtest_snapshot` into a purely bar-based metric ledger — one unit (the bar), one population (every bar in the window, with a flat bar counted as a real `0`), and every column intensive (run-length-invariant, so a week-long and a year-long run are comparable). Removes all wall-clock dependence: drops the `datetime_col`/`clock_window` parameters, deletes `_clock_window_returns`/`_drawdown_episode_metrics`, and removes the calendar-bucketed `rolling_return_net_bps`/`return_on_exposure` and the wall-clock `drawdown_duration_days`. The ledger is now 20 columns — four per-bar distributions at p5/p50/p95 (`edge_bps` gross return, `pnl_bps` net return, `cost_bps` gross−net, `drawdown_bps` net equity against its running peak) and eight intensive scalars (`wins_per_bar`, `pnl_per_bar_bps`, `avg_win_bps`, `avg_loss_bps`, `cvar_95_pnl_bps`, `trades_per_bar`, `inventory_per_bar`, `cost_per_bar_bps`). `avg_win_bps`/`avg_loss_bps` are `NaN` when there are no winning/losing bars, and `cvar_95_pnl_bps` (mean of the worst `floor(0.05·N)` per-bar net returns) is `NaN` below 20 bars. Renames ripple to the cohort selectors (`backtest_pareto`, `diverse_metrics`), which key on the discriminating set (`pnl_per_bar_bps`, `edge_bps_p95`, `wins_per_bar`, `drawdown_bps_p5`, `cvar_95_pnl_bps`) rather than the per-bar medians that collapse to `0` for sub-50%-in-market strategies, and `rule_based_metrics`; the downstream Furnace UI adapts in lock-step (Vaquum/Furnace#76). Closes #582, #581

## [3.21.0] - 2026-06-08

- Remove the stateful `BacktestSequential` backtest entirely — delete `limen/backtest/backtest_sequential.py` and its `test_backtest_conviction` suite, drop the `limen.BacktestSequential` public export, and prune the sequential sections from `docs/Backtest.md` and the `limen.backtest`/`limen.trading` READMEs. The vectorized `backtest_snapshot` is now Limen's only backtest surface. The `Account` ledger primitive (`limen.Account`) is unchanged — still exported and still covered by `test_account_conviction`. Breaking: callers of `limen.BacktestSequential` must migrate to `backtest_snapshot`.

## [3.22.0] - 2026-06-08

- Remove the `Account` ledger and the `limen.trading` package. `BacktestSequential` (removed in 3.21.0) was its only consumer; with the sequential simulator gone, `Account` has no in-package or downstream consumer. Deletes `limen/trading/` (`account.py`, its `__init__`, and README), `tests/test_account_conviction`, and the `limen.trading` entry in the docs-site source list, and drops the `limen.Account` public export. Breaking: `limen.Account` is removed with no replacement — it was a standalone bookkeeping primitive, and `backtest_snapshot` is a bar-based metrics aggregator, not a ledger.

## [3.23.0] - 2026-06-08

- Bring the line-based context feature family into the public feature library as a consistency pass. Register `active_lines`, `active_quantile_count`, `quantile_line_density`, `hours_since_big_move`, and `hours_since_quantile_line` in `limen.features` (imports and `__all__`) and document them in `docs/Features.md` under a dedicated section. These features take pre-computed line structures (`list[dict]` with `start_idx`/`end_idx`) rather than YAML scalar params, so the docs note they are composed programmatically rather than dispatched through a manifest `func:` reference. Also adds the previously-missing test coverage for `hours_since_big_move` and `hours_since_quantile_line` in `test_feature_library_context` (reset-at-line-end, lookback-cap, and no-lines/empty-frame cases), matching the sibling pattern.

## [3.24.0] - 2026-06-08

- Extract the `backtest_snapshot` execution model into a swappable strategy. The long-only, hold-while-1 fill-and-cost logic now lives in `limen/backtest/long_flat_strategy.py` as `long_flat_strategy`, which maps the prediction column and the `open`/`close`/`price_change` series to an `ExecutionResult` of per-bar `pos`, `gross`, and `net` return series. `backtest_snapshot` gains a `strategy` parameter (defaulting to `long_flat_strategy`), validates only the price contract (numeric columns, `price_change == close - open`), delegates execution, and builds the 20-column bar-based ledger from the returned triple — so adding a strategy later is writing one function with that signature, with no change to the ledger. The `0/1` prediction validation and the `execution_lag_bars >= 0` guard move into the strategy that owns them. Output is byte-identical for the default path; the three callers (`ReferenceModel._compute_backtest`, the rule-based backtest, `experiment_backtest_results`) and `BACKTEST_SNAPSHOT_COLUMNS` are unchanged, so downstream Furnace is unaffected.

## [3.25.0] - 2026-06-08

- Add `notional_rate` to the backtest economics — a tunable bet size, the fraction of capital deployed while in position (in `(0, 1]`, default `1.0` = all-in). `backtest_snapshot` applies it as a uniform scale on the strategy's returned `pos`, `gross`, and `net` (off-position capital sits in cash at 0, so `net = notional_rate · net_deployed` exactly), which scales `edge`/`pnl`/`cost` together so the ledger reflects the account at that bet size (`drawdown` moves with it too, but path-dependently — it compounds against a running peak, so it is not a clean multiple), leaves `wins_per_bar` and `trades_per_bar` invariant, and turns `inventory_per_bar` into the average deployed notional. Because it is a uniform output scale (not a fill-mechanics concern like `fee_bps`/`slip_bps`), it lives on `backtest_snapshot`, not in the strategy signature — so the pluggable-strategy contract is unchanged and existing custom strategies keep working. It still threads through the backtest-config machinery in lock-step with the costs: `BacktestConfig`, `Manifest.set_backtest_config(notional_rate=...)`, the resolve/validate/inject path (rejecting anything outside `(0, 1]`), `ReferenceModel._cost_kwargs`, and the YAML `backtest:` block with its compiler and `limen validate` rule — so `notional_rate: "{size}"` sweeps bet size across a search exactly like the costs. Default `1.0` keeps every existing backtest byte-identical, and `BACKTEST_SNAPSHOT_COLUMNS` is unchanged, so downstream Furnace is unaffected.

## [3.26.0] - 2026-06-08

- Add per-split predict-guard flags to the served `Sensor` mask. `Manifest` gains `val_predict_guard` / `test_predict_guard` (default `True`), set through keyword-only args on `set_split_dates` (each `bool`-validated, non-bool raises `TypeError`). The two `Sensor` guard methods (`_last_bar_inside_training_window`, `_inside_training_window_mask`) keep the full `[train_start, test_end)` envelope by default — byte-identical to before, both flags `True` reduces to the single range comparison — and carve out the val and/or test sub-window when its flag is `False`, so that window emits real `0/1` predictions instead of `None` with `reason='inside-training-window'`. The mask is computed per sub-window, so a non-contiguous result (val served, test masked) is expressible. Train is always masked — the model trains on it — and has no flag. This lets a served cohort produce honest val/test predictions checkable against Limen's own test-split backtest, while the omit path (both flags `True`) is unchanged. Slice 1 of #590; closes #591.

## [3.27.0] - 2026-06-08

- Compile the `split_dates` predict-guard flags from YAML onto the manifest. A YAML `split_dates` block may now carry optional `val_predict_guard` / `test_predict_guard` booleans (default `true`), which the compiler's `_apply_split` forwards through `set_split_dates` onto `Manifest.val_predict_guard` / `Manifest.test_predict_guard` — so `test_predict_guard: false` makes a served cohort emit real test-window predictions straight from a CLI/YAML manifest. `schema.py` gains `SPLIT_DATES_OPTIONAL`; the `split_dates` `NoUnknownKeys` rule now allows the two flags. The rule is also promoted to `severity='error'`, so a `train_predict_guard` key — or any other unknown key inside `split_dates` — is now a hard `limen validate` error (previously a warning); train is always guarded and has no flag. `rules.py` additionally validates that each present flag is a boolean. Omitting the keys compiles to `True/True`, byte-identical to before. Slice 2 of #590; closes #592.

## [3.28.0] - 2026-06-10

- Make `cusum_filter` lazy-compatible. The feature subscripted the frame (`data[close_col]`), which raises `LazyFrame is not subscriptable` inside the manifest feature pipeline — `_apply_feature_transforms` pipes transforms as Polars LazyFrames, so any YAML manifest listing `limen.features.cusum_filter.cusum_filter` crashed its whole run on round 0. Column access is now an expression (`pl.col(close_col).cast(pl.Float64).map_batches(...)`), mirroring the `fractional_diff` pattern, so the feature runs identically on eager DataFrames and piped LazyFrames; the eager output is byte-identical to before.
- Change the `logreg_binary` reference architecture `n_jobs` default from `-1` to `None` (and the foundational SFD's `'n_jobs': [-1]` preset to `[None]`). Binary classification fits a single class, so sklearn's class-level parallelism routes one task through a joblib/loky worker pool whose sleep-polled dispatch dominates the round: profiling a manifest run showed `LogisticRegression.fit` at 600 ms/call with 4.67 s of 8.54 s total runtime inside `time.sleep`, and an isolated benchmark on the same prepared data (5,393 x 41) measured lbfgs at 1,072 ms median with `n_jobs=-1` against 57 ms with `n_jobs=None` (19x; `liblinear` ignores the knob at ~30 ms either way). Explicit `n_jobs` params in manifests keep working unchanged. Reproducibility note: `liblinear` rounds are byte-identical to before; `lbfgs` coefficients shift within the solver's stopping tolerance because the worker pool changed the floating-point execution path (verified: same-config fits are bit-identical run-to-run, and the old-vs-new coefficient gap shrinks ~8.5x when `tol` drops from 1e-3 to 1e-8) — at `tol=0.001` this moves test metrics by about ±0.003 AUC, and old `-1` results were already pool- and machine-dependent in the same way.
- Cache Hugging Face dataset snapshots on disk at `~/.cache/limen/datasets/{org}--{repo}/{file_name}`. Every fetch previously re-downloaded the full snapshot parquet (1.3-3.2 s for native dollar-bar repos, 60 s for the 452 MB 1M-source aggregation path) and a single mid-body CDN read timeout aborted the whole experiment — the dominant observed failure mode (three incidents in ~20 fetches during profiling) and the root of the CI 429 flake. `latest.json` still resolves fresh on every run and snapshot file names are immutable and date-stamped, so `repo + file_name` is an exact key with no staleness path: a refreshed snapshot publishes a new name, misses the cache, downloads once (atomic unique-temp-file write + rename), and superseded snapshots of the same repo are pruned. Non Hugging Face URLs and local files are never cached. The immutable-file-name convention is documented as a load-bearing invariant on the Vaquum dataset-publishing side (no content check on a hit), and the cache is best-effort: an unreadable or unwritable cache logs a warning and falls back to the direct download instead of failing the fetch.

## [3.29.0] - 2026-06-10

- Port the tradeline long-binary research track (Vaquum/alpha-research, `limen-archive-dec-2025`, `loop/sfm/lightgbm/`) to Limen as YAML-expressible components — the genuine modeling on honest rails, with the archive's full-dataset fitting, in-SFM trade simulation, and gross-of-cost evaluation deliberately left behind (PRD #604, slice #606; deferred remainder in #605)
- Add `find_price_lines` and `filter_lines_by_quantile` to `limen.utils` — vectorized price-line detection (every bar pair with duration in `[1, max_duration_hours)` and absolute close-to-close change of at least `min_height_pct`; positive lines long, negative short) and per-direction height-quantile filtering, shared by the line features and the tradeline target
- Add `price_lines` to `limen.features` — grouped line-context transform that detects lines internally from scalar params (per split under the manifest pipeline, so detection cannot observe other splits) and adds `active_lines`, `hours_since_big_move`, `line_momentum_<m>h`, `trending_score`, and `reversal_potential` in one detection pass, composing the existing per-column building blocks unchanged. Expression-based via `map_batches` into an unnested struct, so it runs on both eager DataFrames and piped LazyFrames
- Add `quantile_price_lines` to `limen.features` — quantile-line counterpart adding `hours_since_quantile_line`, `active_quantile_count`, `quantile_line_density_<d>h`, `quantile_momentum_<m>h`, `avg_quantile_height_<h>h`, and `quantile_direction_bias`. The two span-count columns (`active_lines`, `active_quantile_count`) carry the research design's within-line lookahead and are documented as research-only; the end-event columns are causal
- Add `TradelineLongBinaryTarget` to `limen.targets` — fits the breakout threshold on the training split as the `long_threshold_percentile` percentile of detected long-line heights (raises when the training split yields no long lines), then labels a bar `1` when the forward max of close over `[t, t + lookahead_hours]` reaches the threshold AND the point return at `+confirmation_hours` or `+lookahead_hours` exceeds it. Rows without a full forward window are null (the archive zero-filled truncated windows; null is the honest form)
- Add `lightgbm_binary` to `limen.sfd.reference_architecture` — `LightGBMBinary(ReferenceModel)` with the full `LGBMClassifier` constructor surface as named wrapper params, early stopping against the validation split, the legacy numeric `class_weight` shorthand alongside `'balanced'`/dict passthrough, the standard `prediction_calibration_config` path, and reproducibility pinned by default (`deterministic=True`, `force_row_wise=True`, `random_state=42`; the class is marked `deterministic` for Trainer's exact-match validation). Inputs are coerced to numpy before fit/predict because LightGBM's sklearn wrapper rejects assignment of `feature_names_in_` on DataFrame input
- Add the `lightgbm_binary` foundational SFD and `limen/yaml/templates/lightgbm_binary.yaml` — the tradeline long-binary experiment end-to-end: swept line geometry, train-fitted target, scaler-from-params, feature ablation, isotonic/sigmoid calibration with grid threshold, swept `fee_bps`/`slip_bps`, and the full LightGBM hyperparameter space (the template's params cover the complete architecture signature, enforced by the arch-surface test)

## [3.30.0] - 2026-06-10

- Register the 29 test functions that were defined in `tests/` but never imported into `tests/run.py`, so they had never run in CI (the suite list is hand-maintained and a missed registration fails silently). The recovered set includes all 11 `CausalRollingRobustScaler` unit tests (among them the `no_lookahead` leakage guard), the three Hugging Face snapshot-cache tests, the four logreg wrapper-surface tests, the cusum LazyFrame parity test, and smaller yaml/profiler/indicator-api/csv gaps. Every one was born unregistered — `git log -S` shows none was ever in the list
- Add `tests/test_run_registration.py` as a permanent guard on the registration contract: it AST-parses every `tests/test_*.py` for top-level `test_*` functions and fails when one is neither in the `tests/run.py` suite list, nor invoked by a registered aggregate in its module (the `test_indicators_vs_talib` pattern), nor named in an explicit `PYTEST_ONLY_TESTS` allowlist. The allowlist carries the eight `get_arrow_file` tests (they take pytest's `tmp_path` fixture, which the zero-arg runner cannot supply) and the heavy `test_tabpfn` e2e; a companion test fails when an allowlist entry goes stale or gets registered. The guard caught its own first omission during this PR's validation run
- Replace the live Binance download in `test_conserved_flux_renormalization` — which fetched the full 42 MB `BTCUSDT-trades-2025-05-23.zip` on every CI run, took 6.2 s, and asserted nothing (`_ = conserved_flux_renormalization(...)`) — with `tests/fixtures/binance_trades_btcusdt_2025-05-23_90s.zip`, the first 90 seconds (5,225 real trades, 40 KB) sliced verbatim from that same archive. The test now asserts the conservation contract on three 30 s bars: exact bar timestamps and column layout, total volume and dollar flow preserved through the bucketing, per-bar `vwap·volume = value_sum`, OHLC/vwap range sanity, all six CFR features finite and non-negative, and byte-identical output on a re-run (0.04 s)
- Remove the SSH tunnel steps from `pr_checks_tests.yml` (key agent, `known_hosts`, forwarded `127.0.0.1:8123`): nothing in `limen/` or `tests/` references that port or any localhost endpoint, so the steps only spent secrets and added a failure surface on every PR run
- Add behavioral tests for the two untested feature modules — `lagged_features` (lag-range/columns/alias surface and its validation errors) and `breakout_features` (exact lag, rolling-stat, and ROC values on a hand-computed frame, including the zero-denominator ROC branch and warmup-row dropping; 18% covered before) — and targeted tests for the cohort selector branches the e2e path never reaches: `top_n`/`backtest_pareto`/`diverse_metrics` input validation, id coercion and rejection, empty-after-filter returns, Pareto dominance with deterministic tie-breaking, degenerate normalization (infinite and constant metrics), and the `diverse_metrics` single-cluster medoid plus score top-up path asserted against hand-computed selections

## [3.30.1] - 2026-06-14

- Complete the canonical docs surface: route every public docs page and package README through the docs-site assembly map, add missing CLI and package orientation pages, and expand canonical references for CLI, transforms, release/version local scope, pruning terminology, and technical-debt register rules.

## [3.30.2] - 2026-06-14

- Add a design-system-aligned docs surface: global IBM Plex typography, fixed editorial scale, quiet navigation, booktabs-style tables, square code and media frames, light/dark palette parity, and the Backtest page as the first canonical content sample.

## [3.31.0] - 2026-06-15

- Fix rolling scaler reproducibility: the causal rolling scaler cold-started at each split boundary during training, causing val and test bars to receive different scaled values than the continuous inference stream. Context Carry-Over prepends the raw tail of the preceding split before the feature transform pass and strips it after scaling, so the scaler is always warm when it reaches the actual split data. The inference path is unchanged.
- Expose a context rows property on the causal rolling robust scaler so CCO can detect the required warm-up size automatically. Stateless scalers return zero via duck-typing and receive no CCO block.
- Add strict mode to the ML manifest. When enabled, unexpected nulls remaining after CCO dislodgement raise an error rather than logging a warning. The experiment loop catches the error per permutation, records the failure in results, and continues to the next round.
- Add constructor parameter support for scalers in both the manifest API and YAML. Parameters such as window size and minimum samples can be set as literals or as sweep-param references, letting them appear in results and be fully reproducible.
- Add a data quality section to the profile output. The profiler captures null warnings during sample rounds and the CLI renders them under a dedicated header.

## [3.31.1] - 2026-06-16

- Close the documentation and examples audit tracker by removing the stale notebook example surface.
- Add recognized contribution, security, support, citation, notice, third-party, maintainer, funding, and issue-intake surfaces.
- Update package metadata, artifact inclusion, docs-site dependencies, and public docs proof gates.
- Bound public benchmark/backtest/trading claims to research use and add explicit risk language.

## [3.31.2] - 2026-06-16

- Tighten audit-closeout contracts for trainer artifacts, cohort identity, selector metric finiteness, YAML run budgets, legacy ParamSpace seeding, conditional transforms, split-output conversion, and underscore parameter resolution.
- Breaking for YAML validation: finite list-based search spaces now reject `uel.n_permutations` values larger than available combinations instead of silently enumerating the full space.
- Fix probability-column alignment in `safe_ovr_auc`, allow `_compute_confusion` to return partial metrics without price data, and reject unknown `compute_data_bars` bar types.
- Tighten user-visible validation for LightGBM objectives, confidence filtering, calibration inputs, backtest snapshots, and correlation framework-column exclusion.
- Document the conditional live-vs-research feature surface and legacy `ParamSpace` seed boundary.

## [4.0.0] - 2026-06-17

- Close the packaging and distribution audit tracker with a complete/testable sdist, typed wheel, deterministic fixed-epoch sdist/wheel builds, package audit script, packaging CI, dependency-license/SBOM artifacts, PyPI provenance attestations, and GitHub release assets.
- Breaking package-contract change: default installs are now intentionally light and bounded to Python `>=3.10,<3.14`; heavy data/model/statistical backends moved to explicit extras (`data`, `boosting`, `indicators`, `stats`, `tabpfn`, `all`).
- Add `limen.__version__`, `limen --version`, and `python -m limen`; make root and model-surface imports lazy so optional backends fail only when their surfaces are used.
- Replace deprecated license metadata with SPDX/PEP 639 fields, declare release tooling, add constraints, and document artifact, dependency, reproducibility, provenance, release cadence, TabPFN, and dataset-cache boundaries.

## [4.0.1] - 2026-06-17

- Make pytest the single test collection authority: `python -m tests.run` now delegates to pytest and emits the CI runtime profile instead of maintaining a parallel curated suite list.
- Add pytest warning policy and marker registration, and make the heavyweight TabPFN model-download integration test opt-in under `LIMEN_RUN_TABPFN_MODEL_TEST=1`; full TabPFN model validation is tracked separately in #628.

## [4.1.0] - 2026-06-21

- Add manifest lifecycle CLI commands: `limen fork`, `limen lineage`, and `limen reindex` for iterating on, inspecting, and repairing the committed manifest store.
- Add project backup and restore: `limen backup` snapshots the project (honoring `.gitignore`, so `results/dev/` stays local) and pushes to the configured `backup_remote`, and `limen new --from <remote>` restores a project by clone. `limen backup` never force-pushes and gives SSH/credential and diverged-remote hints; new projects are initialized on the `main` branch.
- Improve `limen init`: a bare name resolves into the project `manifests/` directory, the `.yaml` extension is optional, and omitting `--template` prompts with a `logreg_binary` default.
- `limen commit` prints the `limen run <id>` command and reads `lineage.parent_id` from forked manifests automatically; `limen run` now accepts the bare `sha256:<hash>` reference that `commit` prints, matching `fork` and `lineage`.
- `limen profile` now samples runtime against the manifest's real data source instead of the removed `test_data_source`, surfacing per-permutation timing and data-quality warnings.
- Move `Trainer`, `Sensor`, and `ReconstructionError` from `limen.experiment.trainer` to a new top-level `limen.inference` module, breaking a circular import. `from limen import Trainer`/`Sensor`/`ReconstructionError` is unchanged; the `limen.experiment.trainer` submodule import path is removed.
- Deduplicate per-round `_warnings` entries so a repeated library warning is recorded once.

## [4.1.1] - 2026-07-03

- Add `README.md` signposts to the remaining nested sub-module directories (`cli/commands`, `cohort/sfc`, `data/bars`, `data/utils`, `experiment/param_search`, `experiment/reducer`, `inference`, `sfd/foundational_sfd`, `sfd/reference_architecture`, `sfd/rule_based`), completing #327 so every package directory under `limen/` documents its purpose, entry points, dependencies, and gotchas in the house style.

## [4.1.2] - 2026-07-03

- Declare `LogRegBinary` non-deterministic so `Trainer` reconstruction validates logistic regression permutations with relative tolerance instead of exact match; sklearn solver refits (notably `lbfgs` and `liblinear`) are not bit-reproducible across BLAS builds and thread counts, which rejected ~12% of permutations (#554).
- Include `round_params` in `ReconstructionError` messages so solver-correlated reconstruction failures are visible to consumers.

## [4.1.4] - 2026-07-04

- Make `binary_metrics` robust to degenerate one-class rounds: the confusion matrix is pinned to `labels=[0, 1]` so a one-class outcome no longer raises `IndexError`, `fpr` is NaN when `y_test` has no negatives, and `auc` is NaN when `y_test` contains a single class, mirroring the `safe_ovr_auc` convention (#509).

## [4.1.5] - 2026-07-04

- Dedupe `price_data_for_backtest` on `datetime` before the test-row alignment join so ML backtests no longer crash with a numpy broadcast error on bar sources with duplicate timestamps, such as dollar bars (#557).

## [4.1.6] - 2026-07-04

- Make `macd`, `macdfix`, and `macdext` LazyFrame-compatible by computing through an expression-level `map_batches` struct instead of eager subscripting, so the macd family works in the ML feature pipeline like the other indicators; outputs are bit-identical to the previous eager implementation (#558).

## [4.1.7] - 2026-07-04

- Guard `RiskRewardRatioTarget` and `ExitQualityTarget` with an explicit `ValueError` naming the missing user-supplied columns (`capturable_breakout`/`max_drawdown`, `exit_reason`/`exit_net_return`) instead of failing with a low-level missing-column error, and document in `docs/Targets.md` that no Limen indicator or feature produces these columns (#559).

## [4.1.8] - 2026-07-04

- Break the stale-artifact resume catch-22: when `experiment_dir` holds partial artifacts but no `checkpoint.json`, the fresh-start guard now says the previous run crashed before its first checkpoint and the files must be deleted, instead of suggesting a `resume=True` that cannot work; the missing-checkpoint resume error gains the matching guidance (#510).

## [4.1.9] - 2026-07-04

- Add `progress_bar` input argument to `UniversalExperimentLoop.run` (on by default) and a `--no-progress-bar` flag to `limen run` (including `--resume`), and remove the two post-processing progress bars from `Log.experiment_confusion_metrics` and `Log.experiment_backtest_results` entirely, so an experiment renders exactly one controllable progress bar (#152).

## [4.1.10] - 2026-07-04

- Add canonical glossary and end-to-end YAML workflow docs, route them through the docs site, document causal seasonality baselines for custom SFD authors, and remove stale live-local wording from the SFD, advanced-search, and reducer docs (#633).

## [4.2.0] - 2026-07-04

- Add `DLinearRegressor` reference architecture with canonical DLinear semantics — replicate-padded moving-average decomposition into trend and remainder, per-component linear heads, closed-form SVD ridge fit (`deterministic = True`, no seed), scipy loaded lazily via the `stats` extra — plus the `dlinear_regressor` foundational SFD (lookback window from `window_return` + `lag_range`, `NextReturnTarget` with sweepable `horizon`) and the matching `dlinear_regressor.yaml` template, as Limen's gold standard for downstream DLinear parity (#646).

## [4.3.0] - 2026-07-07

- Add a zero-error pyright gate: commit a strict `[tool.pyright]` configuration in `pyproject.toml` (correctness rule families held at error, high-volume noise families downgraded to a visible warning backlog), pin `pandas-stubs>=2.3,<2.4`, `scipy-stubs>=1.15,<1.16` (the minor line the gate environment resolves against scipy 1.15), `pyright>=1.1.408,<1.1.409` (exactly the 1.1.408 audit version, in the bounded-range form the package audit requires), and an unconditional `tomli` in the `dev` extra, and add a `pr_checks_pyright` CI workflow that fails any PR whose merge state reports a single error-level diagnostic; the recorded ratchet baseline at merge is 0 errors and 2,850 warnings in the gate environment (Python 3.10, `.[all,dev]` under `requirements/constraints.txt`; local counts vary with the resolved environment) (#650).
- Fix all 154 baseline error-level diagnostics across the `limen/` tree with behavior-preserving edits — numpy→builtin coercions at declared boundaries, casts and `isinstance` narrowing at untyped pandas/sklearn/statsmodels/polars boundaries, honest `| None` declarations with source-prefixed narrowing raises for the manifest None-sentinel init pattern, else-raise closure of unbound-variable chains, and annotation corrections where declarations were wrong — including the named latent defects in `focus_reducer.py` (`float | None` ordering comparison), `_experiment_backtest_results.py` (`numpy.bool_` returned as `bool`), `indicators/ma.py` (possibly unbound `expr`), `cli/commands/fork.py` (`str | None` into `re.match`), `utils/param_space.py` (`None` return declared `dict`), and `_permutation_confusion_metrics.py` (Series annotations on ndarray values) (#650).

## [4.3.1] - 2026-07-08

- Add the `slice_closeout_guard` CI workflow: closing any `slice`-labeled issue with unchecked Done Means boxes or an empty `Merge SHA:` reopens the issue with a comment naming the missing fields, so no slice can sit closed without closeout evidence (#653).
- Add a pyright warning ratchet to `pr_checks_pyright`: the single pyright run emits `--outputjson` and an evaluation step fails the required check on `errorCount > 0` or `warningCount > PYRIGHT_WARNING_BASELINE` (committed value `2850`, the gate-environment count recorded at PR #651; lowered in the same PR whenever warnings are reduced), making the warning backlog monotonically non-increasing on `main` (#653).
- Name the guard in the slice template's Done Means significance and pin the guard workflow, the ratchet baseline, and the template sentence with `test_slice_closeout_guard_and_ratchet_surfaces`, so the enforcement itself cannot be silently removed (#653).

## [4.4.0] - 2026-07-08

- Retire the ten mechanical pyright warning families (339 warnings across 98 files) with runtime-inert edits: merge adjacent string literals, rename cross-module `_`-prefixed helpers to public names inside their private modules, add `super().__init__()` to flagged `__init__`s, bind discarded fluent-builder and side-effect call results to `_`, make the three lazy-export `__init__.py` `__all__` lists statically visible via `TYPE_CHECKING` import blocks, widen boundary parameter annotations to the honest incoming type while keeping every runtime guard, declare `UniversalExperimentLoop`'s late-bound instance variables in `__init__` with honest types, hoist call-expression parameter defaults to module constants, and break the `calibration/pipeline.py` ↔ `experiment/manifest_core.py` import cycle with a structural `CalibrationConfigProtocol` (#656).
- Promote the ten families to `error` in `[tool.pyright]` — four strict defaults (`reportPrivateUsage`, `reportUnsupportedDunderAll`, `reportUnusedFunction`, `reportUnnecessaryIsInstance`) plus zero-occurrence `reportUnnecessaryComparison` by deleting their downgrade lines, six off-by-default extras by setting them to `"error"` — leaving exactly eight warning downgrades (the Unknown/stubs/override cluster) (#656).
- Lower `PYRIGHT_WARNING_BASELINE` from `2850` to `2495` in `pr_checks_pyright` — the ratchet's first downward click; the honest instance-variable declarations retired 16 Unknown-family warnings beyond the 339, and the baseline pins the measured gate-environment count at zero headroom (#656).
- Extend `test_pyright_gate_config` to pin the promotions: the six extras assert `== "error"`, the five strict defaults assert absent-or-`error`, and the remaining warning-downgrade set asserts equal to the eight named families, so no future PR can silently demote a promoted rule (#656).

## [4.5.0] - 2026-07-08

- Adopt the organization's governance slice gate from `Vaquum/new-repository-template@c4a7a05` — `governance/slice_gate.py`, `governance/_common.py`, `governance/__init__.py`, run by the new `pr_checks_slice` workflow on every PR event and re-posted by `pr_checks_slice_on_issue` when a linked issue mutates (the rerun set includes sibling slice PRs, whose rule-9 verdicts depend on the mutated issue) — enforcing the eight mechanical PR↔slice rules: exactly one open slice issue cited via Closes/Fixes/Resolves, resolvable and not a PR, title byte-equality, every template Significance blockquote verbatim in the issue body, and the PR diff inside the issue's Surfaces globs and outside its Out of Scope globs — hardened per dual review against issue-form `###` headings (section terminators) and CRLF issue bodies (rule 6 normalisation) (#659).
- Extend the gate with rule 9 (PRD closure: the PR's closing set must be exactly {slice} while the slice's parent PRD has other open slice sub-issues, and exactly {slice, parent PRD} when the slice is the parent's last open one, resolved via the native sub-issues API) and rule 10 (every Done Means checkbox must be `[x]` or carry `OVERRULED: <reason>`; the post-merge evidence fields are structurally exempt), both fed back upstream (#659).
- Upgrade `slice_closeout_guard` from reopen-on-empty to fill-then-verify: a slice issue closed by a merged PR gets its Merge SHA, PR number, and required-check run ids written into the Done Means evidence fields by the guard and the close stands; reopen remains for closes with no merged closing PR and no evidence, and for writer failures, so no close rests without evidence (#659).
- Update the slice template's Done Means significance to name rule 10 and the closeout writer, drop the template's evidence checkbox now that the writer owns the evidence fields, exempt `governance/` from pyright analysis and the sdist manifest check, and pin the gate files, rule markers, workflow triggers, writer markers, and template sentence with `test_slice_gate_and_closeout_surfaces` (#659).

## [4.6.0] - 2026-07-09

- Annotate the indicator and feature layer's own signatures — every parameter and return flagged by `reportUnknownParameterType` or `reportMissingTypeArgument` across `limen/indicators` (39 files), `limen/features` (12), `limen/metrics` (5), `limen/targets/triple_barrier.py`, and `limen/scalers/rank_gauss_scaler.py` — with the honest narrowest types: `npt.NDArray[np.float64]` for the float64 indicator array pipeline, `npt.NDArray[np.int8]`/`np.bool_`/`np.intp` where the array construction says so, `list[dict[str, float]]` for the price-line dicts, `list[int]`/`list[float]`-or-array unions for the metric inputs, and `dict[str, Any]` only for the genuinely heterogeneous data and results containers, driving both rules to zero occurrences within the slice scope (314 direct warnings) (#662).
- Lower `PYRIGHT_WARNING_BASELINE` from `2495` to `1839`: the typed signatures cascade through downstream inference and retire 656 warnings, 342 beyond the direct count; the one revealed error-level diagnostic (`np.quantile`'s `floating[Any]` return against the scaler's `float64` cache declaration) is fixed by widening `RankGaussScaler.quantiles` to the honest `npt.NDArray[np.floating[Any]]` (#662).

## [4.7.0] - 2026-07-10

- Annotate the sfd, utils, calibration, and data layers' own signatures — every parameter and return flagged by `reportUnknownParameterType` or `reportMissingTypeArgument` across `limen/sfd` (12 files, excluding the two pandas reference-architecture files owned by slice 3), `limen/utils` (5), `limen/calibration` (3), and `limen/data/utils/splits.py` — with the honest narrowest types: `dict[str, Any]` for the heterogeneous data and results dictionaries the reference architectures pass end to end, `npt.NDArray[Any] | pl.DataFrame` for calibration validation features and `npt.NDArray[Any] | pl.Series` for labels (the LogReg path ships polars straight through where LightGBM/TabPFN convert) with `npt.NDArray[np.floating[Any]]` for probability vectors, `Callable[[Any, Any], float]` for the threshold metric, `list[dict[str, float]]` for the price-line dicts with `npt.NDArray[np.floating[Any]] | npt.NDArray[np.integer[Any]]` for the coerced close-price input, `list[pl.DataFrame]`/`list[datetime] | list[int]` for the split pipeline, and `dict[str, list[Any]]` for the foundational param spaces, driving both rules to zero occurrences within the slice scope (204 direct warnings) (#663).
- Lower `PYRIGHT_WARNING_BASELINE` from `1839` to `1278`: the typed signatures cascade through downstream inference and retire 561 warnings, 357 beyond the direct count; the annotations reveal no error-level diagnostics, with `split_data_to_prep_output`'s output dictionary declared `dict[str, Any]` at the literal so the typed `_alignment` sub-dictionary assigns cleanly, and `apply_confidence_filtering` widened to accept the `np.floating[Any]` threshold its calibration sibling produces (#663).

## [4.7.1] - 2026-07-10

- Add `tests/conftest.py` capping OpenMP to one thread on macOS (`os.environ.setdefault('OMP_NUM_THREADS', '1')` under `sys.platform == 'darwin'`): the full suite previously deadlocked at `test_tabpfn_train_evaluate_end_to_end` when the xgboost/lightgbm tests loaded one libomp runtime and TabPFN's torch loaded a second; conftest sets the cap before any test module import initializes either runtime, covers both `python -m tests.run` and direct pytest invocations, preserves explicit overrides, and leaves the Linux CI runners untouched (#667).
- Pin the cap with `tests/test_conftest_surface.py::test_darwin_openmp_thread_cap_is_pinned` so removal fails `pr_checks_tests` mechanically — CI runs on Linux and would never exercise the deadlock itself (#667).

## [4.8.0] - 2026-07-11

- Annotate the remaining signatures flagged by `reportUnknownParameterType` or `reportMissingTypeArgument` — `limen/experiment` (5 files), `limen/yaml` (2), `limen/cli/git_utils.py`, and the fifteen pandas-facing files (signature level only; the body rewrites stay with #643) — with the honest narrowest types: `dict[str, Any]` end to end for the reference-architecture data/results dictionaries (`ReferenceModel.train/predict/evaluate` now match the six callers annotated in #663), `npt.NDArray[np.integer[Any] | np.floating[Any]]` for binary prediction arrays, `npt.NDArray[np.bool_]` for masks, `pd.Series | npt.NDArray[Any]` unions for the confusion metric inputs, `dict[str, float]` for confusion and backtest-split returns matched invariantly to `rule_based_metrics`, `Callable[..., Any]` for the frame-polymorphic feature/indicator transforms (they run on `pl.DataFrame` eagerly and `pl.LazyFrame` in the pipe pipeline), `Callable[..., dict[str, Any]]` for architecture functions and the prep/model hooks with `Callable[[], dict[str, Any]]` for params, `Callable[[pl.DataFrame, Any], pl.DataFrame]` for the inverse scaler, a six-element `date | Any` tuple for `split_dates` so the `split_by_dates(*)` splat stays arity-checked, `list[datetime] | list[int]` for the datetime pipeline, `dict[Any, int] | dict[str, dict[Any, int]]` for `MSQ.distribution`, `set[str]` for the YAML rule vocabularies, and `subprocess.CompletedProcess[str]` for `run_git`, driving both rules to zero occurrences repo-wide (189 direct warnings) (#664).
- Lower `PYRIGHT_WARNING_BASELINE` from `1278` to `641`: the typed signatures cascade through downstream inference and retire 637 warnings, 448 beyond the direct count; the one revealed error-level diagnostic (pandas `Series.to_dict` returning `dict[Hashable, Any]` against `RuleBasedStrategy._backtest_split`'s `dict[str, float]` declaration) is fixed with a cast at the pandas boundary (#664).
- Promote `reportUnknownParameterType` and `reportMissingTypeArgument` to their strict-default `error` severity by deleting both downgrade lines from `[tool.pyright]`, and extend `test_pyright_gate_config` to pin the promotion: both rules join the absent-or-`error` assertions and the warning-downgrade set asserts equal to the six remaining families (`reportImplicitOverride`, `reportMissingTypeStubs`, and the Unknown Variable/Member/Argument/Lambda cluster) — phase 3 of the warning burn-down complete, closing PRD #661 (#664).

## [4.9.0] - 2026-07-11

- Add `typing_extensions>=4.12,<5` as a runtime dependency (PSF-2.0, pure Python, no transitive dependencies, recorded in `THIRD_PARTY.md`) and decorate every method that overrides a base-class method with `@override` imported as `from typing_extensions import override` — the Python 3.10-compatible source; when the Python floor reaches 3.12 the import moves to `typing` and the dependency drops — across the 50 flagged sites: the reference architectures' `train`/`predict`/`evaluate` (7 files), the reducers' `analyze_and_intervene`/`get_state`/`set_state` (5 files), the search strategies (2 files), the ML and rule-based manifest hooks, `ForwardVolNormalizedReturnTarget.transform`, and the yaml profiler's logging `Handler.emit`, so a base rename or signature drift that silently stops a method overriding becomes a required-check failure instead of a latent bug (#671).
- Promote `reportImplicitOverride` from `"warning"` to `"error"` in `[tool.pyright]` and extend `test_pyright_gate_config` to pin the promotion: the rule joins the `== "error"` extras, the warning-downgrade set asserts equal to the five remaining families (`reportMissingTypeStubs` and the Unknown Variable/Member/Argument/Lambda cluster), and the runtime dependency pin gains its own assertion (#671).
- Lower `PYRIGHT_WARNING_BASELINE` from `641` to `591` in `pr_checks_pyright`: the 50 decorated sites retire the rule's whole count with no cascade, and the baseline pins the re-measured gate-environment count at zero headroom — phase 2 of the warning burn-down complete, closing PRD #670 (#671).

## [4.9.1] - 2026-07-11

- Add `typing_extensions>=4.12,<5` to `requirements/constraints.txt`, restoring the exact mirror of the supported resolver envelope that `docs/Developer/Packaging.md` documents — the runtime dependency arrived in v4.9.0 with the constraints line outside that slice's scope (#676).
- Pin the mirror with `test_constraints_mirror_runtime_envelope`: the constraints file's non-empty lines assert equal as sorted lists — order-insensitive, duplicate-sensitive — to `[project] dependencies` plus the `all` and `release` extras, so a future dependency change that skips the mirror fails `pr_checks_tests` mechanically (#676).

## [4.10.0] - 2026-07-11

- Type the third-party boundaries flagged by the four `reportUnknown*` families — `reportUnknownMemberType`, `reportUnknownVariableType`, `reportUnknownArgumentType`, `reportUnknownLambdaType` — across `limen/yaml` (197 warnings), `limen/experiment` (91), `limen/cli` (31), and `limen/data` (27) with the house boundary techniques: typed intermediates declaring what the surrounding validation guarantees (`dict[str, Any]` YAML/JSON mappings, `list[Any]` parameter lists, `dict[Any, Any]` where `SfdParams` runtime-validates key types itself), casts at isinstance-guarded seams (`split_config` tuples, checkpoint metadata, intervention filter params), local defs with annotated parameters replacing the two unannotatable manifest prep/model lambdas, a `dict[str, Callable[[dict[str, Any]], Any]]` declaration typing the eleven intervention-dispatch lambdas through bidirectional inference, `field(default_factory=list[str])`-style parameterized factories for the dataclass fields, and declared `Callable[..., dict[str, Any]] | None` prep/model attributes on `UniversalExperimentLoop`, driving all four rules to zero occurrences within the slice scope (346 direct warnings) (#673).
- Add shared typed facades where an untyped library kills inference at every member access: `RoundTripYAML` Protocol with a `round_trip_yaml()` factory plus `is_mapping`/`is_list` TypeGuards in `limen/yaml/config.py` restating ruamel.yaml's own declared `load -> Any`/`dump` contract (ruamel guards its typing imports under `if False:  # MYPY`, so pyright reads every ruamel member as Unknown despite `py.typed`), consumed across the yaml store, parser, rules, compiler, the cli commands, and the experiment JSON seams; `_PCATransformer` Protocol with a `_pca_transformer()` factory in `manifest_core.py` for the sklearn PCA compression seam; and `_Arrow*` Protocols with `_arrow()`/`_arrow_ipc()` module facades in `historical_data.py` for the compiled pyarrow zero-copy validation surface — each facade returned through a function so the declared Protocol type survives (direct annotation narrows back to the concrete class on assignment) (#673).
- Lower `PYRIGHT_WARNING_BASELINE` from `591` to `245` in `pr_checks_pyright`: the four directories retire exactly their 346 direct warnings with zero cascade and zero revealed error-level diagnostics, and the baseline pins the re-measured gate-environment count at zero headroom (#673).

## [4.11.0] - 2026-07-13

- Type the remaining `reportUnknown*` residue — 228 warnings across `limen/scalers` (47), `limen/sfd` (45), `limen/utils` (29), `limen/features` (24), `limen/metrics` (19), `limen/cohort` (44), `limen/inference` (8), `limen/log` (8), `limen/backtest` (2), `limen/calibration` (1), and `limen/indicators` (1), including cast-level-only work in the pandas-facing files (#643 keeps the body rewrites) — with the slice-1 techniques: declared accumulator intermediates (`list[pl.Expr]` scaler expressions, `list[pd.DataFrame]` log rows, `list[npt.NDArray[np.float64]]` score parts, `list[tuple[float, int]]` event sweeps), `_is_integral`/`_is_floating` TypeGuards fusing the `(int, np.integer)`/`(float, np.floating)` isinstance guards with the honest parameterized narrow in the three cohort selectors, identity casts at isinstance-guarded JSON and pandas seams, typed `dict[str, Callable[[pl.Expr, Any], pl.Expr]]` rule-based predicate lambdas, declared DLinear weight attributes, and a module-level def replacing the one unannotatable manifest feature lambda, driving all four rules to zero occurrences repo-wide (#674).
- Add typed facades over the remaining untyped third-party surfaces, each returned through a factory function so the declared Protocol survives assignment narrowing: sklearn `StandardScaler`/`PCA`/`KMeans` in the diverse-metrics selector, `LogisticRegression` in the logreg reference architecture, `CalibratedClassifierCV` in probability calibration, per-file `sklearn.metrics` module facades (binary, continuous, multiclass, balanced, safe-OVR-AUC, confidence filtering), and a lazy `statsmodels.tsa.stattools` module facade for the ADF test — resolvable modules are structurally checked against their inferred signatures, so `zero_division` stays `Any` (sklearn's own default is the string `'warn'`), `roc_auc_score`/`adfuller` return `Any` behind the pre-existing honest call-site casts, and `autolag` is keyword-only; the two revealed error-level diagnostics (polars `Series.mean` returning `PythonLiteral | None` against the logreg scaler's `dict[str, float]`, and the confidence threshold's `np.floating[Any]` declaration) are fixed with boundary casts and the honest numpy scalar annotation (#674).
- Close the pyright warning ratchet at zero: the four `reportUnknown*` downgrade lines are deleted from `[tool.pyright]` (strict-default `error`), `reportMissingTypeStubs` is set to `"none"` as the campaign's single documented exception (the rule reports the absence of third-party stub packages for sklearn, statsmodels, lightgbm, xgboost, and ta-lib — fixable only by vendoring stubs, rejected as a permanent maintenance surface), `PYRIGHT_WARNING_BASELINE` reaches `0`, and `test_pyright_gate_config` pins the terminal shape: the Unknown quartet joins the absent-or-`error` assertions, the warning-downgrade set asserts empty, the `"none"` set asserts exactly `{'reportMissingTypeStubs'}`, and the baseline line asserts literal `0` — the gate's steady state becomes `errors=0 warnings=0 baseline=0`, closing the campaign at 2,850 → 0 across four phases (#674).

## [5.0.0] - 2026-07-13

- **Breaking:** rewrite `limen.backtest.backtest_snapshot()` from a pandas-DataFrame-in/DataFrame-out ledger to a `Mapping[str, Any]`-in/`dict[str, float]`-out one. Callers that duck-typed a `pd.DataFrame` as the `columns` input still work; callers reading the previous one-row `pd.DataFrame` result (e.g. `.iloc[0]['col']`) must switch to plain dict access (`result['col']`). `long_flat_strategy()` and `ExecutionResult(pos, gross, net)` follow suit — inputs are duck-typed via `np.asarray` (pandas `Series`, lists, and arrays all still work), but the returned `pos`/`gross`/`net` fields are now `npt.NDArray[np.float64]` instead of `pd.Series`, so index-based access on the result no longer applies. The pandas-index full-window validation contract is replaced by an explicit length check, and `columns` missing a required key or carrying mismatched column lengths now raises a specific `ValueError` instead of a `KeyError` or a misleading "requires at least one row". `avg_win_bps`/`avg_loss_bps`/`cvar_95_pnl_bps` keep their NaN-on-empty sentinel behavior; percentiles keep `np.quantile`'s linear interpolation (never polars' `nearest` default) so `edge_bps_p5/p50/p95`, `pnl_bps_*`, `cost_bps_*`, and `drawdown_bps_*` are bit-for-bit unchanged. Verified behavior-preserving with a golden-master harness (14 edge cases — flat/all-in/alternating positions, no-winners/no-losers, single/two-bar windows, execution-lag and notional-rate sweeps, fee/slip combinations, NaN prices, a ≥20-bar CVaR-active window — captured from the prior pandas implementation) plus 3,000-trial differential fuzzing against it, both reporting zero mismatches (#378).
- **Breaking:** convert the `limen.cohort.sfc` selectors (`top_n`, `backtest_pareto`, `diverse_metrics`) and `Cohort._build_selector_context`'s `results.csv` load from pandas to polars. `context['results']` passed to a custom selector is now a `polars.DataFrame` (`pl.read_csv(..., infer_schema_length=None)`), and the three built-in selectors reject a pandas `DataFrame` with `ValueError` where they previously required one. `coerce_id`'s missing-value check moves from `pd.isna` to an explicit `None`/`NaN` check with identical semantics. `diverse_metrics`' IQR outlier trim keeps `np.quantile`'s linear interpolation (not polars' `nearest` default) so the PCA/KMeans medoid selection is unaffected. Verified with 2,900-trial differential fuzzing (NaN/inf metrics, tied scores, varying `min_signals`/`iqr_multiplier`/`n_clusters`/`target_count`) against the prior pandas implementation — zero mismatches, including identical error behavior. pandas now remains only in `limen/log/` (`Log`, `experiment_parameter_correlation`, `experiment_backtest_results`, `permutation_confusion_metrics`), which depends on pandas-only features (MultiIndex results, `.corr(method='kendall')`, ordered-Categorical cohorts, a label-aligned bootstrap) with no polars equivalent (#378).
- Add a declarative `uel.pruning_strategies` YAML block: each entry names a reducer by its `REDUCER_REGISTRY` key (`budget`, `correlation`, `focus`, `sanity`, `saturation`) and forwards `params` to its constructor. `PruningStrategiesSpec` validates the block (list shape, known reducer types, unknown fields, `params` must be a mapping) before `limen validate`/`limen run` proceeds; `build_pruning_strategies()` compiles it into concrete reducer instances, mirroring the existing `build_search_strategy()` pattern, and is wired into both `limen run` and `limen run --resume` so a YAML experiment gets the same feedback control previously only reachable through the Python API. `limen run` now constructs the search strategy, pruning strategies, and compiled SFD before creating the results directory, so a malformed `pruning_strategies` block reports a clean CLI error instead of a raw traceback with an orphaned results directory left behind.
- Fix `uel.search_strategy.seed`: add it to the YAML schema's `search_strategy` allowlist so a seeded `random` search no longer produces a spurious "unknown field" validation warning; the compiler already read and applied it.
- Add three new guides — [Perturbation Strategies](docs/Perturbation-Strategies.md) (the five parameter-controlled perturbation primitives, when to use each by model type, and deriving feature importance from an ablation sweep), [Fractional Differentiation](docs/Fractional-Differentiation.md) (stationarity, `find_min_d`/ADF, and wiring `fractional_diff` into a manifest or YAML experiment), and [Triple-Barrier Method](docs/Triple-Barrier-Method.md) (the three barriers, sizing the reward-to-risk ratio, and attaching `TripleBarrierTarget`) — and route them from the README, docs hub, and `docs-site/scripts/assemble-docs.mjs`.
- Fill documentation gaps surfaced by an audit of issue #378 (WP-Limen-0009): inline-metrics coverage in [Universal Experiment Loop](docs/Universal-Experiment-Loop.md), a reducer selection matrix and tuning guidelines plus the new YAML `pruning_strategies` and `intra_callback` examples in [Reducers And Feedback](docs/Reducers-And-Feedback.md), a perturbation-impact analysis section in [Log](docs/Log.md), and a `uel` execution-options reference table in [Experiment Manifest](docs/Experiment-Manifest.md). Correct two stale claims: [Cohort](docs/Cohort.md) now states `context['results']` is a polars DataFrame, and `limen/backtest/README.md` now correctly describes snapshot outputs as basis-point scaled (not percent units).
- Add integration test coverage that was previously only exercised in isolation: a real reducer wired through `FeedbackController` and driven by the live feedback cycle actually trims a `UniversalExperimentLoop` run; `GridStrategy` under live feedback re-plans its domain and stops yielding a removed value; and a single chained test covering `with_params_override()` → `prepare_data()` → class-based target training → inline-metrics emission. Add a `test_yaml_code_fences_parse` guard (sibling of the existing Python-fence test) that `yaml.safe_load`s every ` ```yaml ` fence across `README.md`, `docs/`, and package `README.md` files, so doc-embedded YAML examples — including the new reducer configuration example — can't silently rot (#378).

## [5.1.0] - 2026-07-14

- Heal the PyPI publish pipeline: bump past the burned `5.0.0` filename (PyPI permanently rejects a previously used filename, so GitHub stood at v5.0.0 while PyPI served 4.11.0 and every publish retry re-failed) and add a pre-build filename-availability guard to `pr_publish_pypi.yml` that queries the PyPI JSON API and fails loud, with the burned filenames named, before anything is built or uploaded (#687).
- Confine the release model to prose: `scripts/create_release.py` computes the tag from `pyproject.toml`, validates it against `TAG_RE` (`^v\d+\.\d+\.\d+$`), rejects any model deviation on `tag` or `version`, requires the version's `CHANGELOG.md` entry before tagging, and appends mechanical traceability (merged pull requests since the previous tag, compare link, changelog anchor); the new offline `tests/test_release_contract.py::test_release_tag_authority_and_traceability` pins the boundary (#687).
- Gate the tag-to-publish path: the publish job runs behind the `pypi` GitHub environment (mirrored in the PyPI trusted-publisher configuration), the resolved tag is re-validated against the release-tag shape and cross-checked against the built version, tag names reach shell steps only through `env:` indirection, and a `v*` tag ruleset restricts release-tag creation, update, and deletion to the GitHub Actions integration (settings evidence in the slice closeout) (#687).
- Ship release deliverables: after a successful PyPI publish the workflow attaches the wheel, sdist, and a CycloneDX `sbom.json` to the GitHub release and appends their SHA-256 digests to the release body, replacing the dead `attach_release_assets` job that never ran on the live `workflow_run` path (#687).
- Harden every workflow: least-privilege top-level `permissions:` with job-scoped elevations, full commit-SHA pins for every action reference, `persist-credentials: false` on every checkout except the release tag push, and CI tool installs constrained by `requirements/constraints.txt`, whose mirror invariant in `test_constraints_mirror_runtime_envelope` now spans the `test` extra and the bare CI tools (`build`, `cyclonedx-bom`, `pip-audit`) with extras stripped, because constraints files reject extras (#687).
- Add the dependency vulnerability gate: `governance/check_dependency_vulnerabilities.py` (adopted from Vaquum/new-repository-template@c4a7a05, adapted for Python 3.10) runs pip-audit over `[project.dependencies]` in the new `pr_checks_supply` required check; a CVE blocks merge unless `.github/vuln_exceptions.json` carries an `id` + `reason` + `expiry` entry, an expired exception fails again, and `.github/dependabot.yml` (pip and github-actions ecosystems, weekly) keeps the pins fresh (#687).
- Extend `tests/test_packaging_surface.py` with `test_supply_chain_surfaces` — every workflow declares `permissions:`, zero mutable-tag `uses:` references, the checkout credential policy, the dependabot and vuln-gate files, the publish guard/environment/asset-upload surfaces, and `TAG_RE` in the release script — and add `docs/Developer/Release-Policy.md`, the repo-local publish-path contract, routed into the docs site (#687).

## [5.2.0] - 2026-07-14

- Add the `dollar_bar_crash_reversal` feature and foundational rule-based SFD over native `$15M` BTCUSDT dollar bars, with a bundled 80-point exhaustive YAML grid across crash momentum, maker-flow deviation, and 30–120 minute wall-clock holds (#692).
- Extend `RuleBasedStrategy` with mean compounded net PnL per executed trade and its aligned executed-trade denominator while preserving the generic 20-column snapshot ledger; the shipped sweep fixes costs at 10 bps fee plus 5 bps slippage per side and retains the default one-bar execution lag (#692).
- Add fixture-backed feature, manifest, YAML, CLI, and backtest regressions plus operator documentation for the signal's one-row availability boundary, causal trailing flow baseline, fixed date splits, and sparse intraday evidence contract (#692).

## [5.2.1] - 2026-07-15

- Replace the global `* @zero-bang` rule in `.github/CODEOWNERS` with ownership of the enforcement surfaces — `/governance/`, `/.github/`, and `/tests/test_packaging_surface.py`, each owned by `@mikkokotila` and `@zero-bang` — and enable `require_code_owner_review` on branch ruleset 5406995 via the API, so a PR touching the files that decide merge verdicts cannot merge without an approval from a non-author code owner: a server-side layer the judged PR's own merge ref cannot edit. The global rule had to go because under `require_code_owner_review` it would have made `@zero-bang` a required approver for every PR, not only the enforcement surfaces; explicit reviewer requests replace the auto-request convenience it provided (#691).
- Add `.github/workflows/pr_checks_slice_sweep.yml`, a scheduled rerun (every six hours, plus `workflow_dispatch`) of `governance/slice_gate.py` for every open PR targeting main, executed from a checkout of main and reposting each PR's `pr_checks_slice` check-run on its head SHA with the same fail-closed truncation contract as the on-issue rerun, so a stale gate verdict survives at most one sweep interval even if `pr_checks_slice_on_issue` crashes before posting (#691).
- Trim `governance/_common.py` to the surface Limen's gates import — `__all__ = ['CLOSING_KEYWORD_RE', 'REPO_ROOT', 'fail_setup']`: the closing-keyword pattern for the slice gate plus the repo root and setup-failure reporter for the dependency vulnerability gate that arrived with v5.1.0 — removing the upstream-template helpers (`CC_RE`, `resolve_package_dir`, `significant_lines`, `find_python_files`, `TYPING_BUDGET`) that reference gates Limen never adopted; the divergence from the upstream template is documented in the module docstring (#691).
- Add `test_governance_hardening_surfaces` to `tests/test_packaging_surface.py`, pinning the three CODEOWNERS owner lines, the sweep workflow's cadence trigger, `pr_checks_slice` check-run POST and truncation-refusal marker, and `_common.py`'s trimmed `__all__` surface inside the required `PR Checks Tests` gate (#691).
- Delete branch ruleset 12529363, a weaker near-duplicate of Protect-Main (5406995), after verifying every rule it carries exists at equal or stricter strength in 5406995 — deletion and non_fast_forward identical, pull_request at 0-vs-1 required approvals with a merge-method superset, copilot_code_review identical — leaving exactly one active ruleset as the branch law (#691).

## [5.3.0] - 2026-07-15

- Adopt the Conventional Commits gate from the org template: `governance/cc_gate.py` (source `Vaquum/new-repository-template@405b84d3`, provenance in the docstring) enforces CC v1.0.0 on the PR title, on every non-merge commit subject in the PR's commit range, and — diverging deliberately from upstream's single-reference short-circuit — on the title of every closing-referenced issue carrying the `slice` label, so rule-9 last-slice PRs (whose closing set is {slice, parent PRD}) no longer skip slice-title validation while PRD titles stay exempt; the divergence is filed upstream as new-repository-template#61 (#709).
- Run the gate on every PR via `.github/workflows/pr_checks_cc.yml`, adapted to Limen law: Python 3.10 CI parity, SHA-pinned actions with `persist-credentials: false`, least-privilege permissions, and `fetch-depth: 0` for the commit-range scan; combined with slice-gate rule 5 (PR title byte-equals the slice title), slice titles are confirmed Conventional Commits and PR titles inherit it. The gate also carries upstream's AI/LLM-attribution scan: commit subjects and messages in the range must not name an AI assistant or carry AI attribution trailers (#709).
- Restore `CC_RE` to `governance/_common.py` — now with a real consumer — making its surface `__all__ = ['CC_RE', 'CLOSING_KEYWORD_RE', 'REPO_ROOT', 'fail_setup']`, and rewrite `.github/ISSUE_TEMPLATE/slice.yml`'s title guidance from the noun-phrase form to the CC subject form so authors write gate-passing slice titles (#709).
- Pin the new surfaces with `test_cc_gate_surfaces` in `tests/test_packaging_surface.py` — gate file and its `_common` import, workflow triggers and invocation markers, the four-name `_common.py` surface, the template guidance marker, and a live subprocess run of the gate on a passing case — and update `test_governance_hardening_surfaces` to the restored surface (#709).

## [5.4.0] - 2026-07-15

- Attach the GitHub build-provenance Sigstore bundle to every release as the `provenance.intoto.jsonl` asset: `pr_publish_pypi.yml` stages the `actions/attest-build-provenance` bundle output in `build_distribution`, ships it through a `release-provenance` artifact, uploads it beside the wheel, sdist, and `sbom.json`, and covers it in the release body's SHA-256 digest block, so a consumer can verify a downloaded artifact online (`gh attestation verify <artifact> --repo Vaquum/Limen`) or fully offline against the bundle (#712).
- Add `docs/Roadmap.md`, the issue-anchored twelve-month roadmap (2026-07 through 2027-06) ranking seven delivery themes by contribution to credible alpha discovery, naming the leakage-safe evaluation and statistical acceptance gates that `docs/Benchmark.md` disclaims today as committed intent, and stating explicit non-goals and its own review cadence; assembled at `overview/roadmap` and linked from the product home and docs hub (#712).
- Add `docs/Developer/Security-Assurance-Case.md`, the requirement-by-requirement argument for Limen's security posture — threat model, trust boundaries, six requirements each with argument and mechanical evidence, residual risks, and verification commands; assembled at `developer/security-assurance-case` (#712).
- Commit in `SECURITY.md` to crediting vulnerability reporters in the fix's release notes and changelog entry unless they request otherwise, and document release-artifact verification with a pointer to the release policy's new `Verifying release artifacts` section, which `docs/Developer/Making-Release.md` mirrors in its deliverables and evidence lists (#712).
- Pin the new surfaces inside required gates: `test_supply_chain_surfaces` reds a PR that drops the provenance staging, upload, or digest coverage; `test_site_assembly_preserves_authoring_and_navigation_contracts` and `test_documentation_corpus_is_fully_routed_into_the_site` red one that removes either new page or its route; `test_public_risk_and_install_contracts_remain_visible` reds one that removes the reporter-credit or verification commitments (#712).

## [5.4.1] - 2026-07-15

- Default the release-notes model in `scripts/create_release.py` to `claude-sonnet-5` (from `claude-opus-4-6`): the release model composes prose only — every identifier is computed mechanically and pinned by `tests/test_release_contract.py` — so the Sonnet tier is sufficient and roughly 40% cheaper per token; `ANTHROPIC_MODEL` remains the override (#715).
- Disable thinking explicitly in the release script's API call: `claude-sonnet-5` runs adaptive thinking when the parameter is omitted, which would lead the response with a thinking block (breaking the script's first-content-block text extraction) and spend thinking tokens against the 4096-token output budget. The parameter is gated on the model: overrides matching `OMIT_THINKING_MODEL_PREFIXES` (`claude-fable`, `claude-mythos`) omit it entirely via the SDK's `NOT_GIVEN` sentinel, because those models reject an explicit disabled configuration (#715).
- Pin the new default inside the required `PR Checks Tests` gate: `test_supply_chain_surfaces` reds a PR that reverts the script to an Opus model, drops the explicit thinking configuration, or reintroduces an Opus reference (#715).

## [5.5.0] - 2026-07-15

- Add `tests/test_property_contracts.py`, Hypothesis property-based tests over three contractual surfaces: the manifest validator's `uel.n_permutations` fail-loud rules (generated bool/none/string/float/non-positive families all rejected; in-budget integers accepted and over-budget rejected against the template's parameter space), `ParamSpace` cardinality laws (full enumeration equals the cartesian product without duplicates; sampling is unique and seed-deterministic), and `split_sequential` partition invariants (no row lost, duplicated, or reordered for generated frame lengths and ratios). A registered deterministic profile (`derandomize`, bounded examples, no deadline) keeps the required gate reproducible (#718).
- Wire `hypothesis>=6,<7` into the `test` extra, `requirements/constraints.txt` (the envelope mirror is test-enforced), and the `pr_checks_tests.yml` install line, so the property suite runs inside the required `PR Checks Tests` gate; OpenSSF Scorecard's Fuzzing check detects Hypothesis usage, and the Best Practices Gold criterion `dynamic_analysis` is met by the same work (#718).
- Pin the new surfaces in `test_supply_chain_surfaces`: the workflow install line and the test-extra entry red any PR that silently drops the property-testing capability (#718).

## [5.5.1] - 2026-07-15

- Clear the four moderate npm advisories from the docs-site lockfile — `js-yaml` GHSA-h67p-54hq-rp68 and GHSA-mh29-5h37-fv8m, `markdown-it` GHSA-38c4-r59v-3vqw and GHSA-6v5v-wf23-fmfq — by extending the existing `overrides` stanza in `docs-site/package.json` (`js-yaml@^4` → `^4.2.0`; `markdown-it` → `^14.2.0`, the higher of the two advisories' fixed floors) and regenerating `package-lock.json`; the resolved graph now carries js-yaml 3.15.0/4.3.0 and markdown-it 14.3.0, and the full Docusaurus build passes under the lifted versions (#719).
- Pin the advisory floors inside the required `PR Checks Tests` gate: `test_supply_chain_surfaces` parses the site lockfile and reds any PR whose resolved `js-yaml` falls below 3.15.0/4.2.0 by major or whose `markdown-it` falls below 14.2.0, so a future Docusaurus upgrade or lockfile regeneration cannot silently reintroduce them (#719).

## [5.5.2] - 2026-07-16

- Deliver slice-gate verdicts rerun-first: `pr_checks_slice_on_issue.yml` and `pr_checks_slice_sweep.yml` now look up the canonical `pr_checks_slice` pull_request run for each affected PR head and rerun it when its conclusion diverges from the computed verdict (new job-scoped `actions: write`), so the checks UI keeps a single truthful entry that flips green after Done Means evidencing and red on issue drift with zero manual reruns; the API check-run POST remains only as the fail-closed fallback when no rerunnable canonical run exists. Downstream of the stale-red observed live on PR #723 and filed upstream as Vaquum/new-repository-template#65 (#724).
- Add `.github/workflows/pr_merge_readiness.yml`: one auto-updated, marker-tagged comment per PR that evaluates every merge condition together — each required context's latest conclusion on the head, the review decision, and the unresolved-conversation count — with a single verdict line, refreshing on pushes, review events, thread resolution, and check-suite completions (self-retrigger guarded); informational only, never a required check (#724).
- Require the three-gate status triple in agent PR reports via `Claude.md`: required checks n/n, review decision, and unresolved-conversation count from a live same-turn fetch, with "mergeable" reserved for the full conjunction (#724).
- Pin the new surfaces in `test_governance_hardening_surfaces`: the rerun delivery and `actions: write` scopes in both verdict workflows, and the readiness workflow's trigger families and comment permission (#724).

## [5.6.0] - 2026-07-16

- Hash-pin every workflow dependency install: `requirements/ci/` gains nine pip-compile-generated sets (`--generate-hashes`, resolved on Python 3.10 for Linux, compiled from the same envelope as `requirements/constraints.txt`, with the project excluded via `--no-emit-package`), and every `pip install` across the ten pip-installing workflows becomes `pip install --require-hashes -r requirements/ci/<profile>.txt` followed by `pip install --no-deps -e .` (or the built wheel) where the project itself is needed — closing the range-substitution supply-chain hole OpenSSF Scorecard's Pinned-Dependencies check scores. The two `--upgrade pip` invocations are removed outright, and the multi-Python Package Install matrix keeps its constraints-based built-wheel install, the one tolerated unhashed site (#720).
- Update the release policy's workflow-hardening invariant from constraints-bounded installs to hash-verified installs, with `requirements/constraints.txt` remaining the human-readable envelope the sets are compiled from (#720).
- Pin the new bar inside the required `PR Checks Tests` gate: `test_supply_chain_surfaces` reds any PR that adds a workflow `pip install` without `--require-hashes`, drops a hashed set, or removes the policy line (#720).
- At merge time, enable `require_last_push_approval` on branch ruleset 5406995 via the API (recorded in the slice closeout), so a post-approval push requires re-approval — the Branch-Protection lever of PRD #717 (#720).

## [5.6.1] - 2026-07-16

- Fix the merge-readiness workflow so it actually runs: `pull_request_review_thread` is a webhook event, not an Actions trigger, so `pr_merge_readiness.yml` as merged by #728 failed GitHub's startup validation on every event (zero-job workflow-file failure runs) and never posted its comment; the trigger becomes `pull_request_review_comment`, the review-thread pagination call gains explicit cursor branches, and the trigger pin in `test_governance_hardening_surfaces` follows (#730).
- Correct the released `5.6.0` entry's hashed-set count from seven to nine: the review round added the `coverage-tools` and `runtime-env` profiles after the entry was written (#730).

## [5.6.2] - 2026-07-16

- Lift the pyarrow envelope from `>=18,<23` to `>=23.0.1,<24` in the `data` and `all` extras and the `requirements/constraints.txt` mirror, clearing the three high-severity Dependabot alerts for GHSA-rgxp-2hwp-jwgg (fixed in 23.0.1, outside the old cap); the three pyarrow-bearing hashed sets (`runtime-env`, `research-env`, `dev-env`) regenerate to `pyarrow==23.0.1` with the other six byte-stable, and a fresh Python 3.10 environment ran the full suite under the lifted envelope at the 92% coverage floor before the PR opened (#732).

## [5.7.0] - 2026-07-17

- Add `fuzz/fuzz_yaml_manifest.py`, a coverage-guided Atheris harness driving `limen.yaml.parse` into `limen.yaml.validate` — both surfaces contractually collect errors without raising, so any uncaught exception under fuzz is a genuine finding — run time-boxed by the new non-required `Fuzz Smoke` workflow on every PR, weekly by schedule, and on manual dispatch; this is also the exact surface OpenSSF Scorecard credits for Python fuzzing (`import atheris`), correcting PRD #717's premise that Hypothesis would score the Fuzzing check (#735).
- Pin the fuzzing engine in a tenth hashed install set (`requirements/ci/fuzz-tools`), keep the workflow inside the `--require-hashes` invariant, ship the harness in the sdist, and red any PR that drops the harness, its atheris import, the schedule cadence, or the hashed set via `test_supply_chain_surfaces` (#735).

## [5.8.0] - 2026-07-19

- Export the 23-module dynamic-target/entry-score/regime feature family and the production-used `volume_ratio` and `sma_ratios` into `limen.features` with documentation rows in `docs/Features.md`, closing the audit finding that ~18% of the feature library was unreachable through the public namespace (#750).
- Give `limen.backtest` the explicit `__all__` re-export surface (`backtest_snapshot`, `long_flat_strategy`, `ExecutionResult`) every sibling package already has, and wire it into the export-documentation contract test (#750).
- Delete the dead `limen/indicators/_bbands.py` helper and its orphan tests — `bbands.py` computes its own rolling standard deviation and no production module imported the helper (#750).

## [5.8.1] - 2026-07-21

- Clear the four npm advisories that red the required `PR Checks Docs Site` gate on every branch — `body-parser` GHSA-v422-hmwv-36x6, `brace-expansion` GHSA-3jxr-9vmj-r5cp, `shell-quote` GHSA-395f-4hp3-45gv, and `webpack-dev-server` GHSA-f5vj-f2hx-8m93 + GHSA-m28w-2pqf-7qgj — by extending the `docs-site/package.json` overrides stanza with the advisories' fixed floors (`^1.20.6`, `^1.1.16`, `^1.8.5`, `^5.2.6`) and regenerating the site lockfile; `test_supply_chain_surfaces` gains the four override asserts and resolved-version floor pins so a future lockfile regeneration cannot silently reintroduce them (#753).

## [5.9.0] - 2026-07-21

- Auto-resolve `prep_each_round` in `UniversalExperimentLoop.run`: the parameter default becomes `None` (`bool | None`), resolving to `True` for manifest-driven SFDs and `False` for custom SFDs, so the documented two-line hero call — `limen.UniversalExperimentLoop(data=..., sfd=limen.sfd.logreg_binary)` then `uel.run(experiment_name='logreg-first')` — runs without tripping the guard; an explicit `prep_each_round=False` with a manifest-driven SFD still raises `prep_each_round must be True for manifest-driven SFDs`, and explicit `True` is unchanged; non-bool values (`0`, `numpy.bool_`) raise `TypeError` at intake instead of silently degrading to first-round-only prep (#755).
- Align the runtime-rule statements with the auto-resolved default in `docs/Universal-Experiment-Loop.md`, `docs/Single-File-Decoder.md`, `docs/Experiment-Manifest.md`, and `limen/experiment/README.md`, and pin the new contract in `tests/test_experiment_core_standard_csv.py`: the default proceeds past the guard and preps every round for manifest-driven SFDs, explicit `False` still fails loud, and the custom-SFD default keeps first-round-only prep (#755).

## [5.9.1] - 2026-07-22

- Clear the two npm advisories published upstream overnight that red the required `PR Checks Docs Site` gate on every branch — `fast-uri` GHSA-4c8g-83qw-93j6 + GHSA-v2hh-gcrm-f6hx and `svgo` GHSA-2p49-hgcm-8545, both high — by extending the `docs-site/package.json` overrides stanza with the advisories' fixed floors (`^3.1.4`, `^3.3.4`) and regenerating the site lockfile; `test_supply_chain_surfaces` gains the two override asserts and resolved-version floor pins, the same guardrail shape as #753's four (#758).

## [5.9.2] - 2026-07-22

- Restore the explicit `prep_each_round` contract in `UniversalExperimentLoop.run`, reverting the 5.9.0 auto-resolve: the parameter is `bool = False` again and manifest-driven SFDs require an explicit `prep_each_round=True`, failing loud otherwise — implicit inference of a run-defining setting contradicted the explicit, fail-loud design law, and the documented samples now show the argument instead (#756).
- Keep the 5.9.0 intake hardening, tightened to the restored contract: non-bool `prep_each_round` values (`0`, `None`, `numpy.bool_`) raise `TypeError` before any guard, and the contract tests re-pin the explicit behavior (default raises for manifest-driven SFDs, explicit `True` preps every round, custom-SFD default preps first round only) (#756).

## [5.9.3] - 2026-07-22

- Reconcile API-posted `pr_checks_slice` check-runs at verdict delivery in the on-issue and sweep recovery workflows: an API-posted check-run outranks the workflow-run entries of the same name and only a newer POST supersedes it, so a fallback failure POSTed while the canonical run was still in progress kept PR #757 blocked after the canonical run was rerun green — delivery now classifies check-runs by check suite, POSTs a superseding verdict whenever the latest API-posted check-run disagrees, and falls back to a fail-closed POST only when no surface carries a verdict at all (#760).
- Truncate the on-issue fallback summary with a parameter expansion instead of the SIGPIPE-prone `printf | head -c` pipe (the sweep's existing form), and pin the reconciliation markers (`check_suite_id`, `LATEST_POSTED`) plus the truncation form in `test_governance_hardening_surfaces` (#760).

## [5.9.4] - 2026-07-25

- Clear the two npm advisories that redded the required `PR Checks Docs Site` gate on every branch — `brace-expansion` GHSA-mh99-v99m-4gvg (DoS via unbounded expansion causing an out-of-memory crash) and `postcss` GHSA-r28c-9q8g-f849 (path traversal in source-map auto-loading disclosing arbitrary `.map` files), both high. The existing `brace-expansion` override at `^1.1.16` did not clear the advisory: it covers every version `<= 5.0.7`, so the overrides stanza now pins the first patched release `5.0.8`, and `postcss` gains a `^8.5.18` floor over the resolved `8.5.15`. `npm --prefix docs-site run security:audit` reports no vulnerabilities and `npm --prefix docs-site run check` builds clean.
- Pin `astral-sh/ruff-action` to `0.15.21`, the release the hashed dev environment already installs. The action carried no version input and resolved the newest ruff, so 0.16.0 stabilising `PLR0917` and changing `RUF100`/`BLE001` handling redded the required `PR Checks Ruff` gate on every branch at once against roughly 25 pre-existing violations in files no PR had touched. The gate now executes the version the repo pins, and raising it becomes a deliberate change.

## [5.9.5] - 2026-07-26

- Adopt the canonical governance gate library from `Vaquum/new-repository-template`: fifteen gate modules Limen did not have (`check_budget_ratchet`, `check_coverage_floor`, `check_coverage_ratchet`, `check_diff_coverage`, `check_docstrings`, `check_file_size_balance`, `check_module_budgets`, `check_module_docstrings`, `check_no_swallowed_violations`, `check_test_code_ratio`, `check_test_fallbacks`, `fail_loud_gate`, `typing_gate`, `version_gate`) plus refreshes of the four it had behind. `slice_gate.py` gains the extracted `_*_failures` helpers and 332 lines of upstream hardening; `_common.py` gains `TYPING_BUDGET`, `find_python_files`, `resolve_package_dir`, and `significant_lines`; `check_dependency_vulnerabilities.py` picks up its upstream fixes. Every module is pure stdlib plus `_common`, so no dependency changes: `pyyaml` was already pinned in `requirements/ci/gate-tools.in`. No gate becomes a required check in this slice (#775).
- Drop the four Limen-local divergence notes from `cc_gate.py`: upstream has absorbed and improved all of them. The attribution scan no longer treats `api` or `code` as Gemini qualifiers, so "Gemini API client" — ordinary exchange vocabulary in this repository — stops hard-failing a required gate; the `co-authored-by` alternation is word-bounded so a surname like Hillman cannot match `llm` as a substring; and the linked-issue rule now checks every closing-referenced issue except `planning`-labelled parent PRDs rather than only `slice`-labelled ones, which is the broader form.
- Add the gate test layer as `governance/tests/`: eleven unit-test modules, `conftest.py`, and the ruleset fixtures, 99 tests passing. The thirteen contract-test modules that pin the workflows, the ruleset snapshot, and the constitution are deliberately not in this slice — they assert surfaces that do not exist yet — and land with those surfaces. `ruleset_gate.py` and `privileged_ruleset_audit.py` are held back for the same reason, so every module here ships with its own proof.
- Calibrate three budget files at Limen's measured state rather than at zero, so the ratchet laws hold from the first PR without a preparatory clean-up: `.github/module_budgets.json` declares 413 modules (394 under `limen/`, 19 under `governance/`) each at its current significant-line count rounded up to the next ten; `.github/typing_budget.json` seeds 879 `Any` references across ten patterns with `package_root` set to `limen`; `.github/fail_loud_budget.json` seeds the eleven existing silent-fallback sites. Every one can only ever fall. `.github/coverage_budget.json` is not in this slice: its `branch` floor has never been measured for this repository and seeding it with an invented number would defeat the gate.
- Record the measured baseline the rest of the programme closes against: `check_module_docstrings` 393 violations, `check_test_fallbacks` 164 sites across 37 files, `check_docstrings` 9, `check_test_code_ratio` 0.5957 against a 0.60 floor, `check_file_size_balance` 35.83 against a 16.00 bound, and 541 ruff findings in `limen/` plus 63 in `tests/` under the upstream ruleset.

## [5.10.0] - 2026-07-26

- Adopt the eleven-law constitution from `Vaquum/new-repository-template` as `CLAUDE.md`, replacing the XML-tagged prompt that pointed at `Project.md` and was never a constitution. Nineteen laws here rather than upstream's eleven, because law 17 requires one law per required status check and this repository ships a package: alongside the governance gates it carries packaging verification, a built-wheel install matrix on four interpreters, a coverage floor, a suite runtime budget, and a docs site. `AGENTS.md` drops from 257 lines to a five-line pointer, retiring the WA `task_type` regime and its JSON hard-rules block; `.github/copilot-instructions.md` goes from a two-line stub to the full 91-line reviewer brief (#774).
- Add the nine gate workflows the merge path was missing — `pr_checks_lint`, `pr_checks_typing`, `pr_checks_version`, `pr_checks_fail_loud`, `pr_checks_honesty`, `pr_checks_ruleset`, `audit_main_ruleset` — and fold `pr_checks_ruff`, `pr_checks_pyright` and `pr_checks_supply` into them. Refresh the seven self-healing workflows to their upstream form, closing 318 lines of drift that included the API-posted check-run reconciliation whose absence pinned PR #757's merge button red and cost an empty commit to clear.
- Snapshot branch protection as `.github/rulesets/main.json` and put the laws and the required checks into checked bijection: `pr_checks_honesty` fails when a law names a check the ruleset does not require, or the ruleset requires a check no law names. `audit_main_ruleset` re-checks the live ruleset post-merge with a privileged token, including the `bypass_actors` the PR-time gate cannot observe.
- Land `governance.yml` as the contract anchor with this repository's values, plus `ruleset_gate.py`, `privileged_ruleset_audit.py` and the thirteen contract-test modules held back from #775 because they assert surfaces that did not exist yet. The governance suite is 158 tests, all passing.
- Record five upstream gates as deliberately unwired, each named in law 6 with its reason rather than left as silent drift: `check_module_docstrings` and `check_docstrings` (this repository ignores `D100` by choice — one function per file with filename-matching names makes a module docstring a restatement), `check_test_fallbacks` (the pattern it flags is a correct verbose `pytest.raises`, and it mis-flags `try`/`finally` cleanup), `check_test_code_ratio` (a SLOC proxy on a suite already at 93% coverage), and `check_file_size_balance` (pending a configurable bound upstream). Dead-code detection is absent for the same reason: all 17 vulture findings are parameter names in Protocol stubs and sklearn-shaped signatures, so it reports no defect this codebase has.
- Resolve every pinned action to its exact release tag, verified against the live tag refs with annotated tags dereferenced: `actions/checkout` v3.6.0, `actions/setup-python` v4.9.1, `actions/upload-artifact` v4.6.2, `actions/download-artifact` v4.3.0. Repin `py-cov-action/python-coverage-comment-action` from a SHA that was no published tag — whatever `v3` pointed at when pinned — to the v3.41 release head.
- Put the enforcement surfaces under code-owner review: `.github/CODEOWNERS` gains `governance.yml`, `pyproject.toml` and `requirements/`, which now carry the ruff policy, the tool pins and the gate budgets.
- Tighten the `dev` extra's ruff declaration from `>=0.8,<1` to `>=0.15.21,<0.15.22` so a local `pip install -e ".[dev]"` resolves the version the hash-locked CI set installs. The loose range is how the local and CI ruff drifted apart in the first place.

## [5.10.1] - 2026-09-11

- Restore the `pr_checks_ruleset` gate, red on every branch since 2026-08-29 before the gate ran: the workflow created a fresh venv whose bundled pip 23.0.1 treated the `cyclonedx-python-lib[validation]` extra pulled by `cyclonedx-bom==7.3.0` as unpinned under `--require-hashes` and resolved past the locked 11.11.0. It now installs and runs the contract tests with the runner's interpreter, as the lint, typing, honesty, and packaging gates already do.
- Restore the `PR Checks Docs Site` gate, red on every branch over the same period on 34 npm advisories: raise the `brace-expansion` override to 5.0.9 (5.0.8 sits inside the new advisory range and drove `minimatch` and `serve-handler`), move `js-yaml` to 4.3.2 and 3.15.2, pin `qs` to 6.16.0 under `express`, and take the in-range fixes for the rest, which carries Docusaurus to 3.10.2. Track the two `image-size` advisories (GHSA-w3rx-r6r6-pgpr, GHSA-5p2g-fcmc-qvqq) in `docs-site/scripts/audit-security.mjs` with the date and the release that retires them: every published `image-size` is in range and the newest Docusaurus MDX loader requires it, so no bump can clear them.
- Amend law 10 to say what the gate enforces — no untracked advisory — and to define a tracked advisory as a dated exception with a retirement condition, so the constitution and the audit script agree.

## [5.10.2] - 2026-09-11

- Price the long-flat entry at the signal bar's close. `long_flat_strategy` now computes one close-to-close return per held bar, `close_t / close_{t-1} - 1`, so the entry fill is the close of the signal bar: the price Nexus acts on and the Praxis replay venue fills at. The separate `price_change / open` entry return is removed, and an execution row whose prior close is missing or zero (the first row under `execution_lag_bars=0`, or the row after a price gap) is non-tradable. Every historical ledger value is re-priced; the shift per entry is `(close_{t+1} / open_{t+1}) × (open_{t+1} - close_t) / close_t`, the gap between the next bar's open and the signal bar's close, a few tenths of a basis point per trade on liquid hourly bars. The strategy signature, `backtest_snapshot` and its validation, the 20-column ledger, the fee and slippage multipliers, `notional_rate`, and `execution_lag_bars` are unchanged (#805).
- State the signal-bar close fill in `docs/Backtest.md` Table 2 and mark `execution_lag_bars=0` as a research diagnostic that prices the entry at the previous close, before the signal exists.
- Re-derive the `dollar_bar_crash_reversal` reference-candidate figures in `docs/Built-In-SFDs.md` from a rerun of the bundled template under the new fill: the executed-trade counts are unchanged at 129, 13, and 14, and the mean net PnL per executed trade moves from 75.7, 116.1, and 127.1 bps to 76.0, 115.7, and 127.4 bps.

## [5.10.3] - 2026-09-16

- Charge fill fees on notional instead of as return multipliers. `long_flat_strategy` pays `fee_bps` of the entry notional from cash at entry and `fee_bps` of the exit proceeds at exit, the way the Praxis replay and paper venues book the taker fee, while slippage stays a fill-price adjustment. Within a trade, equity is the position minus the entry fee and each bar's net return is the equity return, so the entry fee does not compound with the position. A trade with gross return `g` now nets `(1 + g)(1 − fee)(1 − slip) / (1 + slip) − fee − 1`, which is `g − fee × (2 + g)` at zero slippage, the deployed arithmetic, where the multipliers gave `(1 + g)(1 − fee)² (1 − slip) / (1 + slip) − 1`. Every historical ledger value is re-priced: the per-trade shift is exactly `fee × ((1 + g)(1 − fee)(1 − slip) / (1 + slip) − 1)`, about `fee × (g − fee − 2 × slip)`, so at the default 5 bps costs a trade moves by `0.0005 × g` less 0.0075 bps, inside the `0.0175 bps + 0.001 × |g|` the PRD states, and `cost_bps` on a held bar that is neither the entry nor the exit is no longer exactly zero but the small gap between the position's return and the equity return. The per-segment growth is accumulated in log space, so a window with millions of entries keeps every per-bar net within `1e-13` of its definition, where a running product drifts by up to `8e-3` once it reaches the subnormal range. The strategy signature, `backtest_snapshot` and its validation, the 20-column ledger, `notional_rate`, and `execution_lag_bars` are unchanged (#812).
- State the fee-on-notional contract in `docs/Backtest.md` Table 2 and "Economic inputs".
- Re-derive the `dollar_bar_crash_reversal` reference-candidate figures in `docs/Built-In-SFDs.md` from a rerun of the bundled template under fees on notional: the executed-trade counts are unchanged at 129, 13, and 14, and the mean net PnL per executed trade moves from 76.0, 115.7, and 127.4 bps to 76.1, 115.9, and 127.5 bps.
- Renumber the 6.0.0 and 7.0.0 releases as 5.10.2 and 5.10.3 and drop their "Breaking" labels. Neither the signal-bar close fill (#805) nor the fees on notional (#812) touched a public signature, module, manifest key, or CLI surface; each re-prices ledger values inside one component, which is a patch, not a major. The `v6.0.0` and `v7.0.0` tags, GitHub releases, and PyPI uploads are withdrawn so that `pip install vaquum-limen` resolves 5.10.3 (#814).
- Require `[major-release: <reason>]` on its own line of the PR body for any major version bump, and accept a version below main's only with `[version-rewind: <reason>]`: `governance/version_gate.py` reads the PR body through the new `--pr-body-file`, `pr_checks_version.yml` passes it, `pr_checks_ruleset.yml` runs the gate's tests, and law 5 states both markers with the definition of a major release, a change to the public API (#814; upstream Vaquum/new-repository-template#211).

## [5.11.0] - 2026-09-22

- Add sklearn-backed `RidgeRegressor` and `ridge_regressor` SFD with a YAML template, standard regression and directional metrics, and Trainer/Sensor reconstruction coverage.

## [5.11.1] - 2026-10-04

- Update docs-site brace-expansion, fast-uri, http-cache-semantics, and image-size to patched releases; retire image-size exceptions and track the unpatched braces advisory with a dated retirement condition.

## [5.11.2] - 2026-10-05

- Use recorded market windows in end-to-end and template-profiler proofs; reject HTTP reads so dataset downloads cannot consume their runtime budget.

## [5.12.0] - 2026-10-05

- Add independently tunable manifest take-profit and stop-loss barriers to snapshot strategy evaluation.
- Apply each round's declared fees, slippage and sizing in supported post-run replay, including disabled barriers.

## [5.13.0] - 2026-10-08

- Add signed exposure with post-cost signal-change sizing, persistent episodes, elapsed exits, recorded execution clocks, tunable funding adapters and frozen round ledgers.

## [5.14.0] - 2026-10-08

- Add private simulated-trade outcomes and tunable direction/sizing components with causal conditional fitting and signed inference contracts.

## [5.14.1] - 2026-10-09

- Prevent overlap and lost rows in `split_random(seed=None)` while preserving explicit-seed membership and cumulative partition lengths (#861; #693 A1301–A1304).
- Rerun evaluations that used this helper without a seed; their partitions may share observations.

## [5.14.4] - 2026-10-09

- Resolve searched null holding, timer and price-gap controls as disabled within configured event execution, matching literal None and YAML validation (#867; #860); reject required null trade numbers at the finite-number resolver.

## [5.15.0] - 2026-10-09

- Enumerate the declared parameter prefix on standard UEL runs with random_search=False instead of drawing a random subset (#470); retain legacy seeded sampling by default and expose compatible ParamSpace(sample=False) construction.

## [5.15.1] - 2026-10-09

- Reject negative momentum periods and Ichimoku displacement that expose future prices; preserve zero, positive and default settings (#863).
- Rerun evaluations that passed a negative momentum period or Ichimoku displacement; their features read future prices.

## [5.15.2] - 2026-10-09

- Read explicit HistoricalData kline_size intervals in event preparation, sensor timing and bound Python execution sources; prefer non-null kline_size and retain legacy klines_size when it is absent or null (#865; #859).

## [5.15.3] - 2026-10-09

- Reject zero training ratios in manifest split overrides while retaining caller-owned all-data training and existing invalid-input errors (#693 A1324–A1326).

## [5.15.4] - 2026-10-09

- Preserve computed precision in all snapshot backtest ledger columns so sparse returns, costs, and inventory remain distinguishable and rank by their actual values.

## [5.15.6] - 2026-10-09

- Reject non-positive, boolean and non-integer random_slice row counts before selecting experiment data; preserve positive integer sampling (#632 S028; #693 A1296–A1300).

## [5.15.8] - 2026-10-09

- Enforce declared required bar columns under optimized Python; retain the existing AssertionError and message when bar formation omits a required column (#693 A1052–A1053).

## [5.16.0] - 2026-10-09

- Add opt-in test-window snapshot execution recording with consistent resume settings.

## [5.17.0] - 2026-10-09

- Add opt-in test probabilities, applied thresholds and actual boosting iteration counts.

## [5.17.2] - 2026-10-09

- Retain accepted ML YAML data-source parameter overrides in the compiled manifest instead of discarding the returned clone (#632). Apply these previously ignored overrides when recompiling saved experiment YAML as well.

## [5.17.3] - 2026-10-09

- Clarify post-formation column checks and datetime error precedence in required-bar-column documentation (#888; #882).

## [5.17.4] - 2026-10-09

- Record each ablation round’s actual dropped features as JSON text in CSV, in-memory logs and parquet, including zero-drop and failed rounds (#871); retain that column through post-processing and new-format resumes.
- Reject pre-fix ablation CSV resumes or appends missing the column before rewriting artifacts; start a new experiment directory or results file. Decode the result field with `json.loads` for exact feature membership.

## [5.17.5] - 2026-10-09

- Bind YAML and native unbound HistoricalData trade execution sources after resolving round parameters.

## [5.18.0] - 2026-10-09

- Add a shared validation-return objective for binary threshold calibration, pruning and reconstruction.

## [5.19.0] - 2026-10-10

- Add a pure positional walk-forward splitter with label-horizon purging, post-test embargo and anchored or fixed-span training windows.

## [5.20.0] - 2026-10-10

### Added

- Record unscaled test-row market returns beside snapshot execution under `record_execution`, preserving legacy resume and execution replay.

## [5.21.0] - 2026-10-10

- Run manifest-backed sweeps across purged walk-forward folds with fresh fitting and validation in each fold; retain fold metrics and per-trial net-return tracks (#739).

## [5.22.0] - 2026-10-10

- Report walk-forward sweep selection with deflated Sharpe probability, CSCV backtest-overfitting probability and optional acceptance thresholds (#740).

## [5.23.0] - 2026-10-11

- Summarise recorded convergence warnings by observed round and parameter value at UEL run conclusion; persist the report when an experiment directory is configured (#211).

## [5.23.1] - 2026-10-11

- Pin frozen parity captures to fresh workers with fixed numerical threads and CPU dispatch.

- Add opt-in `uel.factorize` for deterministic snapshot grid research; reuse signal preparation and prediction while preserving per-round economics, metrics and artifacts (#909).

## [5.24.0] - 2026-10-11

- Bind explicitly selected rounds from several experiment directories into one inference-only Cohort; preserve per-source reconstruction, qualified member identities and equal member weights (#906).
- Reject mismatched participating prediction timestamps in both Cohort constructors while preserving compatible legacy identities and predictions.

## [5.24.1] - 2026-10-12

- Present CLI/YAML and Python/MSQ as the primary experiment routes in the root README and guides; share one built-in-strategy Python example and retain legacy execution in compatibility reference.

## [5.25.0] - 2026-10-12

- Run compiled CPU classification rounds in isolated spawned workers within one MSQ experiment; preserve ordered artifacts, feedback boundaries and consistent prefix recovery (#905).
- Add YAML/CLI worker selection and unchanged-policy resume; retain serial execution by default and reject unsupported parallel configurations before output creation.

## [5.25.1] - 2026-10-13

- Read aggregate backtest metrics and no-argument confusion metrics from captured experiment rows; preserve explicit row analysis and walk-forward fold outputs (#485).

## [5.25.2] - 2026-10-13

- Reuse deterministic fitted target and RobustScaler state across model variations inside opt-in factorized snapshot grids; preserve fresh preparation for ordinary permutations (#484).

## [5.25.3] - 2026-10-13

- Convert prepared Polars inputs explicitly at logistic-regression, Ridge and built-in sklearn calibration boundaries; preserve feature order, prepared frames and custom calibration inputs (#689).

## [5.25.4] - 2026-10-14

- Preserve original input containers through probability-calibrated logistic regression so recorded isotonic thresholds and decisions retain their prior behavior. Keep explicit arrays for uncalibrated and threshold-only models; document the calibration boundary and add the dated recorded-data regression.

## [5.26.0] - 2026-10-14

- Exclude optional target `source_columns` after transformation in manifest preparation. Validate declarations, reject target-label exclusion and preserve existing direct target output schemas, row alignment and fitted replay.

## [5.26.1] - 2026-10-14

- Reuse fixed execution and funding source observations within each serial UEL invocation; retain per-round loading for parameter-dependent configurations and fresh preparation and model training (#461).

## [5.27.0] - 2026-10-14

- Apply opt-in generic numeric-column shims before scaling and PCA; resolve ordinary MSQ parameters and retain train-fitted fractional-difference state for validation, test and inference (#518). Preserve default preparation and reject unsupported factorized composition.

## [5.28.0] - 2026-10-17

- Expose optional XGBoost regression controls through the stock manifest wrapper, including device, tree method, constraints, and evaluation metric.
- Parameterize the foundational XGBoost research features, forward horizon, groups, scaling and ablation; add a documented sweep entrypoint and real-market regression coverage.

## [5.29.0] - 2026-10-17

- Compress new experiment round artifacts losslessly and share repeated market-return payloads within each result directory.
- Preserve legacy round reads and resume while validating compressed member and market integrity.

## [5.29.1] - 2026-10-17

- Resolve rule-based `persistence_n` and `recency_n` from exact round-parameter references without mutating declarations; validate positive integer windows consistently in YAML, Python and direct predicates before execution (#925).
- Preserve split-local temporal semantics and ordinary/factorized decision parity.

## [5.29.2] - 2026-10-17

- Accelerate Hilbert, MAMA, CCI, candlestick and linear-regression calculations while preserving indicator contracts.

## [5.29.3] - 2026-10-17

- Keep composite price-line calculations in arrays to remove per-line objects and Python event scans.

## [5.29.4] - 2026-10-17

- Reduce scalar dispatch overhead in the remaining candlestick indicators while preserving their existing pattern rules and recurrences.

Preserve NumPy scalar penetration precision; document that scalar floating-point warnings are outside numerical equivalence.

## [5.29.5] - 2026-10-17

- Run the covered CI suite on Python 3.12 with monitoring-based coverage to reduce tracing overhead while retaining all tests, frozen numerical comparisons and runtime limits.

## [5.29.6] - 2026-10-17

- Vectorize homogeneous scalar parameter grids while retaining legacy inference for other inputs; remove the controlled-worker marker race and separate bounded startup from shutdown timing.

## [5.29.7] - 2026-10-17

- Enforce the covered test job’s Python 3.12 exception without changing the support floor; collect the interpreter contract in CI and reject coverage backend fallback.

## [5.29.8] - 2026-10-17

- Accelerate rolling midpoint/price windows and reuse Ultimate Oscillator terms without changing arithmetic order.

## [5.30.0] - 2026-10-17

- Configure persisted round-log predictions, alignment arrays, event ledgers and fold details through one YAML/native recording policy; preserve default payloads, scientific results and canonical walk-forward returns (#942).
- Reject lighter or changed recording policies before resume modifies artifacts; retain exact reconstruction provenance and existing execution/model-output recording defaults.
- Allow omitted fold/alignment evidence with PBO reported unavailable; reject an explicitly selected PBO threshold before creating run artifacts or replacing saved reports, while preserving return tracks and DSR.

## [5.30.1] - 2026-10-17

- Execute SMA updates as an ordered native cumulative scan and reuse identical MAMA calculations in APO, PPO and MACDEXT.

## [5.30.2] - 2026-10-17

- Reject coverage command, probe and collection regressions; execute supported and unsupported backend proofs in the covered test job.

## [5.31.0] - 2026-10-18

- Add seeded finite shuffled grid traversal to deterministic factorized runs, with versioned resume and bounded LRU reuse.
- Preserve terminal strict failures across mixed result batches and cold-cache recovery.

## [5.31.1] - 2026-10-18

- Share retained prediction and probability arrays within new compact run artifacts while preserving complete logical round evidence, legacy recordings and existing resume validation.

## [5.31.2] - 2026-10-18

- Omit predictions, row timestamp arrays, contract signal rows, trade ledgers and fold details from new run logs by default; retain explicit recording opt-ins and legacy full-log resume.

## [5.32.0] - 2026-10-18

- Add advisory Random Forest parameter importance from recorded round rows, with grouped held-out evaluation and reproducible permutation dispersion.

## [5.32.1] - 2026-10-18

- Preserve computed precision in metrics, historical aggregates, weighted features, cohort percentages and execution timings.
- Remove arbitrary decimal resolution from deterministic sampling and fractional differentiation searches; version sampling checkpoints and reject ambiguous older selection rules. Reserve rounding for presentation and discrete execution units.

## [5.33.0] - 2026-10-18

- Add seeded, scrambled Sobol candidate sampling through YAML and MSQ, with versioned deterministic resume and bounded duplicate handling.

## [5.34.0] - 2026-10-18

- Add a native common-strategy SFD and YAML template covering eight causal long/flat baselines with explicit stateful exits.
- Add recorded-data backtester comparisons with per-bar equity and fill parity, isolated framework environments, cold and warm timings, and reproducible artifacts.

## [5.34.1] - 2026-10-18

- Reduce repeated backtest computation while preserving equal-input outputs through ten decimal places.

## [5.34.2] - 2026-10-19

- Bind frozen backtest benchmark provenance to its measured source digests and revisions so unrelated package changes preserve historical evidence validation.

## [5.34.3] - 2026-10-19

- Require explicit directional interpretation for nonbinary predictions in the internal legacy snapshot helper; require upstream probability thresholding.

## [5.35.0] - 2026-10-19

- Add a family acceptance report over comparable recorded walk-forward trials, with provenance, repeat accounting and conditional DSR/PBO assessments.

## [5.35.1] - 2026-10-19

- Preserve unproven family alternatives, refuse partial DSR and unsupported snapshot PBO, and expose retained evidence and terminal coverage without changing source artifacts.

## [5.35.2] - 2026-10-19

- Reject Cohort sources carrying the persisted walk-forward declaration before ID validation, and include the inner `Cohort` prefix in qualified-source errors.

## [5.36.0] - 2026-10-19

- Add bounded acceptance PBO block configuration with persisted counts, conflict checks and nominal partition resolution.

## [5.37.0] - 2026-10-19

- Add project final-window reservations, native research exclusion and recorded experiment, refit and replay provenance.

## [5.38.0] - 2026-10-19

- Add explicit Python fitted-state Sensor construction with caller inference and output mapping, temporal guards and recorded-data proof.
- Reject Python-origin Sensors at native Cohort admission; retain caller-owned aggregation and compiled reconstruction guarantees.

## [5.39.0] - 2026-10-19

- Add explicit frozen fitted-selection assessment on reserved final observations with durable exposure attempts, causal member predictions, declared snapshot economics and verified retained evidence.

## [5.39.1] - 2026-10-19

- Require complete Python Research, Compiled Research or dual-interface capability contracts in planning, PR admission and semantic review.
- Permit finished slices to leave incomplete parents open with explicit remaining work; validate parent contracts and proof before PR-driven closure.
- Validate candidate-head proof references as data, recheck child PRs after parent edits, and run gate regressions in required CI.
- Require commit-message closing references in the validated PR body and recognize optional-colon issue closures.

## [5.40.0] - 2026-10-19

- Add `Sensor.from_model` with fitted-model defaults and optional preparation, prediction and mapping hooks.
- Add `Cohort.from_python` for live selected Sensors with mean, binary vote or custom aggregation, explicit output compatibility and preserved guards/availability.
- Reuse evaluated fitted models in the recorded Python workflow without refitting.

## [5.40.1] - 2026-10-19

- Explain Python Research and Compiled Research as the two interfaces to one engine, with distinct ownership and safety guarantees.
- Show a caller-owned Python experiment through native Sensor construction, concise Cohort composition and an expandable CLI manifest.
- Describe shared safeguards, ecosystem roles and inspectable package provenance.

## [5.41.0] - 2026-10-19

- Add research-only causal per-entry TP/SL distance columns, private volatility preparation and first-fill episode binding.

## [5.42.0] - 2026-10-19

- Add validated reconstruction of explicitly selected recorded walk-forward folds as native Sensors, with source and partition witnesses, copied provenance and campaign timestamp guards.

## [5.42.1] - 2026-10-19

- Reuse each funded outcome candidate plan for its paired long/short labels and avoid unused ledger state frames and aggregate metrics while preserving complete funding execution.

## [5.43.0] - 2026-10-19

- Add explicit recorded-fold Cohort selection, artifact-bound membership and compatible ordinary/fold binary aggregation with campaign guards.

## [5.43.1] - 2026-10-19

- Share checked frozen source snapshots during spawned-worker startup while preserving independent frames, native thread limits and recovery semantics.

## [5.44.0] - 2026-10-19

- Add research batch meta allocation trained on causal primary-opportunity outcomes with per-opportunity exposure and declared stop-risk caps.
- Preserve recorded hour-end bar availability and aligned missing intervals through explicit source timestamp metadata.

## [5.44.1] - 2026-10-19

- Fit automatic fractional shims within each chronological direction/sizing prefix and align feature-valid supervision by source row identity.

## [5.44.2] - 2026-10-19

- Define Limen's executable research book contract: two comprehensive tested projects, exact source/output bindings, merged-source and current-validation evidence, the owned reader, and complete reference/developer coverage.
- Align the documentation task router with Python Research and Compiled Research while retaining the current production renderer and its recorded deployment defects.

## [5.44.3] - 2026-10-19

- Make quantile-line end features prefix-causal while preserving retrospective active counts.

## [5.44.4] - 2026-10-19

- Default the test-only Polars pool to one thread before import while preserving explicit overrides and every existing proof and budget.
- Cache repeated test YAML setup by exact content with independent deep copies; retain all existing configurations and assertions.

## [5.45.0] - 2026-10-19

- Add immutable recorded-fill price-cost calibration with explicit evidence limits and preserved account fees.

## [5.45.1] - 2026-10-19

- Reject non-finite fractional-difference parameters and recurrence weights while preserving finite calculations.

## [5.45.2] - 2026-10-20

Infer nullable allocation opportunity fields across all observed labels so late censored opportunities retain their text reason after the first 100 rows; preserve strict conversion and causal supervision.

## [5.45.3] - 2026-10-20

- Add the owned research reader, executable Python and Compiled projects, and source-bound documentation proof while retaining the current production renderer.

## [5.45.4] - 2026-10-20

- Run complete pytest collection in two file-grouped workers by default while preserving explicit caller arguments.
- Merge measured worker coverage into the existing outer proof, retain process and execution receipts, and reject incomplete case accounting.
- Isolate shared test diagnostic and holdout CSV output paths while retaining the original tests, fixtures and proof limits.

## [5.45.5] - 2026-10-20

- Route Ridge Cohorts through existing zero-threshold majority voting; Ridge cohort IDs change because the aggregation mode is part of their identity.

## [5.45.6] - 2026-10-20

- Reject stored manifest lineage or canonical-content mismatches before URI resolution and existing-file reuse; preserve valid reuse and index repair.

## [5.45.7] - 2026-10-20

- Admit compatible fitted-scaler matrices to full-SVD PCA and diagnose finalized nonfinite inputs while preserving training ownership and frozen inference.

## [5.45.8] - 2026-10-20

- Develop the research book around both recorded projects, explicit chapter routes and released-package publication.
- Bind documentation publication to the successful package run, immutable public artifacts and an anonymously verified inactive Worker version; retain and verify the previous deployment on activation failure.
- Replace the Docusaurus build and dependencies with the sole evidence-consuming research reader; retain the deployed predecessor through first-release cutover.
- Record and verify retained and deliberately retired prelaunch routes, published README/package links and their current reading destinations.
- Reduce repeated Markdown parser starts and immutable Git-history queries while retaining current source, provenance and execution checks.
- Retain every npm audit response and bound retries for temporary registry gateway failures; preserve fatal advisory, authentication and malformed-report handling.
- Reject package supersession at the activation boundary and restore the predecessor when a release changes during deployment or production verification.

## [5.45.9] - 2026-10-20

- Allow Worker deployments to propagate before verifying released documentation or rollback; recheck the active version and retain exact public proof.

## [5.45.10] - 2026-10-20

- Admit fixed-threshold binary evaluation targets over OHLC columns with horizon one to final holdout assessment; pin the shift in the frozen spec and validate binary labels with per-row availability.

## [5.45.12] - 2026-10-20

- Reject null, nonnumeric, boolean and nonfinite compiled Sensor prediction values; preserve valid numeric scores and native Python inference.

## [5.45.13] - 2026-10-20

- Reject YAML resolver traversal outside allowed namespaces and introspective dunder attributes while preserving supported symbols.

## [5.45.15] - 2026-10-20

- Report post-experiment confusion only for binary classification; record explicit unavailability for exposure, continuous, and unclassifiable outputs while preserving backtests, correlation, and the convergence report.

## [5.45.16] - 2026-10-21

- Preserve the mainline provenance boundary when qualifying original PR heads after merge; allow the reviewed checker to inspect an explicit retained checkout.
- Use one reviewed provenance dependency for retained source acquisition, original book tests and reader evidence validation; retain separate checker identities and unchanged product sources.
- Keep restored pre-PR source bytes candidate when they differ from ordinary merged ancestry, preserving the original evidence guard.
- Record raised checker failures with their actual exit codes; reuse captured original-head source metadata in bounded regression setup while retaining every assertion.
- Run retained-checker regressions before research proof in the same required documentation job, preserving test coverage, source checks and existing proof time limits.
- Include checker regressions in source distributions and update markdown-it to 14.3.3 for GHSA-vfgh-jcmw-g37q.

## [5.45.17] - 2026-10-21

- Admit local CSV sources with declared parser options to protected holdout research; forward has_header, require numeric OHLC and parseable UTC datetimes, and admit bound subclasses only when HistoricalData itself defines the store.

## [5.45.18] - 2026-10-21

- Preserve active merge-readiness runs when review and check-suite events arrive; backport the upstream scheduling correction and contract guard.
- Enforce the shared per-PR readiness lane and reject event-specific lane mutations; backport the merged upstream regression guard.
- Clarify that the readiness comment reports ruleset checks while separate classic protection can still block a merge.

## [5.45.19] - 2026-10-21

- Hold Compiled profiling admission through loading, evaluation and cleanup so first reservations cannot race real model fitting. Preserve active-reservation refusal and ordinary profiling results.

## [5.45.20] - 2026-10-21

- Restore compatible callable Manifest sources and override diagnostics while preserving native stateful and holdout admission behavior.

## [5.45.21] - 2026-10-21

- Retain sanitized publication HTTP failure evidence for activation and rollback, including partial response bodies, without changing release verification or recovery ordering.

## [5.45.22] - 2026-10-21

- Batch candidate documentation source comparisons while preserving merged-source rejection and fatal Git errors.

## [5.45.23] - 2026-10-21

- Retain selected rule configuration and ordered predicate inputs in the native binary model without live fitting or probability output.

## [5.45.24] - 2026-10-21

- Stop automatic Copilot code review on every push; reviews remain available on request.
- Sync the ruleset snapshot and pinned live fixtures with the disabled push-review setting.

## [5.45.25] - 2026-10-21

- Retire the slice delivery regime: remove the slice template, slice gate and workflows, and the interface-contract system; add the `pr_checks_prd` gate so every PR closes one open issue and `feat` PRs close a PRD.

## [5.45.26] - 2026-10-21

- Repair and collect the supply-chain contract test, add a Task issue template for non-feature work, and document the legacy branch-protection mirror.

## [5.45.27] - 2026-10-21

- Allow merging without rebasing onto latest main; retain conflict blocking, review dismissal, and all required checks.
- Sync the ruleset snapshot and pinned live fixtures with the relaxed status check policy.

## [5.45.29] - 2026-10-21

- Preserve native LightGBM `best_iteration` across owned holdout copies instead of refusing it.
- Bind `LogRegScaler` to the scaling rules it was fitted with, so frozen holdout state covers them and later rule changes cannot alter a frozen assessment.

## [5.46.0] - 2026-10-21

- Assess frozen event execution contracts in final holdout: admit pinned single-Sensor binary cash_spot/linear_perpetual economics from protected research through classified freeze, single event execution and versioned read-back; scenario reports stay schema-1 byte-identical.
- Raise the suite runtime ceiling to 260s for measured suite growth (main observed up to 238s).

## [5.46.1] - 2026-10-22

- Reject mapping-valued YAML keys before constructing them; return located parse errors for both retained fuzz timeout units while preserving ordinary manifest parsing.
- Preserve malformed-tag diagnostics and report mapping-key locations through tagged outer mappings.
- Keep Compiled Research entirely in YAML and CLI across the research book and reference corpus.
- Cut releases by manual dispatch instead of per push, and leave version surfaces to release time.
- Require only applicable resume evidence when recording and recovering experiments.
- Admit compatible CPU architectures to parallel experiment rounds.
- Reject missing fractional-difference columns explicitly.
- Prioritize explicit scaler rule overrides over base rules in `build_rules`.
- Propagate log preparation failures instead of retrying with default parameters.
- Allow callable SFD parameter values when no checkpoint persistence is configured.
- Preserve `market_regime` SMA alias bindings across equal, swapped, and overlapping periods.
- Reject nonfinite replay metric changes before Sensor construction in Trainer.
- Preserve lazy stochastic indicator execution during preparation.

## [5.46.2] - 2026-10-23

- Complete the research book, its canonical Python and YAML/CLI projects, callable/configuration references and responsive reader.
- Preserve exact example bindings, independent recorded-data assertions and changing-source PR provenance through released-wheel publication.
- Record isolated feedback-source errors without discarding the audit trail.
- Exclude evaluation-only targets from live rule preparation.
- Reject occupied CLI result directories before copying the submitted YAML.
- Require native date-window ends on their source bar grid.
- Preserve numeric metrics, parameter types and active filters across checkpoint recovery; reject unrestorable filters.
- Export configured Parquet results after a successful CLI resume.
- Admit valid representable frozen PBO partition counts.

## [6.0.0] - 2026-10-29

- Change public UEL and Log analysis tables from pandas to Polars, replace correlation MultiIndex levels with explicit columns, and remove pandas from runtime dependencies. Migrate table consumers with the Log reference guidance.
- Add RBF SVM, Gaussian HMM, LSTM, CNN, entropy/VaR, residual, feature-linked, pseudo-label, and weight-linked architectures with native SFDs, templates, recorded-input proofs, and model-specific inference contracts.
- Add fixed Bayesian reliability voting for compatible Python Sensors using observed correctness evidence and explicit outcome availability.
- Add a stateful seven-label market-regime classifier with batch/stream parity, independent series state, prior-only ranks, audit fields, and validated JSON snapshots.
- Add trusted full-object UEL snapshots, restricted budgeted serial candidate-error recording, complete perturbation primitives, and correlation/held-out-forest reducer analysis.
- Add explicit short/flat snapshot accounting, multiclass/multilabel interpretation, and independent binary exit conditions with retained execution and reconstruction contracts.
- Expand supported TabPFN controls and preserve separately executed pinned-checkpoint evidence for the optional backend.
- Validate indicator/feature parameters, YAML structure and callable binding, consumed search axes, ordered domain identities, declared date windows, output containment, and immutable manifest lineage before execution.
- Preserve protected source populations and genuine operation lineage across resume, factorization, native workers, walk-forward, fitted preparation, Trainer reconstruction, and final-assessment readback.
- Expand the research book to 19 sequential chapters covering features, targets, models, rules, linked learning, robustness, and research evidence. Develop the existing chapters, workflow compatibility matrix, contributor guide, and current capability references in the approved voice.
- Execute caller-owned residual learning, captured fitted-state restoration, and adaptive trade-point examples alongside the canonical Python and YAML/CLI research projects, with pinned recorded inputs and independent assertions.

## [6.0.1] - 2026-10-29

- Publish the reviewed package, research book, and README changes prepared for 6.0.0 under an unused version after PyPI rejects the previously withdrawn 6.0.0 filename. Preserve the failed release and immutable source tags.
- Align package, citation, editor schema, templates, and public YAML metadata to 6.0.1, and refresh the separately executed real TabPFN wheel observation.
- Record the known withdrawn 6.0.0 and 7.0.0 filenames in the release policy.

## [6.1.0] - 2026-12-25

- Add `limen.backtest.account_execution`: trade several instruments from one balance counted in one currency, size every order from the equity left after the costs of the whole set, net the legs held against another contract, convert open profit at recorded prices, and enforce gross and margin limits. Return one equity path and one ledger per instrument whose profits add up to the change in shared equity.
- Add resting limit orders to `trade_execution` through `TradeInputs.orders`: fill at the limit only when a recorded bar trades through it, charge the declared `maker_fee_bps`, cap the filled share of a bar's volume with `max_volume_share`, and close the filled quantity at a declared time.
- Keep the holding when a target equals the exposure already held, instead of raising an error or trading one quantity step.
- Add `limen.features.filang_pattern` behind the optional `filang` extra: answer a Filang question at every bar close, pick one of its choices with `candidate`, answer NYSE session questions from the pinned `vaquum/market_calendar`, and install the definitions a question calls. Refuse OHLC prices that need more than two decimals, and record the installed Filang version in run metadata and frozen holdouts.
- Animate the documentation reader's search and reference panels, respect reduced motion, and return focus to the search button after closing.
- Move the repository laws to `.github/REPOSITORY-LAW.md`, remove the Dependabot configuration, and patch the `ws` and `semver` releases used by the documentation deployment.
- Align package, citation, editor schema, templates, and public YAML metadata to 6.1.0, and refresh the separately executed real TabPFN wheel observation.

## [6.2.0] - 2026-12-25

- Add resting orders to `limen.backtest.account_execution`: bids and offers under many instruments fill from one shared balance, the nearest to the open of its bar first. Check the margin of all positions and legs, `max_gross` and `max_exposure` at every fill, and refuse an order that the account cannot carry instead of stopping the run. Give positions from orders their legs, conversions, funding and delistings, and return the state of every order, with `refused` as a new one.
- Allow spot in a shared account to be sold when losses elsewhere have used up its cash.
- Document bids that share one balance with an executed example, the sequence of a moment, and what venues hold back for resting orders.
- Align package, citation, editor schema, templates, and public YAML metadata to 6.2.0, and refresh the separately executed real TabPFN wheel observation.
