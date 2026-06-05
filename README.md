# EUR/USD Multi-Scale Markov-Switching GARCH

A seven-experiment quantitative research pipeline implementing a triple-timescale
AR(1)-MS-GARCH framework with Filardo (1994) time-varying transition probabilities
and a 27-expert Mixture-of-Experts routing architecture for EUR/USD spot FX.

## Repository Structure

```
.
├── data/                    # Data loading and storage
├── src/                     # Core implementations
│   ├── data_preprocessing.py   # Exp 1 – resampling, log-returns, weekend filter
│   ├── feature_engineering.py  # Exp 1 – TVTP drivers, realised vol, bipower variation
│   ├── ms_garch.py             # Exp 2-4 – Numba-JIT Hamilton filter, MS-GARCH MLE
│   ├── garch_benchmark.py      # Exp 5 – GARCH(1,1) fit + Diebold-Mariano test
│   ├── moe_routing.py          # Exp 6 – 27-expert MoE, joint tensor, IC
│   ├── moe.py                  # Public alias for moe_routing
│   ├── diagnostics.py          # Exp 7 – KS tests, ΔAIC, monotonicity checks
│   └── utils.py                # Shared utilities
├── exp/                     # Experiment scripts
│   ├── exp_1_pipeline.py       # Data acquisition & feature engineering
│   ├── exp_2_1d_model.py       # 1D static MS-GARCH
│   ├── exp_3_4h_model.py       # 4H TVTP MS-GARCH + AIC comparison
│   ├── exp_4_1h_model.py       # 1H TVTP MS-GARCH + DM volatility forecast
│   ├── exp_5_dm_test.py        # Diebold-Mariano test (H1)
│   ├── exp_6_moe.py            # 27-expert MoE WFA + IC test (H2)
│   └── exp_7_validation.py     # Supporting hypothesis validation
├── tests/                   # pytest test suite (113 tests)
│   ├── test_preprocessing.py
│   ├── test_ms_garch.py
│   ├── test_moe.py
│   └── test_diagnostics.py
├── results/
│   └── RESULTS.md           # Experiment outcomes and metrics
└── README.md
```

## Experiments

| ID | Title | Key Metric |
|----|-------|-----------|
| exp_1 | Data pipeline & feature engineering | 1H: 68,497 bars, 1D: 3,433 bars |
| exp_2 | 1D Static AR(1)-MS-GARCH | RCM=27.6%, BSS=+0.2132 |
| exp_3 | 4H TVTP MS-GARCH | ΔAIC=+690.7 (TVTP selected) |
| exp_4 | 1H TVTP MS-GARCH | ΔAIC=+499.9, RCM=54.0% |
| exp_5 | GARCH(1,1) benchmark + DM test | DM=+4.7040, p=1.28×10⁻⁶ (H1 ✓) |
| exp_6 | 27-expert MoE routing | IC=+0.0252, p=6.75×10⁻⁵ (H2 ✓) |
| exp_7 | Supporting hypothesis validation | KS p<10⁻³⁰, monotonicity ✓ |

## Installation

```bash
pip install numpy pandas scipy scikit-learn statsmodels arch numba yfinance \
            pandas-datareader quantstats pytest
```

## Running the Pipeline

Run experiments in order (each depends on the previous):

```bash
python exp/exp_1_pipeline.py   # ~2–5 min (data download + feature engineering)
python exp/exp_2_1d_model.py   # ~1 min
python exp/exp_3_4h_model.py   # ~3 min
python exp/exp_4_1h_model.py   # ~10 min (37k bars, Numba JIT)
python exp/exp_5_dm_test.py    # ~1 min
python exp/exp_6_moe.py        # ~15 min (16-quarter WFA)
python exp/exp_7_validation.py # ~1 min
```

## Running Tests

```bash
python -m pytest tests/ -v
```

All 113 tests should pass.

## Key Design Decisions

- **Numba JIT Hamilton filter**: `@numba.njit` acceleration for the
  `hamilton_filter_static` and `hamilton_filter_tvtp` functions; critical for
  the 37,345-bar 1H estimation.
- **Haas (2004) parallel GARCH**: All K=3 variance paths updated simultaneously
  using the state-specific AR(1) residual from each path.
- **Log-sum-exp stabilisation**: Prevents underflow in the Hamilton filter
  prediction/update step.
- **TVTP via Filardo (1994) multinomial logit**: 9 additional γ_ij parameters
  modulate each row of the transition matrix as a function of the lagged
  composite stress driver z_t.
- **27-expert MoE**: Joint probability tensor `π_1D ⊗ π_4H ⊗ π_1H` routes
  predictions; sparse experts fall back to a global RidgeCV.
- **Shannon entropy filter**: Bars with H̃_t > 0.85 suppress predictions to
  avoid trading on uncertain regime assignments.
