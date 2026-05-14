# Stock Reliability Zone Scanner

**Status:** Ongoing academic research project  
**Author:** Yuma Ishimura  
**Purpose:** Research-only stock movement reliability analysis using historical market data and machine learning.

---

## Project Overview

This project studies whether individual stocks show historically reliable future movement zones.

Instead of only asking:

> Will this stock go up?

this project asks:

> For this stock, which future time horizon and return zone has historically shown reliable behavior?

The core prediction unit is:

```text
ticker + horizon + direction + return zone
```

Example candidate zones:

```text
AAEL + 3M + UP_5_PLUS
AESL + 2M + DOWN_10_PLUS
FACT + 3M + UP_0_3
```

---

## Academic Intent

This repository is intended for academic and research use only.

The project studies:

- historical stock behavior patterns,
- future-return zone reliability,
- walk-forward validation,
- recency-weighted model refinement,
- daily prediction update workflows,
- and machine-learning-based candidate filtering.

This project is not intended for automated trading or financial advice.

---

## Important Disclaimer

This repository is for research and educational purposes only.

It does not provide financial advice, investment advice, trading advice, or recommendations to buy, sell, hold, short, or trade securities or options.

The outputs are experimental model predictions and historical reliability statistics. They may be wrong, unstable, or affected by data quality problems, survivorship bias, look-ahead bias, market regime changes, corporate actions, liquidity, model drift, and other risks.

Use this code at your own risk.

---

## Current Research Direction

The project is currently developing a two-stage learning structure.

### 1. General Model

The general model learns broad historical stock behavior from all valid stocks.

It is used to identify stock-zone candidates such as:

```text
ticker + horizon + zone
```

### 2. Refine Stage

The refine stage is planned to run only on a selected candidate pool, not on every stock.

The current design uses a balanced top-100 candidate pool selected from general and baseline reliability results.

The refine stage will use recency-weighted learning with recent windows such as:

```text
last 1 year
last 6 months
last 3 months
last 1 month
last 1 week
last 3 days
yesterday
```

The goal is to adapt broad stock-character learning to more recent timing-sensitive behavior.

---

## Daily Update Plan

The intended daily workflow is:

1. Update market data every morning.
2. Generate today's candidate predictions.
3. Compare yesterday's predictions with realized results.
4. Update reliability statistics.
5. Use the new recent data for future refine or fine-tuning.
6. Save daily reports for research tracking.

Planned daily outputs:

```text
today_predictions.csv
yesterday_results.csv
daily_reliability_report.csv
refine_candidate_pool.csv
```

This daily workflow is still under development.

---

## Current Pipeline Phases

```text
Phase 0   - Environment setup
Phase 1   - Build clean stock universe
Phase 2   - Download historical OHLCV data
Phase 3   - Build historical features
Phase 4   - Build future return labels
Phase 5   - Build zone labels
Phase 6   - Baseline zone reliability
Phase 6.5 - Deduplicated candidate pool
Phase 6.6 - Balanced top-100 refine candidate pool
Phase 7A  - Build ML-ready dataset
Phase 7B  - General model training smoke test
```

---

## Return Horizons

The project uses trading-day approximations:

```text
1M = 21 trading days
2M = 42 trading days
3M = 63 trading days
4M = 84 trading days
5M = 105 trading days
6M = 126 trading days
7M = 147 trading days
8M = 168 trading days
```

---

## Return Zones

Example zones:

```text
UP_0_3        = future return between 0% and +3%
DOWN_0_3      = future return between -3% and 0%

UP_5_PLUS     = future return >= +5%
UP_10_PLUS    = future return >= +10%
UP_15_PLUS    = future return >= +15%
UP_20_PLUS    = future return >= +20%

DOWN_5_PLUS   = future return <= -5%
DOWN_10_PLUS  = future return <= -10%
DOWN_15_PLUS  = future return <= -15%
DOWN_20_PLUS  = future return <= -20%
```

---

## Refine Candidate Pool

The project does not refine all stocks.

The planned flow is:

```text
All stocks
  -> general/baseline reliability screening
  -> top candidate pool
  -> balanced top-100 refine pool
  -> recency-weighted refine stage
```

The balanced pool is designed to avoid training only on one type of candidate, such as only DOWN-heavy candidates.

---

## Repository Data Policy

Large generated files are intentionally excluded from GitHub.

Not included:

```text
raw stock data
processed parquet datasets
trained models
prediction output files
logs
checkpoints
CCAST-specific temporary files
API keys or credentials
```

Only source code, configuration templates, documentation, and small examples should be committed.

---

## Reproducibility

The local research environment uses a Python virtual environment named:

```text
stock_option
```

Basic setup:

```bash
python3 -m venv stock_option
source stock_option/bin/activate
pip install -r requirements.txt
```

Then run the project phases sequentially.

---

## Project Status

This project is ongoing.

Current focus:

- improving memory-safe data processing,
- validating baseline reliability,
- training general zone-prediction models,
- building a recency-weighted refine stage,
- and preparing a daily update/research reporting workflow.

Future goal:

- develop a paper-style research report if results are strong enough.
