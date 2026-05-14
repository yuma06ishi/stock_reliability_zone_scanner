# Project Status

This project is currently ongoing.

## Completed Local Milestones

- Environment setup with `stock_option`
- Clean NASDAQ universe construction
- Historical OHLCV download
- Historical feature construction
- Future return labels for 1M to 8M horizons
- Zone labels
- Baseline reliability analysis
- Deduplicated candidate pool
- Balanced top-100 refine candidate pool
- Low-memory ML dataset construction

## Current Local Dataset Snapshot

A recent local checkpoint contained:

```text
Rows    : 2,924,159
Tickers : 1,529
Features: 71
Targets : 80
```

Large datasets are not included in this repository.

## Current Next Step

Phase 7B: smoke training of general zone-prediction models.

Initial targets:

```text
label_3m_UP_0_3
label_3m_DOWN_0_3
label_3m_UP_10_PLUS
label_3m_DOWN_10_PLUS
```

## Planned Daily Workflow

Every morning:

1. Update price data.
2. Generate today's predictions.
3. Evaluate yesterday's predictions.
4. Update reliability records.
5. Prepare data for recency-weighted refine training.

This workflow is under active development.
