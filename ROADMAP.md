# Roadmap

## Current Status

The project is ongoing.

Completed or partially completed:

- Phase 0: environment setup
- Phase 1: stock universe construction
- Phase 2: historical OHLCV download
- Phase 3: historical feature generation
- Phase 4: future return labels
- Phase 5: return-zone labels
- Phase 6: baseline zone reliability
- Phase 6.5: deduplicated candidate pool
- Phase 6.6: balanced top-100 refine pool
- Phase 7A: ML-ready dataset construction

## Near-Term Work

### Phase 7B

Train general zone-prediction models on all valid stocks.

Initial smoke-test targets:

```text
label_3m_UP_0_3
label_3m_DOWN_0_3
label_3m_UP_10_PLUS
label_3m_DOWN_10_PLUS
```

### Phase 8

Use general model predictions to improve candidate-zone ranking.

### Phase 9

Run recency-weighted refine training only on the balanced top-100 candidate pool.

### Phase 10

Build daily update workflow:

1. Update latest OHLCV data.
2. Generate today's predictions.
3. Evaluate yesterday's predictions.
4. Update reliability logs.
5. Prepare the next refine dataset.

## Long-Term Goal

If results are strong and validated carefully, prepare a paper-style research report on:

- stock-zone reliability modeling,
- recency-weighted refinement,
- candidate-pool selection,
- and daily prediction updating.
