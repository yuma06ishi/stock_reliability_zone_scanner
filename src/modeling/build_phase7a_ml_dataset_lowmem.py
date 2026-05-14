#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def parquet_columns(path: Path) -> list[str]:
    return pq.ParquetFile(path).schema.names


def select_feature_columns(cols: list[str], cfg: dict) -> list[str]:
    prefixes = cfg["feature_patterns"]["include_prefixes"]
    exact = set(cfg["feature_patterns"]["include_exact"])

    out = []

    for c in cols:
        if c in exact or any(c.startswith(p) for p in prefixes):
            if not c.startswith("future_") and not c.startswith("label_"):
                out.append(c)

    bad = {"date", "ticker", "yf_ticker", "current_close"}
    out = [c for c in out if c not in bad]

    return sorted(set(out))


def select_target_columns(cols: list[str], cfg: dict) -> list[str]:
    out = []

    for h in cfg["horizons"]:
        for z in cfg["target_zones"]:
            c = f"label_{h}_{z}"
            if c in cols:
                out.append(c)

    return out


def write_list(path: Path, items: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(items) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase7a_ml_dataset_config.yaml")
    ap.add_argument("--limit-tickers", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config))

    features_combined_path = Path(cfg["input"]["features"])
    labels_path = Path(cfg["input"]["zone_labels"])
    feature_manifest_path = Path(cfg["input"]["feature_manifest"])

    out_path = Path(cfg["output"]["ml_dataset"])
    feature_list_path = Path(cfg["output"]["feature_list"])
    target_list_path = Path(cfg["output"]["target_list"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and args.force:
        out_path.unlink()

    if out_path.exists() and not args.force:
        raise RuntimeError(f"{out_path} exists. Use --force.")

    feature_all_cols = parquet_columns(features_combined_path)
    label_all_cols = parquet_columns(labels_path)

    meta_cols = [c for c in cfg["meta_columns"] if c in feature_all_cols]
    feature_cols = select_feature_columns(feature_all_cols, cfg)
    target_cols = select_target_columns(label_all_cols, cfg)

    if not feature_cols:
        raise RuntimeError("No feature columns selected.")

    if not target_cols:
        raise RuntimeError("No target columns selected.")

    feature_read_cols = sorted(set(meta_cols + feature_cols))
    label_read_cols = sorted(set(["date", "ticker"] + target_cols))

    print("Phase 7A low-memory ML dataset build")
    print(f"Feature cols : {len(feature_cols)}")
    print(f"Target cols  : {len(target_cols)}")
    print(f"Labels file  : {labels_path}")
    print(f"Output file  : {out_path}")
    print()

    feature_manifest = pd.read_csv(feature_manifest_path)
    feature_manifest["ticker"] = feature_manifest["ticker"].astype(str)

    if "feature_file" not in feature_manifest.columns:
        raise RuntimeError("feature_manifest.csv must contain feature_file column.")

    ticker_to_feature_file = dict(
        zip(
            feature_manifest["ticker"].astype(str),
            feature_manifest["feature_file"].astype(str),
        )
    )

    allowed_tickers = None
    if args.limit_tickers is not None:
        allowed_tickers = set(sorted(ticker_to_feature_file.keys())[: args.limit_tickers])
        print(f"Smoke ticker limit: {len(allowed_tickers)}")

    label_pf = pq.ParquetFile(labels_path)

    writer = None
    schema = None

    total_rows = 0
    used_tickers = set()
    min_date = None
    max_date = None

    target_valid = {c: 0 for c in target_cols}
    target_pos = {c: 0 for c in target_cols}

    min_ratio = float(cfg["quality"]["min_feature_non_null_ratio"])
    drop_no_target = bool(cfg["quality"].get("drop_rows_without_any_target", True))

    for rg in range(label_pf.num_row_groups):
        lab_rg = label_pf.read_row_group(rg, columns=label_read_cols).to_pandas()

        if lab_rg.empty:
            continue

        lab_rg["date"] = pd.to_datetime(lab_rg["date"])
        lab_rg["ticker"] = lab_rg["ticker"].astype(str)

        for ticker, lab_t in lab_rg.groupby("ticker", sort=False):
            if allowed_tickers is not None and ticker not in allowed_tickers:
                continue

            feature_file = ticker_to_feature_file.get(ticker)

            if not feature_file:
                continue

            feature_path = Path(feature_file)

            if not feature_path.exists():
                continue

            try:
                feat_t = pd.read_parquet(feature_path, columns=feature_read_cols)
            except Exception as e:
                print(f"WARNING: failed feature read {ticker}: {e}")
                continue

            if feat_t.empty:
                continue

            feat_t["date"] = pd.to_datetime(feat_t["date"])
            feat_t["ticker"] = feat_t["ticker"].astype(str)

            lab_t = lab_t.copy()

            merged = feat_t.merge(lab_t, on=["date", "ticker"], how="inner")

            if merged.empty:
                continue

            merged["feature_non_null_ratio"] = merged[feature_cols].notna().mean(axis=1)
            merged = merged[merged["feature_non_null_ratio"] >= min_ratio].copy()

            if drop_no_target:
                merged = merged[merged[target_cols].notna().any(axis=1)].copy()

            if merged.empty:
                continue

            merged = merged.sort_values(["date", "ticker"]).reset_index(drop=True)

            # Stats before writing
            total_rows += len(merged)
            used_tickers.add(ticker)

            dmin = merged["date"].min()
            dmax = merged["date"].max()
            min_date = dmin if min_date is None else min(min_date, dmin)
            max_date = dmax if max_date is None else max(max_date, dmax)

            for c in target_cols:
                s = merged[c]
                valid = int(s.notna().sum())
                pos = int(s.fillna(0).sum())
                target_valid[c] += valid
                target_pos[c] += pos

            table = pa.Table.from_pandas(merged, preserve_index=False)

            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(out_path, schema)

            # Align schema from first written chunk.
            table = pa.Table.from_pandas(merged, schema=schema, preserve_index=False)
            writer.write_table(table)

        print(f"[row_group {rg+1}/{label_pf.num_row_groups}] rows_written_so_far={total_rows:,}")

    if writer is not None:
        writer.close()

    if total_rows == 0:
        raise RuntimeError("No rows written. Check feature files and label file alignment.")

    write_list(feature_list_path, feature_cols)
    write_list(target_list_path, target_cols)

    lines = []
    lines.append("Phase 7A ML Dataset Summary")
    lines.append("===========================")
    lines.append("Mode            : low-memory")
    lines.append(f"Rows            : {total_rows:,}")
    lines.append(f"Tickers         : {len(used_tickers):,}")
    lines.append(f"Date range      : {min_date} to {max_date}")
    lines.append(f"Feature columns : {len(feature_cols)}")
    lines.append(f"Target columns  : {len(target_cols)}")
    lines.append("")
    lines.append("Target positive rates")
    lines.append("---------------------")

    for c in target_cols:
        valid = target_valid[c]
        pos = target_pos[c]
        rate = pos / valid if valid else 0.0
        lines.append(f"{c:25s} valid={valid:>10,} pos={pos:>10,} rate={rate:.4f}")

    summary_path.write_text("\n".join(lines) + "\n")

    if args.limit_tickers is None:
        checkpoint_path.write_text(
            "Phase 7A ML dataset completed with low-memory script.\n"
            f"ML dataset: {out_path}\n"
            f"Rows: {total_rows}\n"
            f"Tickers: {len(used_tickers)}\n"
            f"Features: {len(feature_cols)}\n"
            f"Targets: {len(target_cols)}\n"
        )
        checkpoint_used = checkpoint_path
    else:
        smoke = Path("checkpoints/CHECKPOINT_07A_SMOKE_ML_DATASET_OK.txt")
        smoke.write_text(
            "Phase 7A smoke ML dataset completed with low-memory script.\n"
            f"ML dataset: {out_path}\n"
            f"Rows: {total_rows}\n"
            f"Tickers: {len(used_tickers)}\n"
            f"Features: {len(feature_cols)}\n"
            f"Targets: {len(target_cols)}\n"
        )
        checkpoint_used = smoke

    print()
    print("PHASE7A_STATUS=OK")
    print(f"ML dataset   : {out_path}")
    print(f"Feature list : {feature_list_path}")
    print(f"Target list  : {target_list_path}")
    print(f"Summary      : {summary_path}")
    print(f"Checkpoint   : {checkpoint_used}")


if __name__ == "__main__":
    main()
