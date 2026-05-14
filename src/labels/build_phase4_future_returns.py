#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from tqdm import tqdm


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_return(future_price: pd.Series, current_price: pd.Series) -> pd.Series:
    return np.where(
        current_price.abs() > 1e-12,
        (future_price - current_price) / current_price,
        np.nan,
    )


def build_labels_for_ticker(df: pd.DataFrame, price_col: str, horizons: dict) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)

    if price_col not in df.columns:
        raise ValueError(f"missing price column: {price_col}")

    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=[price_col]).reset_index(drop=True)

    out = df[["date", "ticker", "yf_ticker", price_col]].copy()
    out = out.rename(columns={price_col: "current_close"})

    for h_name, h_days in horizons.items():
        future_close = out["current_close"].shift(-int(h_days))
        future_return = safe_return(future_close, out["current_close"])

        out[f"future_close_{h_name}"] = future_close
        out[f"future_return_{h_name}"] = future_return

    return out


def write_summary(label_manifest: pd.DataFrame, path: Path, horizons: dict) -> None:
    total = len(label_manifest)
    ok = int((label_manifest["status"] == "ok").sum())
    failed = total - ok

    lines = []
    lines.append("Phase 4 Future Return Label Summary")
    lines.append("===================================")
    lines.append(f"Total tickers requested : {total}")
    lines.append(f"Label files OK          : {ok}")
    lines.append(f"Failed / rejected       : {failed}")
    lines.append("")

    ok_df = label_manifest[label_manifest["status"] == "ok"].copy()

    if not ok_df.empty:
        lines.append("Valid label counts by horizon")
        lines.append("-----------------------------")
        for h_name in horizons.keys():
            col = f"valid_{h_name}"
            if col in ok_df.columns:
                lines.append(
                    f"{h_name:>3s}: min={ok_df[col].min():.0f}, "
                    f"median={ok_df[col].median():.0f}, "
                    f"max={ok_df[col].max():.0f}"
                )
        lines.append("")

        lines.append("Future return distribution")
        lines.append("--------------------------")
        for h_name in horizons.keys():
            mean_col = f"mean_return_{h_name}"
            med_col = f"median_return_{h_name}"
            if mean_col in ok_df.columns:
                lines.append(
                    f"{h_name:>3s}: mean median across tickers="
                    f"{ok_df[mean_col].median():.4f}, "
                    f"median median across tickers={ok_df[med_col].median():.4f}"
                )
        lines.append("")

    bad_df = label_manifest[label_manifest["status"] != "ok"].copy()
    if not bad_df.empty:
        lines.append("Top failure reasons")
        lines.append("-------------------")
        for reason, count in bad_df["reason"].fillna("").value_counts().head(20).items():
            lines.append(f"{reason}: {count}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/label_phase4_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test ticker limit")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    features_path = Path(cfg["input"]["combined_features"])
    feature_manifest_path = Path(cfg["input"]["feature_manifest"])

    labels_path = Path(cfg["output"]["labels"])
    label_manifest_path = Path(cfg["output"]["label_manifest"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    label_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    price_col = str(cfg["price_column"])
    horizons = cfg["horizons"]
    min_rows = int(cfg["quality"]["min_rows_per_ticker"])
    min_valid_1m = int(cfg["quality"]["min_valid_labels_1m"])
    min_valid_8m = int(cfg["quality"]["min_valid_labels_8m"])

    if labels_path.exists() and args.force:
        labels_path.unlink()

    print("Phase 4 future return label generation")
    print(f"Input features : {features_path}")
    print(f"Output labels  : {labels_path}")
    print()

    feature_manifest = pd.read_csv(feature_manifest_path)
    ok_tickers = feature_manifest[feature_manifest["status"] == "ok"]["ticker"].astype(str).tolist()

    if args.limit is not None:
        ok_tickers = ok_tickers[: args.limit]

    feature_cols_needed = ["date", "ticker", "yf_ticker", price_col]

    all_features = pd.read_parquet(features_path, columns=feature_cols_needed)
    all_features["ticker"] = all_features["ticker"].astype(str)

    writer = None
    schema = None
    manifest_rows = []

    for ticker in tqdm(ok_tickers):
        try:
            df_t = all_features[all_features["ticker"] == ticker].copy()

            if df_t.empty:
                raise ValueError("no feature rows for ticker")

            if len(df_t) < min_rows:
                raise ValueError(f"too_few_rows:{len(df_t)}")

            labels_t = build_labels_for_ticker(df_t, price_col, horizons)

            valid_counts = {}
            return_stats = {}

            for h_name in horizons.keys():
                ret_col = f"future_return_{h_name}"
                valid_counts[f"valid_{h_name}"] = int(labels_t[ret_col].notna().sum())
                return_stats[f"mean_return_{h_name}"] = float(labels_t[ret_col].mean(skipna=True))
                return_stats[f"median_return_{h_name}"] = float(labels_t[ret_col].median(skipna=True))
                return_stats[f"min_return_{h_name}"] = float(labels_t[ret_col].min(skipna=True))
                return_stats[f"max_return_{h_name}"] = float(labels_t[ret_col].max(skipna=True))

            if valid_counts.get("valid_1m", 0) < min_valid_1m:
                raise ValueError(f"too_few_valid_1m:{valid_counts.get('valid_1m', 0)}")

            if valid_counts.get("valid_8m", 0) < min_valid_8m:
                raise ValueError(f"too_few_valid_8m:{valid_counts.get('valid_8m', 0)}")

            table = pa.Table.from_pandas(labels_t, preserve_index=False)

            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(labels_path, schema)

            table = pa.Table.from_pandas(labels_t, schema=schema, preserve_index=False)
            writer.write_table(table)

            row = {
                "ticker": ticker,
                "status": "ok",
                "reason": "built",
                "rows": len(labels_t),
                "first_date": str(pd.to_datetime(labels_t["date"]).min().date()),
                "last_date": str(pd.to_datetime(labels_t["date"]).max().date()),
            }
            row.update(valid_counts)
            row.update(return_stats)
            manifest_rows.append(row)

        except Exception as e:
            manifest_rows.append(
                {
                    "ticker": ticker,
                    "status": "failed",
                    "reason": str(e),
                    "rows": 0,
                    "first_date": "",
                    "last_date": "",
                }
            )

    if writer is not None:
        writer.close()

    label_manifest = pd.DataFrame(manifest_rows)
    label_manifest.to_csv(label_manifest_path, index=False)
    write_summary(label_manifest, summary_path, horizons)

    ok_count = int((label_manifest["status"] == "ok").sum())

    if args.limit is None:
        checkpoint_path.write_text(
            "Phase 4 future return labels completed.\n"
            f"Labels: {labels_path}\n"
            f"Label manifest: {label_manifest_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = checkpoint_path
    else:
        smoke_path = Path("checkpoints/CHECKPOINT_04_SMOKE_LABELS_OK.txt")
        smoke_path.write_text(
            "Phase 4 smoke future return labels completed.\n"
            f"Limit: {args.limit}\n"
            f"Labels: {labels_path}\n"
            f"Label manifest: {label_manifest_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = smoke_path

    print()
    print("PHASE4_STATUS=OK")
    print(f"Labels file    : {labels_path}")
    print(f"Label manifest : {label_manifest_path}")
    print(f"Summary        : {summary_path}")
    print(f"Checkpoint     : {checkpoint_used}")
    print()
    print(label_manifest["status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
