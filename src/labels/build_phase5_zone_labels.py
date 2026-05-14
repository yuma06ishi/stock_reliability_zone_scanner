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


def make_nullable_label(valid_mask: pd.Series, condition: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=condition.index, dtype="Int8")
    out.loc[valid_mask] = condition.loc[valid_mask].astype("int8")
    return out


def exact_zone_condition(ret: pd.Series, lower, upper) -> pd.Series:
    cond = pd.Series(True, index=ret.index)

    if lower is not None:
        cond = cond & (ret >= float(lower))

    if upper is not None:
        cond = cond & (ret <= float(upper))

    return cond


def threshold_zone_condition(ret: pd.Series, direction: str, threshold: float) -> pd.Series:
    threshold = float(threshold)

    if direction == "up":
        return ret >= threshold

    if direction == "down":
        return ret <= threshold

    raise ValueError(f"Unknown threshold direction: {direction}")


def add_zone_labels_for_ticker(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    horizons = cfg["horizons"]
    exact_zones = cfg["exact_zones"]
    threshold_zones = cfg["threshold_zones"]

    for h in horizons:
        ret_col = f"future_return_{h}"

        if ret_col not in df.columns:
            raise ValueError(f"missing column: {ret_col}")

        ret = pd.to_numeric(df[ret_col], errors="coerce")
        valid = ret.notna()

        for zone_name, bounds in exact_zones.items():
            col = f"label_{h}_{zone_name}"
            cond = exact_zone_condition(ret, bounds.get("lower"), bounds.get("upper"))
            df[col] = make_nullable_label(valid, cond)

        for zone_name, spec in threshold_zones.items():
            col = f"label_{h}_{zone_name}"
            cond = threshold_zone_condition(ret, spec["direction"], spec["threshold"])
            df[col] = make_nullable_label(valid, cond)

    return df


def summarize_ticker_zone_labels(df: pd.DataFrame, ticker: str, cfg: dict) -> dict:
    row = {
        "ticker": ticker,
        "rows": len(df),
        "status": "ok",
        "reason": "built",
        "first_date": str(pd.to_datetime(df["date"]).min().date()),
        "last_date": str(pd.to_datetime(df["date"]).max().date()),
    }

    for h in cfg["horizons"]:
        ret_col = f"future_return_{h}"
        valid = int(df[ret_col].notna().sum())
        row[f"valid_{h}"] = valid

        small_cols = [
            f"label_{h}_UP_0_3",
            f"label_{h}_DOWN_0_3",
        ]

        for c in small_cols:
            if c in df.columns:
                row[f"{c}_positive_count"] = int(df[c].fillna(0).sum())

    return row


def build_distribution(zone_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    horizons = cfg["horizons"]

    label_cols = [c for c in zone_df.columns if c.startswith("label_")]

    for h in horizons:
        ret_col = f"future_return_{h}"
        valid_count = int(zone_df[ret_col].notna().sum()) if ret_col in zone_df.columns else 0

        h_cols = [c for c in label_cols if c.startswith(f"label_{h}_")]

        for c in h_cols:
            positive_count = int(zone_df[c].fillna(0).sum())
            positive_rate = positive_count / valid_count if valid_count > 0 else np.nan

            rows.append(
                {
                    "horizon": h,
                    "zone": c.replace(f"label_{h}_", ""),
                    "label_column": c,
                    "valid_count": valid_count,
                    "positive_count": positive_count,
                    "positive_rate": positive_rate,
                }
            )

    return pd.DataFrame(rows)


def write_summary(manifest: pd.DataFrame, dist: pd.DataFrame, path: Path) -> None:
    total = len(manifest)
    ok = int((manifest["status"] == "ok").sum())
    failed = total - ok

    lines = []
    lines.append("Phase 5 Zone Label Summary")
    lines.append("==========================")
    lines.append(f"Total tickers requested : {total}")
    lines.append(f"Zone labels OK          : {ok}")
    lines.append(f"Failed / rejected       : {failed}")
    lines.append("")

    if not dist.empty:
        lines.append("Important zone positive rates")
        lines.append("-----------------------------")

        important = [
            "UP_0_3",
            "DOWN_0_3",
            "UP_5_PLUS",
            "UP_10_PLUS",
            "DOWN_5_PLUS",
            "DOWN_10_PLUS",
        ]

        for h in ["1m", "2m", "3m", "6m", "8m"]:
            sub = dist[(dist["horizon"] == h) & (dist["zone"].isin(important))].copy()
            if sub.empty:
                continue

            lines.append(f"")
            lines.append(f"Horizon {h}:")
            for _, r in sub.iterrows():
                lines.append(
                    f"  {r['zone']:>15s}: "
                    f"positive={int(r['positive_count']):>10d}, "
                    f"valid={int(r['valid_count']):>10d}, "
                    f"rate={float(r['positive_rate']):.4f}"
                )

    bad_df = manifest[manifest["status"] != "ok"].copy()
    if not bad_df.empty:
        lines.append("")
        lines.append("Top failure reasons")
        lines.append("-------------------")
        for reason, count in bad_df["reason"].fillna("").value_counts().head(20).items():
            lines.append(f"{reason}: {count}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/zone_phase5_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test ticker limit")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    future_path = Path(cfg["input"]["future_returns"])
    out_path = Path(cfg["output"]["zone_labels"])
    manifest_path = Path(cfg["output"]["zone_manifest"])
    dist_path = Path(cfg["output"]["zone_distribution"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    dist_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and args.force:
        out_path.unlink()

    print("Phase 5 zone label generation")
    print(f"Input future returns : {future_path}")
    print(f"Output zone labels   : {out_path}")
    print()

    base_cols = ["date", "ticker", "yf_ticker", "current_close"]
    ret_cols = [f"future_close_{h}" for h in cfg["horizons"]] + [f"future_return_{h}" for h in cfg["horizons"]]

    cols = base_cols + ret_cols
    future_df = pd.read_parquet(future_path, columns=cols)
    future_df["ticker"] = future_df["ticker"].astype(str)

    tickers = sorted(future_df["ticker"].dropna().unique().tolist())

    if args.limit is not None:
        tickers = tickers[: args.limit]

    min_rows = int(cfg["quality"]["min_rows_per_ticker"])
    min_valid_1m = int(cfg["quality"]["min_valid_1m"])
    min_valid_8m = int(cfg["quality"]["min_valid_8m"])

    writer = None
    schema = None
    manifest_rows = []

    for ticker in tqdm(tickers):
        try:
            df_t = future_df[future_df["ticker"] == ticker].copy()

            if len(df_t) < min_rows:
                raise ValueError(f"too_few_rows:{len(df_t)}")

            valid_1m = int(df_t["future_return_1m"].notna().sum())
            valid_8m = int(df_t["future_return_8m"].notna().sum())

            if valid_1m < min_valid_1m:
                raise ValueError(f"too_few_valid_1m:{valid_1m}")

            if valid_8m < min_valid_8m:
                raise ValueError(f"too_few_valid_8m:{valid_8m}")

            z_t = add_zone_labels_for_ticker(df_t, cfg)

            table = pa.Table.from_pandas(z_t, preserve_index=False)

            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(out_path, schema)

            table = pa.Table.from_pandas(z_t, schema=schema, preserve_index=False)
            writer.write_table(table)

            manifest_rows.append(summarize_ticker_zone_labels(z_t, ticker, cfg))

        except Exception as e:
            manifest_rows.append(
                {
                    "ticker": ticker,
                    "rows": 0,
                    "status": "failed",
                    "reason": str(e),
                    "first_date": "",
                    "last_date": "",
                }
            )

    if writer is not None:
        writer.close()

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(manifest_path, index=False)

    zone_df = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    dist = build_distribution(zone_df, cfg) if not zone_df.empty else pd.DataFrame()
    dist.to_csv(dist_path, index=False)

    write_summary(manifest, dist, summary_path)

    ok_count = int((manifest["status"] == "ok").sum())

    if args.limit is None:
        checkpoint_path.write_text(
            "Phase 5 zone labels completed.\n"
            f"Zone labels: {out_path}\n"
            f"Zone manifest: {manifest_path}\n"
            f"Zone distribution: {dist_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = checkpoint_path
    else:
        smoke_path = Path("checkpoints/CHECKPOINT_05_SMOKE_ZONE_LABELS_OK.txt")
        smoke_path.write_text(
            "Phase 5 smoke zone labels completed.\n"
            f"Limit: {args.limit}\n"
            f"Zone labels: {out_path}\n"
            f"Zone manifest: {manifest_path}\n"
            f"Zone distribution: {dist_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = smoke_path

    print()
    print("PHASE5_STATUS=OK")
    print(f"Zone labels       : {out_path}")
    print(f"Zone manifest     : {manifest_path}")
    print(f"Zone distribution : {dist_path}")
    print(f"Summary           : {summary_path}")
    print(f"Checkpoint        : {checkpoint_used}")
    print()
    print(manifest["status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
