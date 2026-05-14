#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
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


def safe_filename(ticker: str) -> str:
    return str(ticker).replace("/", "_").replace(".", "-").replace(" ", "")


def safe_div(a, b):
    return np.where(np.abs(b) > 1e-12, a / b, np.nan)


def rolling_positive_ratio(s: pd.Series, window: int) -> pd.Series:
    return (s > 0).astype(float).rolling(window, min_periods=max(3, window // 3)).mean()


def compute_features_for_ticker(
    price_df: pd.DataFrame,
    ticker: str,
    yf_ticker: str,
    cfg: dict,
) -> pd.DataFrame:
    df = price_df.copy()

    if "Date" not in df.columns:
        raise ValueError("Price file missing Date column")

    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    required = ["Open", "High", "Low", "Close", "Volume"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Price file missing {c} column")
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Adj Close" in df.columns:
        df["Adj Close"] = pd.to_numeric(df["Adj Close"], errors="coerce")
    else:
        df["Adj Close"] = np.nan

    df = df.dropna(subset=["Close"]).reset_index(drop=True)

    use_adjusted = bool(cfg["feature_settings"].get("use_adjusted_ohlc", True))

    if use_adjusted and df["Adj Close"].notna().sum() > len(df) * 0.5:
        adj_factor = safe_div(df["Adj Close"].to_numpy(dtype=float), df["Close"].to_numpy(dtype=float))
        adj_factor = pd.Series(adj_factor).replace([np.inf, -np.inf], np.nan).fillna(1.0).to_numpy()
    else:
        adj_factor = np.ones(len(df), dtype=float)

    open_adj = df["Open"].to_numpy(dtype=float) * adj_factor
    high_adj = df["High"].to_numpy(dtype=float) * adj_factor
    low_adj = df["Low"].to_numpy(dtype=float) * adj_factor
    close_adj = df["Close"].to_numpy(dtype=float) * adj_factor

    out = pd.DataFrame(
        {
            "Date": df["Date"],
            "ticker": ticker,
            "yf_ticker": yf_ticker,
            "open": df["Open"].astype(float),
            "high": df["High"].astype(float),
            "low": df["Low"].astype(float),
            "close": df["Close"].astype(float),
            "adj_close": df["Adj Close"].astype(float),
            "volume": df["Volume"].astype(float),
            "open_adj": open_adj,
            "high_adj": high_adj,
            "low_adj": low_adj,
            "close_adj": close_adj,
        }
    )

    close = out["close_adj"]
    open_ = out["open_adj"]
    high = out["high_adj"]
    low = out["low_adj"]
    vol = out["volume"]

    # Basic returns
    for w in cfg["return_windows"]:
        out[f"return_{w}d"] = close.pct_change(w)

    out["log_return_1d"] = np.log(close / close.shift(1))

    # Moving averages and price distance to averages
    for w in cfg["moving_average_windows"]:
        sma = close.rolling(w, min_periods=max(3, w // 3)).mean()
        out[f"sma_{w}d"] = sma
        out[f"close_to_sma_{w}d"] = close / sma - 1.0

    # Volatility
    ret1 = out["return_1d"]
    for w in cfg["volatility_windows"]:
        out[f"volatility_{w}d"] = ret1.rolling(w, min_periods=max(3, w // 3)).std() * math.sqrt(252)
        out[f"positive_day_ratio_{w}d"] = rolling_positive_ratio(ret1, w)

    # Volume features
    out["dollar_volume"] = close * vol
    for w in cfg["volume_windows"]:
        avg_vol = vol.rolling(w, min_periods=max(3, w // 3)).mean()
        avg_dollar = out["dollar_volume"].rolling(w, min_periods=max(3, w // 3)).mean()
        out[f"avg_volume_{w}d"] = avg_vol
        out[f"relative_volume_{w}d"] = vol / avg_vol - 1.0
        out[f"avg_dollar_volume_{w}d"] = avg_dollar

    # High/low distance and breakout features
    for w in cfg["breakout_windows"]:
        rolling_high = high.rolling(w, min_periods=max(3, w // 3)).max()
        rolling_low = low.rolling(w, min_periods=max(3, w // 3)).min()

        prior_high = high.shift(1).rolling(w, min_periods=max(3, w // 3)).max()
        prior_low = low.shift(1).rolling(w, min_periods=max(3, w // 3)).min()

        out[f"rolling_high_{w}d"] = rolling_high
        out[f"rolling_low_{w}d"] = rolling_low
        out[f"distance_from_{w}d_high"] = close / rolling_high - 1.0
        out[f"distance_from_{w}d_low"] = close / rolling_low - 1.0
        out[f"current_drawdown_{w}d"] = close / rolling_high - 1.0
        out[f"breakout_{w}d"] = (close > prior_high).astype("int8")
        out[f"breakdown_{w}d"] = (close < prior_low).astype("int8")

    # Candle / daily shape features
    prev_close = close.shift(1)
    candle_range = high - low

    out["intraday_range_pct"] = candle_range / close
    out["gap_pct"] = open_ / prev_close - 1.0
    out["close_strength"] = (close - low) / candle_range.replace(0, np.nan)
    out["body_pct"] = (close - open_).abs() / close
    out["upper_wick_pct"] = (high - np.maximum(open_, close)) / close
    out["lower_wick_pct"] = (np.minimum(open_, close) - low) / close
    out["green_candle"] = (close >= open_).astype("int8")

    # Trap / abnormal movement features
    out["gap_and_fade"] = ((out["gap_pct"] > 0.03) & (close < open_)).astype("int8")
    out["weak_close_flag"] = ((out["close_strength"] < 0.25) & (out["intraday_range_pct"] > 0.03)).astype("int8")
    out["strong_close_flag"] = ((out["close_strength"] > 0.75) & (out["intraday_range_pct"] > 0.03)).astype("int8")
    out["recent_pump_5d"] = ((out["return_5d"] > 0.20) & (out["relative_volume_20d"] > 1.0)).astype("int8")
    out["recent_crash_5d"] = (out["return_5d"] < -0.20).astype("int8")
    out["huge_range_flag"] = (out["intraday_range_pct"] > 0.15).astype("int8")
    out["high_volume_flag"] = (out["relative_volume_20d"] > 2.0).astype("int8")

    # Simple history index
    out["history_row_number"] = np.arange(len(out), dtype=np.int32)
    out["enough_252d_history"] = (out["history_row_number"] >= 252).astype("int8")

    # Replace inf
    out = out.replace([np.inf, -np.inf], np.nan)

    # Stable column names
    out = out.rename(columns={"Date": "date"})

    return out


def write_summary(manifest: pd.DataFrame, path: Path) -> None:
    total = len(manifest)
    ok = int((manifest["status"] == "ok").sum())
    failed = total - ok

    lines = []
    lines.append("Phase 3 Feature Build Summary")
    lines.append("=============================")
    lines.append(f"Total requested tickers : {total}")
    lines.append(f"Feature files OK        : {ok}")
    lines.append(f"Failed / rejected       : {failed}")
    lines.append("")

    ok_df = manifest[manifest["status"] == "ok"].copy()
    if not ok_df.empty:
        lines.append("OK feature stats")
        lines.append("----------------")
        lines.append(f"Min rows                : {ok_df['rows'].min()}")
        lines.append(f"Median rows             : {ok_df['rows'].median():.0f}")
        lines.append(f"Max rows                : {ok_df['rows'].max()}")
        lines.append(f"Earliest first date     : {ok_df['first_date'].min()}")
        lines.append(f"Latest last date        : {ok_df['last_date'].max()}")
        lines.append(f"Median valid ratio      : {ok_df['valid_feature_ratio'].median():.4f}")
        lines.append("")

    bad_df = manifest[manifest["status"] != "ok"].copy()
    if not bad_df.empty:
        lines.append("Top failure reasons")
        lines.append("-------------------")
        for reason, count in bad_df["reason"].fillna("").value_counts().head(20).items():
            lines.append(f"{reason}: {count}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/feature_phase3_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    parser.add_argument("--force", action="store_true", help="Rebuild even if feature file exists")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    price_manifest_path = Path(cfg["input"]["price_manifest"])
    out_dir = Path(cfg["output"]["per_ticker_dir"])
    combined_path = Path(cfg["output"]["combined_features"])
    feature_manifest_path = Path(cfg["output"]["feature_manifest"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    out_dir.mkdir(parents=True, exist_ok=True)
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    feature_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    price_manifest = pd.read_csv(price_manifest_path)
    ok_prices = price_manifest[price_manifest["status"] == "ok"].copy()

    if args.limit is not None:
        ok_prices = ok_prices.head(args.limit).copy()

    min_rows = int(cfg["feature_settings"]["min_rows_required"])
    min_valid_ratio = float(cfg["quality"]["min_valid_feature_ratio"])

    manifest_rows = []
    writer = None
    schema = None

    if combined_path.exists() and args.force:
        combined_path.unlink()

    if combined_path.exists() and not args.force:
        print(f"WARNING: combined feature file already exists and --force not used: {combined_path}")
        print("This run will still rebuild per-ticker files but will not append to existing combined file.")
        print("Recommended: rerun with --force if you want a clean combined file.")

    print("Phase 3 feature generation")
    print(f"Input tickers : {len(ok_prices)}")
    print(f"Output dir    : {out_dir}")
    print(f"Combined file : {combined_path}")
    print()

    for _, row in tqdm(ok_prices.iterrows(), total=len(ok_prices)):
        ticker = str(row["ticker"])
        yf_ticker = str(row["yf_ticker"])
        price_file = Path(str(row["file"]))

        feature_file = out_dir / f"{safe_filename(ticker)}.parquet"

        try:
            if feature_file.exists() and not args.force:
                feat = pd.read_parquet(feature_file)
                status = "ok"
                reason = "cached"
            else:
                if not price_file.exists():
                    raise FileNotFoundError(f"missing price file: {price_file}")

                price_df = pd.read_parquet(price_file)

                if len(price_df) < min_rows:
                    raise ValueError(f"too few price rows: {len(price_df)}")

                feat = compute_features_for_ticker(price_df, ticker, yf_ticker, cfg)

                if len(feat) < min_rows:
                    raise ValueError(f"too few feature rows: {len(feat)}")

                feat.to_parquet(feature_file, index=False)
                status = "ok"
                reason = "built"

            numeric_cols = feat.select_dtypes(include=[np.number]).columns.tolist()
            valid_feature_ratio = float(feat[numeric_cols].notna().mean().mean()) if numeric_cols else 0.0

            if valid_feature_ratio < min_valid_ratio:
                status = "failed"
                reason = f"low_valid_feature_ratio:{valid_feature_ratio:.4f}"

            if status == "ok" and (not combined_path.exists() or args.force):
                table = pa.Table.from_pandas(feat, preserve_index=False)

                if writer is None:
                    schema = table.schema
                    writer = pq.ParquetWriter(combined_path, schema)

                table = pa.Table.from_pandas(feat, schema=schema, preserve_index=False)
                writer.write_table(table)

            manifest_rows.append(
                {
                    "ticker": ticker,
                    "yf_ticker": yf_ticker,
                    "status": status,
                    "reason": reason,
                    "rows": len(feat),
                    "first_date": str(pd.to_datetime(feat["date"]).min().date()),
                    "last_date": str(pd.to_datetime(feat["date"]).max().date()),
                    "valid_feature_ratio": valid_feature_ratio,
                    "feature_file": str(feature_file),
                    "price_file": str(price_file),
                }
            )

        except Exception as e:
            manifest_rows.append(
                {
                    "ticker": ticker,
                    "yf_ticker": yf_ticker,
                    "status": "failed",
                    "reason": str(e),
                    "rows": 0,
                    "first_date": "",
                    "last_date": "",
                    "valid_feature_ratio": 0.0,
                    "feature_file": str(feature_file),
                    "price_file": str(price_file),
                }
            )

    if writer is not None:
        writer.close()

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(feature_manifest_path, index=False)
    write_summary(manifest, summary_path)

    ok_count = int((manifest["status"] == "ok").sum())

    if args.limit is None:
        checkpoint_path.write_text(
            "Phase 3 feature generation completed.\n"
            f"Feature manifest: {feature_manifest_path}\n"
            f"Combined features: {combined_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = checkpoint_path
    else:
        smoke_path = Path("checkpoints/CHECKPOINT_03_SMOKE_FEATURES_OK.txt")
        smoke_path.write_text(
            "Phase 3 smoke feature generation completed.\n"
            f"Limit: {args.limit}\n"
            f"Feature manifest: {feature_manifest_path}\n"
            f"Combined features: {combined_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = smoke_path

    print()
    print("PHASE3_STATUS=OK")
    print(f"Feature manifest : {feature_manifest_path}")
    print(f"Combined features: {combined_path}")
    print(f"Summary          : {summary_path}")
    print(f"Checkpoint       : {checkpoint_used}")
    print()
    print(manifest["status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
