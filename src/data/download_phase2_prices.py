#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def safe_filename(ticker: str) -> str:
    return ticker.replace("/", "_").replace(".", "-").replace(" ", "")


def extract_history(downloaded: pd.DataFrame, yf_ticker: str) -> pd.DataFrame:
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        level0 = list(downloaded.columns.get_level_values(0).unique())
        level1 = list(downloaded.columns.get_level_values(1).unique())

        if yf_ticker in level0:
            hist = downloaded[yf_ticker].copy()
        elif yf_ticker in level1:
            hist = downloaded.xs(yf_ticker, axis=1, level=1).copy()
        else:
            return pd.DataFrame()
    else:
        hist = downloaded.copy()

    hist = hist.dropna(how="all")

    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()

    if "Date" not in hist.columns:
        first_col = hist.columns[0]
        hist = hist.rename(columns={first_col: "Date"})

    hist["Date"] = pd.to_datetime(hist["Date"]).dt.tz_localize(None)

    standard_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
    available = [c for c in standard_cols if c in hist.columns]
    hist = hist[available].copy()

    for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        if c in hist.columns:
            hist[c] = pd.to_numeric(hist[c], errors="coerce")

    hist = hist.dropna(subset=["Close"])
    hist = hist.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    return hist


def download_batch(yf, tickers: list[str], period: str, interval: str) -> pd.DataFrame:
    return yf.download(
        tickers=" ".join(tickers),
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=False,
        actions=False,
        threads=True,
        progress=False,
    )


def write_summary(manifest: pd.DataFrame, path: Path) -> None:
    total = len(manifest)
    ok = int((manifest["status"] == "ok").sum())
    failed = total - ok

    lines = []
    lines.append("Phase 2 Price Download Summary")
    lines.append("==============================")
    lines.append(f"Total requested tickers : {total}")
    lines.append(f"Downloaded OK           : {ok}")
    lines.append(f"Failed / rejected       : {failed}")
    lines.append("")

    ok_df = manifest[manifest["status"] == "ok"].copy()
    if not ok_df.empty:
        lines.append("OK data stats")
        lines.append("-------------")
        lines.append(f"Min rows                : {ok_df['rows'].min()}")
        lines.append(f"Median rows             : {ok_df['rows'].median():.0f}")
        lines.append(f"Max rows                : {ok_df['rows'].max()}")
        lines.append(f"Earliest first date     : {ok_df['first_date'].min()}")
        lines.append(f"Latest last date        : {ok_df['last_date'].max()}")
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
    parser.add_argument("--config", default="configs/price_phase2_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Optional smoke-test limit")
    parser.add_argument("--force", action="store_true", help="Redownload even if parquet exists")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    import yfinance as yf

    universe_path = Path(cfg["input_universe"])
    price_dir = Path(cfg["output"]["price_dir"])
    manifest_path = Path(cfg["output"]["manifest"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    price_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    universe = pd.read_csv(universe_path)

    if "pass_filter" not in universe.columns:
        raise RuntimeError("universe.csv must contain pass_filter column from Phase 1")

    passed = universe[universe["pass_filter"] == True].copy()

    if args.limit is not None:
        passed = passed.head(args.limit).copy()

    tickers = passed[["ticker", "yf_ticker", "security_name"]].dropna(subset=["yf_ticker"]).copy()

    period = str(cfg["yfinance"]["period"])
    interval = str(cfg["yfinance"]["interval"])
    batch_size = int(cfg["yfinance"]["batch_size"])
    sleep_seconds = float(cfg["yfinance"]["sleep_seconds"])
    max_retries = int(cfg["yfinance"]["max_retries"])
    min_rows = int(cfg["filters"]["min_rows"])

    manifest_rows = []

    total_batches = math.ceil(len(tickers) / batch_size)

    print(f"Phase 2 price download")
    print(f"Tickers: {len(tickers)}")
    print(f"Period : {period}")
    print(f"Output : {price_dir}")
    print()

    for batch_start in range(0, len(tickers), batch_size):
        batch_df = tickers.iloc[batch_start : batch_start + batch_size].copy()
        batch_yf = batch_df["yf_ticker"].astype(str).tolist()
        batch_id = batch_start // batch_size + 1

        print(f"[batch {batch_id}/{total_batches}] {len(batch_yf)} tickers")

        downloaded = pd.DataFrame()
        last_error = ""

        for attempt in range(1, max_retries + 1):
            try:
                downloaded = download_batch(yf, batch_yf, period, interval)
                break
            except Exception as e:
                last_error = str(e)
                print(f"  retry {attempt}/{max_retries} failed: {last_error}")
                time.sleep(2.0 * attempt)

        for _, row in tqdm(batch_df.iterrows(), total=len(batch_df), leave=False):
            ticker = str(row["ticker"])
            yf_ticker = str(row["yf_ticker"])
            name = str(row.get("security_name", ""))

            out_file = price_dir / f"{safe_filename(ticker)}.parquet"

            if out_file.exists() and not args.force:
                try:
                    old = pd.read_parquet(out_file)
                    manifest_rows.append(
                        {
                            "ticker": ticker,
                            "yf_ticker": yf_ticker,
                            "security_name": name,
                            "status": "ok",
                            "reason": "cached",
                            "rows": len(old),
                            "first_date": str(pd.to_datetime(old["Date"]).min().date()),
                            "last_date": str(pd.to_datetime(old["Date"]).max().date()),
                            "latest_close": float(old["Close"].dropna().iloc[-1]) if len(old.dropna(subset=["Close"])) else pd.NA,
                            "file": str(out_file),
                        }
                    )
                    continue
                except Exception:
                    pass

            hist = extract_history(downloaded, yf_ticker)

            if hist.empty:
                manifest_rows.append(
                    {
                        "ticker": ticker,
                        "yf_ticker": yf_ticker,
                        "security_name": name,
                        "status": "failed",
                        "reason": f"empty_history_or_download_failed:{last_error}",
                        "rows": 0,
                        "first_date": "",
                        "last_date": "",
                        "latest_close": pd.NA,
                        "file": str(out_file),
                    }
                )
                continue

            if len(hist) < min_rows:
                manifest_rows.append(
                    {
                        "ticker": ticker,
                        "yf_ticker": yf_ticker,
                        "security_name": name,
                        "status": "failed",
                        "reason": f"too_few_rows:{len(hist)}",
                        "rows": len(hist),
                        "first_date": str(hist["Date"].min().date()),
                        "last_date": str(hist["Date"].max().date()),
                        "latest_close": float(hist["Close"].iloc[-1]),
                        "file": str(out_file),
                    }
                )
                continue

            hist.to_parquet(out_file, index=False)

            manifest_rows.append(
                {
                    "ticker": ticker,
                    "yf_ticker": yf_ticker,
                    "security_name": name,
                    "status": "ok",
                    "reason": "downloaded",
                    "rows": len(hist),
                    "first_date": str(hist["Date"].min().date()),
                    "last_date": str(hist["Date"].max().date()),
                    "latest_close": float(hist["Close"].iloc[-1]),
                    "file": str(out_file),
                }
            )

        time.sleep(sleep_seconds)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(manifest_path, index=False)
    write_summary(manifest, summary_path)

    ok_count = int((manifest["status"] == "ok").sum())

    if args.limit is None:
        checkpoint_path.write_text(
            "Phase 2 price download completed.\n"
            f"Manifest: {manifest_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = checkpoint_path
    else:
        smoke_path = Path("checkpoints/CHECKPOINT_02_SMOKE_PRICES_OK.txt")
        smoke_path.write_text(
            "Phase 2 smoke price download completed.\n"
            f"Limit: {args.limit}\n"
            f"Manifest: {manifest_path}\n"
            f"OK tickers: {ok_count}\n",
            encoding="utf-8",
        )
        checkpoint_used = smoke_path

    print()
    print("PHASE2_STATUS=OK")
    print(f"Manifest   : {manifest_path}")
    print(f"Summary    : {summary_path}")
    print(f"Checkpoint : {checkpoint_used}")
    print()
    print(manifest["status"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
