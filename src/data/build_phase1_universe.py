#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
import yaml


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_text(url: str) -> str:
    req = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 stock_reliability_zone_scanner"},
    )
    with urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def clean_symbol_for_yfinance(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-")


def contains_bad_keyword(name: str, keywords: list[str]) -> bool:
    name_l = str(name).lower()
    return any(k.lower() in name_l for k in keywords)


def read_nasdaq_listed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|", dtype=str)
    df = df[~df["Symbol"].astype(str).str.contains("File Creation Time", na=False)]
    df = df.fillna("")
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip()
    return df.reset_index(drop=True)


def apply_structure_filters(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    allowed_market = set(cfg["market_categories"])
    bad_keywords = cfg["reject_name_keywords"]

    rows = []

    for _, r in df.iterrows():
        symbol = r.get("Symbol", "")
        name = r.get("Security Name", "")
        market = r.get("Market Category", "")
        test_issue = r.get("Test Issue", "")
        financial_status = r.get("Financial Status", "")
        etf = r.get("ETF", "")
        nextshares = r.get("NextShares", "")

        reasons = []

        if not symbol:
            reasons.append("missing_symbol")

        if market not in allowed_market:
            reasons.append(f"bad_market:{market}")

        if test_issue != "N":
            reasons.append(f"test_issue:{test_issue}")

        if financial_status != "N":
            reasons.append(f"financial_status:{financial_status}")

        if etf != "N":
            reasons.append(f"etf:{etf}")

        if nextshares != "N":
            reasons.append(f"nextshares:{nextshares}")

        if contains_bad_keyword(name, bad_keywords):
            reasons.append("bad_security_name_keyword")

        rows.append(
            {
                "ticker": symbol,
                "yf_ticker": clean_symbol_for_yfinance(symbol),
                "security_name": name,
                "market_category": market,
                "test_issue": test_issue,
                "financial_status": financial_status,
                "etf": etf,
                "nextshares": nextshares,
                "structure_pass": len(reasons) == 0,
                "structure_reject_reason": ";".join(reasons),
            }
        )

    return pd.DataFrame(rows)


def download_price_batch(yf, symbols: list[str], period: str) -> pd.DataFrame:
    if not symbols:
        return pd.DataFrame()

    return yf.download(
        tickers=" ".join(symbols),
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        threads=True,
        progress=False,
    )


def get_single_history(downloaded: pd.DataFrame, yf_symbol: str, batch_len: int) -> pd.DataFrame:
    if downloaded is None or downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        if yf_symbol not in downloaded.columns.get_level_values(0):
            return pd.DataFrame()
        hist = downloaded[yf_symbol].copy()
    else:
        hist = downloaded.copy()

    hist = hist.dropna(how="all")
    if "Close" not in hist.columns or "Volume" not in hist.columns:
        return pd.DataFrame()

    return hist


def add_price_filters(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    import yfinance as yf

    filt = cfg["filters"]
    yf_cfg = cfg["yfinance"]

    min_price = float(filt["min_price"])
    max_price = float(filt["max_price"])
    min_avg_volume = float(filt["min_avg_volume_20d"])
    min_avg_dollar = float(filt["min_avg_dollar_volume_20d"])
    min_rows = int(filt["min_price_rows"])

    period = str(yf_cfg["period"])
    batch_size = int(yf_cfg["batch_size"])
    sleep_seconds = float(yf_cfg["sleep_seconds"])

    candidates = df[df["structure_pass"]].copy()
    symbols = candidates["yf_ticker"].dropna().astype(str).unique().tolist()

    metrics = {}

    total_batches = math.ceil(len(symbols) / batch_size)

    for i in range(0, len(symbols), batch_size):
        batch = symbols[i : i + batch_size]
        batch_id = i // batch_size + 1
        print(f"[price] batch {batch_id}/{total_batches}, symbols={len(batch)}")

        try:
            downloaded = download_price_batch(yf, batch, period)
        except Exception as e:
            print(f"WARNING: yfinance batch failed: {e}")
            downloaded = pd.DataFrame()

        for sym in batch:
            hist = get_single_history(downloaded, sym, len(batch))

            if hist.empty:
                metrics[sym] = {
                    "latest_close": pd.NA,
                    "avg_volume_20d": pd.NA,
                    "avg_dollar_volume_20d": pd.NA,
                    "price_data_ok": False,
                    "price_reject_reason": "missing_price_history",
                }
                continue

            hist = hist.dropna(subset=["Close"])
            if len(hist) < min_rows:
                metrics[sym] = {
                    "latest_close": float(hist["Close"].iloc[-1]) if len(hist) else pd.NA,
                    "avg_volume_20d": pd.NA,
                    "avg_dollar_volume_20d": pd.NA,
                    "price_data_ok": False,
                    "price_reject_reason": f"too_few_price_rows:{len(hist)}",
                }
                continue

            last20 = hist.tail(20)
            latest_close = float(hist["Close"].iloc[-1])
            avg_volume_20d = float(last20["Volume"].mean())
            avg_dollar_volume_20d = float((last20["Close"] * last20["Volume"]).mean())

            reasons = []

            if latest_close < min_price or latest_close > max_price:
                reasons.append(f"price_out_of_range:{latest_close:.4f}")

            if avg_volume_20d < min_avg_volume:
                reasons.append(f"low_avg_volume_20d:{avg_volume_20d:.0f}")

            if avg_dollar_volume_20d < min_avg_dollar:
                reasons.append(f"low_avg_dollar_volume_20d:{avg_dollar_volume_20d:.0f}")

            metrics[sym] = {
                "latest_close": latest_close,
                "avg_volume_20d": avg_volume_20d,
                "avg_dollar_volume_20d": avg_dollar_volume_20d,
                "price_data_ok": len(reasons) == 0,
                "price_reject_reason": ";".join(reasons),
            }

        time.sleep(sleep_seconds)

    metric_df = pd.DataFrame.from_dict(metrics, orient="index")
    metric_df.index.name = "yf_ticker"
    metric_df = metric_df.reset_index()

    out = df.merge(metric_df, on="yf_ticker", how="left")
    out["price_data_ok"] = out["price_data_ok"].fillna(False)
    out["price_reject_reason"] = out["price_reject_reason"].fillna("not_price_checked")

    out["pass_filter"] = out["structure_pass"] & out["price_data_ok"]

    reject_reasons = []
    for _, r in out.iterrows():
        reasons = []
        if not bool(r["structure_pass"]):
            reasons.append(str(r["structure_reject_reason"]))
        if not bool(r["price_data_ok"]):
            reasons.append(str(r["price_reject_reason"]))
        reject_reasons.append(";".join([x for x in reasons if x and x != "nan"]))

    out["reject_reason"] = reject_reasons

    return out


def write_summary(df: pd.DataFrame, path: Path) -> None:
    total = len(df)
    structure_pass = int(df["structure_pass"].sum())
    final_pass = int(df["pass_filter"].sum())

    lines = []
    lines.append("Phase 1 Universe Summary")
    lines.append("========================")
    lines.append(f"Total NASDAQ rows      : {total}")
    lines.append(f"Structure pass rows    : {structure_pass}")
    lines.append(f"Final pass rows        : {final_pass}")
    lines.append("")

    passed = df[df["pass_filter"]].copy()

    if not passed.empty:
        lines.append("Passed universe stats")
        lines.append("---------------------")
        lines.append(f"Min price              : {passed['latest_close'].min():.4f}")
        lines.append(f"Median price           : {passed['latest_close'].median():.4f}")
        lines.append(f"Max price              : {passed['latest_close'].max():.4f}")
        lines.append(f"Median avg vol 20d     : {passed['avg_volume_20d'].median():.0f}")
        lines.append(f"Median dollar vol 20d  : {passed['avg_dollar_volume_20d'].median():.0f}")
        lines.append("")

    rejected = df[~df["pass_filter"]].copy()
    if not rejected.empty:
        lines.append("Top reject reasons")
        lines.append("------------------")
        exploded = (
            rejected["reject_reason"]
            .fillna("")
            .astype(str)
            .str.split(";")
            .explode()
            .replace("", pd.NA)
            .dropna()
        )
        for reason, count in exploded.value_counts().head(20).items():
            lines.append(f"{reason}: {count}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/universe_phase1_config.yaml")
    parser.add_argument("--out", default="data/processed/universe.csv")
    parser.add_argument("--summary", default="reports/phase1_universe_summary.txt")
    parser.add_argument("--raw", default="data/raw/nasdaqlisted.txt")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    raw_path = Path(args.raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1/5] Downloading NASDAQ listed file")
    text = download_text(cfg["nasdaq_listed_url"])
    raw_path.write_text(text, encoding="utf-8")
    print(f"Saved raw file: {raw_path}")

    print("[2/5] Reading raw file")
    raw_df = read_nasdaq_listed(raw_path)

    print("[3/5] Structure filtering")
    universe = apply_structure_filters(raw_df, cfg)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    universe.to_csv("data/processed/universe_structure_only.csv", index=False)

    print("[4/5] Price/liquidity filtering")
    universe = add_price_filters(universe, cfg)

    print("[5/5] Writing outputs")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(out_path, index=False)

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_summary(universe, summary_path)

    checkpoint = Path("checkpoints/CHECKPOINT_01_UNIVERSE_OK.txt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    passed = int(universe["pass_filter"].sum())
    checkpoint.write_text(
        f"Phase 1 universe completed.\n"
        f"Universe file: {out_path}\n"
        f"Passed tickers: {passed}\n",
        encoding="utf-8",
    )

    print()
    print("PHASE1_STATUS=OK")
    print(f"Universe file : {out_path}")
    print(f"Summary file  : {summary_path}")
    print(f"Checkpoint    : {checkpoint}")
    print()
    print(universe["pass_filter"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
