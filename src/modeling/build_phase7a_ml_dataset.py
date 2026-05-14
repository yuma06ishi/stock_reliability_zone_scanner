#!/usr/bin/env python3

from pathlib import Path
import argparse
import pandas as pd
import pyarrow.parquet as pq
import yaml


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def parquet_columns(path):
    return pq.ParquetFile(path).schema.names


def select_feature_columns(cols, cfg):
    prefixes = cfg["feature_patterns"]["include_prefixes"]
    exact = set(cfg["feature_patterns"]["include_exact"])

    features = []
    for c in cols:
        if c in exact or any(c.startswith(p) for p in prefixes):
            if not c.startswith("future_") and not c.startswith("label_"):
                features.append(c)

    bad = {"date", "ticker", "yf_ticker", "current_close"}
    features = [c for c in features if c not in bad]
    return sorted(set(features))


def select_target_columns(cols, cfg):
    targets = []
    for h in cfg["horizons"]:
        for z in cfg["target_zones"]:
            c = f"label_{h}_{z}"
            if c in cols:
                targets.append(c)
    return targets


def write_list(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(items) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase7a_ml_dataset_config.yaml")
    ap.add_argument("--limit-tickers", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_yaml(args.config)

    features_path = Path(cfg["input"]["features"])
    labels_path = Path(cfg["input"]["zone_labels"])
    out_path = Path(cfg["output"]["ml_dataset"])
    feature_list_path = Path(cfg["output"]["feature_list"])
    target_list_path = Path(cfg["output"]["target_list"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not args.force:
        raise RuntimeError(f"{out_path} exists. Use --force.")

    feature_cols_all = parquet_columns(features_path)
    label_cols_all = parquet_columns(labels_path)

    meta_cols = [c for c in cfg["meta_columns"] if c in feature_cols_all]
    feature_cols = select_feature_columns(feature_cols_all, cfg)
    target_cols = select_target_columns(label_cols_all, cfg)

    if not feature_cols:
        raise RuntimeError("No feature columns selected.")
    if not target_cols:
        raise RuntimeError("No target columns selected.")

    print("Phase 7A ML dataset build")
    print("Feature columns:", len(feature_cols))
    print("Target columns :", len(target_cols))

    feature_read_cols = sorted(set(meta_cols + feature_cols))
    label_read_cols = sorted(set(["date", "ticker"] + target_cols))

    print("Reading features...")
    feat = pd.read_parquet(features_path, columns=feature_read_cols)
    feat["date"] = pd.to_datetime(feat["date"])
    feat["ticker"] = feat["ticker"].astype(str)

    print("Reading labels...")
    lab = pd.read_parquet(labels_path, columns=label_read_cols)
    lab["date"] = pd.to_datetime(lab["date"])
    lab["ticker"] = lab["ticker"].astype(str)

    if args.limit_tickers is not None:
        keep = sorted(feat["ticker"].unique().tolist())[: args.limit_tickers]
        feat = feat[feat["ticker"].isin(keep)].copy()
        lab = lab[lab["ticker"].isin(keep)].copy()
        print("Ticker limit:", len(keep))

    print("Merging...")
    ml = feat.merge(lab, on=["date", "ticker"], how="inner")

    min_ratio = float(cfg["quality"]["min_feature_non_null_ratio"])
    ml["feature_non_null_ratio"] = ml[feature_cols].notna().mean(axis=1)
    ml = ml[ml["feature_non_null_ratio"] >= min_ratio].copy()

    if cfg["quality"].get("drop_rows_without_any_target", True):
        ml = ml[ml[target_cols].notna().any(axis=1)].copy()

    ml = ml.sort_values(["date", "ticker"]).reset_index(drop=True)

    print("Final shape:", ml.shape)
    print("Tickers:", ml["ticker"].nunique())

    ml.to_parquet(out_path, index=False)
    write_list(feature_list_path, feature_cols)
    write_list(target_list_path, target_cols)

    lines = []
    lines.append("Phase 7A ML Dataset Summary")
    lines.append("===========================")
    lines.append(f"Rows            : {len(ml):,}")
    lines.append(f"Tickers         : {ml['ticker'].nunique():,}")
    lines.append(f"Date range      : {ml['date'].min()} to {ml['date'].max()}")
    lines.append(f"Feature columns : {len(feature_cols)}")
    lines.append(f"Target columns  : {len(target_cols)}")
    lines.append("")
    lines.append("Target positive rates")
    lines.append("---------------------")

    for c in target_cols:
        valid = ml[c].notna().sum()
        pos = ml[c].fillna(0).sum()
        rate = pos / valid if valid else 0
        lines.append(f"{c:25s} valid={valid:>10,} pos={int(pos):>10,} rate={rate:.4f}")

    summary_path.write_text("\n".join(lines) + "\n")

    if args.limit_tickers is None:
        checkpoint_path.write_text(
            "Phase 7A ML dataset completed.\n"
            f"ML dataset: {out_path}\n"
            f"Rows: {len(ml)}\n"
            f"Tickers: {ml['ticker'].nunique()}\n"
            f"Features: {len(feature_cols)}\n"
            f"Targets: {len(target_cols)}\n"
        )
        checkpoint_used = checkpoint_path
    else:
        smoke = Path("checkpoints/CHECKPOINT_07A_SMOKE_ML_DATASET_OK.txt")
        smoke.write_text(
            "Phase 7A smoke ML dataset completed.\n"
            f"ML dataset: {out_path}\n"
            f"Rows: {len(ml)}\n"
            f"Tickers: {ml['ticker'].nunique()}\n"
            f"Features: {len(feature_cols)}\n"
            f"Targets: {len(target_cols)}\n"
        )
        checkpoint_used = smoke

    print()
    print("PHASE7A_STATUS=OK")
    print("ML dataset  :", out_path)
    print("Feature list:", feature_list_path)
    print("Target list :", target_list_path)
    print("Summary     :", summary_path)
    print("Checkpoint  :", checkpoint_used)


if __name__ == "__main__":
    main()
