#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def load_yaml(path: Path) -> dict:
    with path.open("r") as f:
        return yaml.safe_load(f)


def read_list(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def parse_horizon_days(target: str, cfg: dict) -> int:
    m = re.search(r"label_(\d+)m_", target)
    if not m:
        return int(cfg["split"]["embargo_trading_days"])
    months = int(m.group(1))
    return months * 21


def get_split_dates(dataset_path: Path, cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    print("Reading dates for chronological split...")
    dates = pd.read_parquet(dataset_path, columns=["date"])["date"]
    dates = pd.to_datetime(dates).dropna().drop_duplicates().sort_values().reset_index(drop=True)

    n = len(dates)
    train_end_idx = int(n * float(cfg["split"]["train_fraction"]))
    valid_end_idx = int(n * (float(cfg["split"]["train_fraction"]) + float(cfg["split"]["valid_fraction"])))

    train_end = dates.iloc[train_end_idx]
    valid_end = dates.iloc[valid_end_idx]

    return train_end, valid_end


def downsample_df(df: pd.DataFrame, max_rows: int, random_state: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=random_state).reset_index(drop=True)


def collect_split_data(
    dataset_path: Path,
    feature_cols: list[str],
    target_col: str,
    train_end: pd.Timestamp,
    valid_end: pd.Timestamp,
    horizon_days: int,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Low-memory-ish collection:
    reads parquet row groups and samples per split.
    """

    pf = pq.ParquetFile(dataset_path)

    cols = ["date", "ticker"] + feature_cols + [target_col]
    cols = list(dict.fromkeys(cols))

    random_state = int(cfg["sampling"]["random_state"])
    max_train = int(cfg["sampling"]["max_train_rows"])
    max_valid = int(cfg["sampling"]["max_valid_rows"])
    max_test = int(cfg["sampling"]["max_test_rows"])

    # Embargo gap after train and validation.
    # Since date is trading-day index, this is approximated using unique calendar dates.
    all_dates = pd.read_parquet(dataset_path, columns=["date"])["date"]
    all_dates = pd.to_datetime(all_dates).dropna().drop_duplicates().sort_values().reset_index(drop=True)

    def shift_date(d: pd.Timestamp, n_shift: int) -> pd.Timestamp:
        idx_arr = np.where(all_dates.values == np.datetime64(d))[0]
        if len(idx_arr) == 0:
            return d
        idx = int(idx_arr[0])
        idx2 = min(len(all_dates) - 1, idx + n_shift)
        return all_dates.iloc[idx2]

    valid_start = shift_date(train_end, horizon_days)
    test_start = shift_date(valid_end, horizon_days)

    train_parts = []
    valid_parts = []
    test_parts = []

    print(f"Target: {target_col}")
    print(f"Train <= {train_end.date()}")
    print(f"Valid  > {valid_start.date()} and <= {valid_end.date()}")
    print(f"Test   > {test_start.date()}")
    print(f"Embargo approx trading days: {horizon_days}")

    for rg in range(pf.num_row_groups):
        chunk = pf.read_row_group(rg, columns=cols).to_pandas()

        if chunk.empty:
            continue

        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk = chunk.dropna(subset=[target_col])

        if chunk.empty:
            continue

        chunk[target_col] = pd.to_numeric(chunk[target_col], errors="coerce")
        chunk = chunk.dropna(subset=[target_col])

        if chunk.empty:
            continue

        train = chunk[chunk["date"] <= train_end]
        valid = chunk[(chunk["date"] > valid_start) & (chunk["date"] <= valid_end)]
        test = chunk[chunk["date"] > test_start]

        # Per-row-group cap to avoid accumulating too much.
        if not train.empty:
            train_parts.append(train)
        if not valid.empty:
            valid_parts.append(valid)
        if not test.empty:
            test_parts.append(test)

        if (rg + 1) % 20 == 0:
            print(f"  row_group {rg+1}/{pf.num_row_groups}")

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    valid_df = pd.concat(valid_parts, ignore_index=True) if valid_parts else pd.DataFrame()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()

    train_df = downsample_df(train_df, max_train, random_state)
    valid_df = downsample_df(valid_df, max_valid, random_state + 1)
    test_df = downsample_df(test_df, max_test, random_state + 2)

    return train_df, valid_df, test_df


def make_balanced_sample_weight(y: pd.Series) -> np.ndarray:
    y = y.astype(int).values
    n = len(y)
    pos = max(1, int((y == 1).sum()))
    neg = max(1, int((y == 0).sum()))

    w_pos = n / (2.0 * pos)
    w_neg = n / (2.0 * neg)

    return np.where(y == 1, w_pos, w_neg).astype(float)


def precision_at_k(y_true: np.ndarray, prob: np.ndarray, k: int) -> float:
    if len(y_true) == 0:
        return np.nan

    k = min(k, len(y_true))
    idx = np.argsort(prob)[::-1][:k]

    return float(y_true[idx].mean())


def evaluate_split(name: str, df: pd.DataFrame, feature_cols: list[str], target_col: str, model, top_ks: list[int]) -> dict:
    if df.empty:
        return {
            f"{name}_rows": 0,
            f"{name}_positive_rate": np.nan,
        }

    X = df[feature_cols]
    y = df[target_col].astype(int).values

    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)

    out = {}
    out[f"{name}_rows"] = len(df)
    out[f"{name}_positive_rate"] = float(y.mean())
    out[f"{name}_accuracy"] = float(accuracy_score(y, pred))
    out[f"{name}_precision_05"] = float(precision_score(y, pred, zero_division=0))
    out[f"{name}_recall_05"] = float(recall_score(y, pred, zero_division=0))

    try:
        out[f"{name}_roc_auc"] = float(roc_auc_score(y, prob))
    except Exception:
        out[f"{name}_roc_auc"] = np.nan

    try:
        out[f"{name}_avg_precision"] = float(average_precision_score(y, prob))
    except Exception:
        out[f"{name}_avg_precision"] = np.nan

    for k in top_ks:
        out[f"{name}_precision_at_{k}"] = precision_at_k(y, prob, k)

    out[f"{name}_prob_mean"] = float(np.mean(prob))
    out[f"{name}_prob_median"] = float(np.median(prob))

    return out


def build_model(cfg: dict):
    mcfg = cfg["model"]

    clf = HistGradientBoostingClassifier(
        max_iter=int(mcfg["max_iter"]),
        learning_rate=float(mcfg["learning_rate"]),
        max_leaf_nodes=int(mcfg["max_leaf_nodes"]),
        l2_regularization=float(mcfg["l2_regularization"]),
        random_state=int(mcfg["random_state"]),
    )

    # HistGradientBoosting handles NaNs, but we still use median imputation for safer portability.
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", clf),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase7b_general_smoke_config.yaml")
    ap.add_argument("--target", default=None)
    args = ap.parse_args()

    cfg = load_yaml(Path(args.config))

    dataset_path = Path(cfg["input"]["ml_dataset"])
    feature_list_path = Path(cfg["input"]["feature_list"])
    target_list_path = Path(cfg["input"]["target_list"])

    model_dir = Path(cfg["output"]["model_dir"])
    pred_dir = Path(cfg["output"]["prediction_dir"])
    results_path = Path(cfg["output"]["results_csv"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    for p in [model_dir, pred_dir, results_path.parent, summary_path.parent, checkpoint_path.parent]:
        p.mkdir(parents=True, exist_ok=True)

    feature_cols = read_list(feature_list_path)
    available_targets = set(read_list(target_list_path))

    targets = [args.target] if args.target else cfg["targets"]
    targets = [t for t in targets if t in available_targets]

    if not targets:
        raise RuntimeError("No valid targets selected.")

    train_end, valid_end = get_split_dates(dataset_path, cfg)

    top_ks = [int(x) for x in cfg["metrics"]["top_k"]]

    all_results = []

    for target_col in targets:
        horizon_days = parse_horizon_days(target_col, cfg)

        train_df, valid_df, test_df = collect_split_data(
            dataset_path=dataset_path,
            feature_cols=feature_cols,
            target_col=target_col,
            train_end=train_end,
            valid_end=valid_end,
            horizon_days=horizon_days,
            cfg=cfg,
        )

        print()
        print(f"Data sizes for {target_col}")
        print("train:", train_df.shape)
        print("valid:", valid_df.shape)
        print("test :", test_df.shape)

        if train_df.empty or valid_df.empty or test_df.empty:
            print(f"WARNING: empty split for {target_col}, skipping")
            continue

        y_train = train_df[target_col].astype(int)

        print("Train positive rate:", y_train.mean())
        print("Valid positive rate:", valid_df[target_col].astype(int).mean())
        print("Test positive rate :", test_df[target_col].astype(int).mean())

        model = build_model(cfg)
        sample_weight = make_balanced_sample_weight(y_train)

        print("Training model...")
        model.fit(train_df[feature_cols], y_train, model__sample_weight=sample_weight)

        result = {
            "target": target_col,
            "horizon_days": horizon_days,
            "model_type": cfg["model"]["type"],
            "feature_count": len(feature_cols),
        }

        result.update(evaluate_split("train", train_df, feature_cols, target_col, model, top_ks))
        result.update(evaluate_split("valid", valid_df, feature_cols, target_col, model, top_ks))
        result.update(evaluate_split("test", test_df, feature_cols, target_col, model, top_ks))

        all_results.append(result)

        model_path = model_dir / f"{target_col}_general_smoke.joblib"
        joblib.dump(
            {
                "model": model,
                "feature_cols": feature_cols,
                "target_col": target_col,
                "config": cfg,
                "result": result,
            },
            model_path,
        )

        print(f"Saved model: {model_path}")

        # Save test predictions for later inspection.
        prob = model.predict_proba(test_df[feature_cols])[:, 1]
        pred_out = test_df[["date", "ticker", target_col]].copy()
        pred_out = pred_out.rename(columns={target_col: "actual"})
        pred_out["pred_prob"] = prob
        pred_out = pred_out.sort_values("pred_prob", ascending=False)
        pred_path = pred_dir / f"{target_col}_test_predictions.csv"
        pred_out.to_csv(pred_path, index=False)
        print(f"Saved test predictions: {pred_path}")
        print()

    results = pd.DataFrame(all_results)

    if results.empty:
        raise RuntimeError("No models trained successfully.")

    results.to_csv(results_path, index=False)

    lines = []
    lines.append("Phase 7B Smoke General Model Summary")
    lines.append("====================================")
    lines.append(f"Models trained: {len(results)}")
    lines.append(f"Results CSV   : {results_path}")
    lines.append("")

    show_cols = [
        "target",
        "train_rows", "valid_rows", "test_rows",
        "train_positive_rate", "valid_positive_rate", "test_positive_rate",
        "valid_roc_auc", "test_roc_auc",
        "valid_avg_precision", "test_avg_precision",
        "valid_precision_at_100", "test_precision_at_100",
        "valid_precision_at_500", "test_precision_at_500",
    ]
    show_cols = [c for c in show_cols if c in results.columns]

    lines.append(results[show_cols].to_string(index=False))

    summary_path.write_text("\n".join(lines) + "\n")

    checkpoint_path.write_text(
        "Phase 7B smoke general model completed.\n"
        f"Models trained: {len(results)}\n"
        f"Results: {results_path}\n"
        f"Model dir: {model_dir}\n",
        encoding="utf-8",
    )

    print()
    print("PHASE7B_SMOKE_STATUS=OK")
    print(f"Results   : {results_path}")
    print(f"Summary   : {summary_path}")
    print(f"Model dir : {model_dir}")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
