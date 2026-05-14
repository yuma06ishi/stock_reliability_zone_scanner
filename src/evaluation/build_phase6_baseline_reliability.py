#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def zone_direction(zone: str) -> str:
    if zone.startswith("UP_"):
        return "UP"
    if zone.startswith("DOWN_"):
        return "DOWN"
    return "UNKNOWN"


def zone_move_size_score(zone: str) -> float:
    # Bigger zones are more valuable even if hit rate is lower.
    z = zone.replace("_THR", "")

    if "20_PLUS" in z:
        return 1.00
    if "15_PLUS" in z or "15_20" in z:
        return 0.85
    if "10_PLUS" in z or "10_15" in z:
        return 0.70
    if "5_PLUS" in z or "5_10" in z:
        return 0.50
    if "3_5" in z:
        return 0.30
    if "0_3" in z:
        return 0.15
    return 0.20


def zone_family(zone: str) -> str:
    z = zone.replace("_THR", "")

    if z in {"UP_0_3", "DOWN_0_3"}:
        return "exact_0_3"
    if "5_PLUS" in z:
        return "threshold_5_plus"
    if "10_PLUS" in z:
        return "threshold_10_plus"
    if "15_PLUS" in z:
        return "threshold_15_plus"
    if "20_PLUS" in z:
        return "threshold_20_plus"
    return "other_exact"


def get_min_count(zone: str, cfg: dict) -> int:
    fam = zone_family(zone)
    return int(cfg["minimum_counts"].get(fam, 15))


def get_target_hit_rate(zone: str, cfg: dict) -> float:
    fam = zone_family(zone)
    return float(cfg["target_hit_rates"].get(fam, 0.50))


def classify_zone(row: pd.Series) -> str:
    zone = row["zone"]
    hit_rate = float(row["hit_rate"])
    count = int(row["positive_count"])
    lift = float(row["lift_over_global"])
    pass_count = bool(row["pass_min_count"])
    pass_target = bool(row["pass_target_hit_rate"])

    if not pass_count:
        return "LOW_COUNT"

    if zone in {"UP_0_3", "DOWN_0_3"}:
        if pass_target and lift >= 0:
            return "RELIABLE_SMALL_" + zone_direction(zone)
        if hit_rate >= 0.80:
            return "WATCH_SMALL_" + zone_direction(zone)
        return "LOW_CONFIDENCE"

    z = zone.replace("_THR", "")

    if "10_PLUS" in z or "15_PLUS" in z or "20_PLUS" in z:
        if pass_target and lift >= 0.15:
            return "HIGH_VALUE_" + zone_direction(zone)
        if hit_rate >= 0.50 and lift >= 0.10:
            return "WATCH_BIG_" + zone_direction(zone)
        return "LOW_CONFIDENCE"

    if "5_PLUS" in z:
        if pass_target and lift >= 0.10:
            return "MEDIUM_" + zone_direction(zone)
        if hit_rate >= 0.65 and lift >= 0.05:
            return "WATCH_MEDIUM_" + zone_direction(zone)
        return "LOW_CONFIDENCE"

    if pass_target and lift >= 0.05:
        return "RELIABLE_EXACT_" + zone_direction(zone)

    return "LOW_CONFIDENCE"


def sample_count_score(n: int) -> float:
    # Smoothly approaches 1.0 around 80 samples.
    return float(min(1.0, np.log1p(max(n, 0)) / np.log1p(80)))


def recent_consistency_score(hit_rate: float, recent_hit_rate: float) -> float:
    if pd.isna(recent_hit_rate):
        return 0.0
    # Good if recent rate is close to or better than full historical rate.
    diff = recent_hit_rate - hit_rate
    return float(np.clip(0.5 + diff, 0.0, 1.0))


def compute_reliability_for_zone(
    df: pd.DataFrame,
    h: str,
    zone: str,
    cfg: dict,
    global_rate: float,
) -> list[dict]:
    label_col = f"label_{h}_{zone}"
    ret_col = f"future_return_{h}"

    if label_col not in df.columns or ret_col not in df.columns:
        return []

    rows = []
    recent_windows = cfg["recent_windows"]

    needed = ["ticker", "date", label_col, ret_col]
    sub_all = df[needed].copy()
    sub_all = sub_all.dropna(subset=[label_col, ret_col])
    sub_all[label_col] = pd.to_numeric(sub_all[label_col], errors="coerce")
    sub_all[ret_col] = pd.to_numeric(sub_all[ret_col], errors="coerce")
    sub_all = sub_all.dropna(subset=[label_col, ret_col])

    for ticker, g in sub_all.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()

        valid_count = len(g)
        positive_count = int(g[label_col].sum())

        if valid_count == 0:
            continue

        hit_rate = positive_count / valid_count

        pos = g[g[label_col] == 1]
        if not pos.empty:
            avg_return_when_hit = float(pos[ret_col].mean())
            median_return_when_hit = float(pos[ret_col].median())
        else:
            avg_return_when_hit = np.nan
            median_return_when_hit = np.nan

        avg_return_all = float(g[ret_col].mean())
        median_return_all = float(g[ret_col].median())
        worst_return_all = float(g[ret_col].min())
        best_return_all = float(g[ret_col].max())

        recent_stats = {}
        for name, n in recent_windows.items():
            recent = g.tail(int(n))
            if len(recent) > 0:
                recent_stats[f"{name}_valid_count"] = len(recent)
                recent_stats[f"{name}_hit_rate"] = float(recent[label_col].sum() / len(recent))
            else:
                recent_stats[f"{name}_valid_count"] = 0
                recent_stats[f"{name}_hit_rate"] = np.nan

        min_count = get_min_count(zone, cfg)
        target_hit_rate = get_target_hit_rate(zone, cfg)
        pass_min_count = positive_count >= min_count
        pass_target = hit_rate >= target_hit_rate

        lift = hit_rate - global_rate

        move_score = zone_move_size_score(zone)
        count_score = sample_count_score(positive_count)
        recent_score = recent_consistency_score(hit_rate, recent_stats.get("last_3m_hit_rate", np.nan))

        reliability_score = (
            0.35 * hit_rate
            + 0.25 * max(lift, 0.0)
            + 0.20 * move_score
            + 0.10 * count_score
            + 0.10 * recent_score
        )

        rows.append(
            {
                "ticker": ticker,
                "horizon": h,
                "zone": zone,
                "direction": zone_direction(zone),
                "zone_family": zone_family(zone),
                "valid_count": valid_count,
                "positive_count": positive_count,
                "hit_rate": hit_rate,
                "global_hit_rate": global_rate,
                "lift_over_global": lift,
                "target_hit_rate": target_hit_rate,
                "min_positive_count": min_count,
                "pass_min_count": pass_min_count,
                "pass_target_hit_rate": pass_target,
                "avg_return_all": avg_return_all,
                "median_return_all": median_return_all,
                "worst_return_all": worst_return_all,
                "best_return_all": best_return_all,
                "avg_return_when_hit": avg_return_when_hit,
                "median_return_when_hit": median_return_when_hit,
                "move_size_score": move_score,
                "sample_count_score": count_score,
                "recent_consistency_score": recent_score,
                "reliability_score": reliability_score,
                **recent_stats,
            }
        )

    return rows


def write_summary(reliability: pd.DataFrame, leaderboard: pd.DataFrame, path: Path) -> None:
    lines = []
    lines.append("Phase 6 Baseline Reliability Summary")
    lines.append("====================================")
    lines.append(f"Total ticker-horizon-zone rows : {len(reliability)}")
    lines.append(f"Leaderboard rows               : {len(leaderboard)}")
    lines.append("")

    if not reliability.empty:
        lines.append("Decision counts")
        lines.append("---------------")
        for decision, count in reliability["decision"].value_counts().head(30).items():
            lines.append(f"{decision}: {count}")
        lines.append("")

    if not leaderboard.empty:
        lines.append("Top 20 baseline candidate zones")
        lines.append("-------------------------------")
        cols = [
            "ticker", "horizon", "zone", "decision",
            "hit_rate", "positive_count", "valid_count",
            "global_hit_rate", "lift_over_global",
            "reliability_score",
        ]
        for _, r in leaderboard.head(20)[cols].iterrows():
            lines.append(
                f"{r['ticker']:>8s} {r['horizon']:>3s} {r['zone']:>16s} "
                f"{r['decision']:>22s} "
                f"hit={float(r['hit_rate']):.3f} "
                f"count={int(r['positive_count'])}/{int(r['valid_count'])} "
                f"global={float(r['global_hit_rate']):.3f} "
                f"lift={float(r['lift_over_global']):+.3f} "
                f"score={float(r['reliability_score']):.3f}"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline_phase6_config.yaml")
    parser.add_argument("--limit-tickers", type=int, default=None, help="Optional smoke-test ticker limit")
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    zone_path = Path(cfg["input"]["zone_labels"])
    reliability_path = Path(cfg["output"]["reliability"])
    leaderboard_path = Path(cfg["output"]["leaderboard"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    reliability_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    horizons = cfg["horizons"]
    zones = cfg["zones"]["exact"] + cfg["zones"]["threshold"]

    needed_cols = ["date", "ticker"]
    for h in horizons:
        needed_cols.append(f"future_return_{h}")
        for z in zones:
            needed_cols.append(f"label_{h}_{z}")

    print("Phase 6 baseline reliability")
    print(f"Input zone labels: {zone_path}")
    print("Loading zone labels...")
    df = pd.read_parquet(zone_path, columns=[c for c in needed_cols if c is not None])
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].astype(str)

    if args.limit_tickers is not None:
        keep = sorted(df["ticker"].unique().tolist())[: args.limit_tickers]
        df = df[df["ticker"].isin(keep)].copy()
        print(f"Smoke ticker limit: {len(keep)}")

    print(f"Rows   : {len(df):,}")
    print(f"Tickers: {df['ticker'].nunique():,}")
    print()

    # Global rates are natural all-stock baseline rates.
    global_rates = {}
    for h in horizons:
        for z in zones:
            col = f"label_{h}_{z}"
            if col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                global_rates[(h, z)] = float(s.mean()) if len(s) else np.nan

    all_rows = []
    for h in horizons:
        print(f"Processing horizon {h}")
        for z in zones:
            global_rate = global_rates.get((h, z), np.nan)
            if pd.isna(global_rate):
                continue
            rows = compute_reliability_for_zone(df, h, z, cfg, global_rate)
            all_rows.extend(rows)

    reliability = pd.DataFrame(all_rows)

    if reliability.empty:
        raise RuntimeError("No reliability rows were generated.")

    reliability["decision"] = reliability.apply(classify_zone, axis=1)

    # Sort all rows by project usefulness.
    reliability = reliability.sort_values(
        ["reliability_score", "hit_rate", "lift_over_global", "positive_count"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    reliability.to_csv(reliability_path, index=False)

    # Leaderboard should exclude low-count and low-confidence rows.
    leaderboard = reliability[
        (reliability["pass_min_count"] == True)
        & (reliability["decision"] != "LOW_CONFIDENCE")
        & (reliability["decision"] != "LOW_COUNT")
    ].copy()

    top_n = int(cfg["leaderboard"]["top_n"])
    leaderboard = leaderboard.head(top_n).copy()
    leaderboard.to_csv(leaderboard_path, index=False)

    write_summary(reliability, leaderboard, summary_path)

    if args.limit_tickers is None:
        checkpoint_path.write_text(
            "Phase 6 baseline reliability completed.\n"
            f"Reliability: {reliability_path}\n"
            f"Leaderboard: {leaderboard_path}\n"
            f"Rows: {len(reliability)}\n"
            f"Leaderboard rows: {len(leaderboard)}\n",
            encoding="utf-8",
        )
        checkpoint_used = checkpoint_path
    else:
        smoke_path = Path("checkpoints/CHECKPOINT_06_SMOKE_BASELINE_RELIABILITY_OK.txt")
        smoke_path.write_text(
            "Phase 6 smoke baseline reliability completed.\n"
            f"Ticker limit: {args.limit_tickers}\n"
            f"Reliability: {reliability_path}\n"
            f"Leaderboard: {leaderboard_path}\n"
            f"Rows: {len(reliability)}\n"
            f"Leaderboard rows: {len(leaderboard)}\n",
            encoding="utf-8",
        )
        checkpoint_used = smoke_path

    print()
    print("PHASE6_STATUS=OK")
    print(f"Reliability : {reliability_path}")
    print(f"Leaderboard : {leaderboard_path}")
    print(f"Summary     : {summary_path}")
    print(f"Checkpoint  : {checkpoint_used}")
    print()
    print("Decision counts:")
    print(reliability["decision"].value_counts().head(30).to_string())


if __name__ == "__main__":
    main()
