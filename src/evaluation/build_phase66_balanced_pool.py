#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_direction(x: str) -> str:
    x = str(x)
    if x.startswith("UP"):
        return "UP"
    if x.startswith("DOWN"):
        return "DOWN"
    return "UNKNOWN"


def category(row: pd.Series) -> str:
    decision = str(row.get("decision", ""))
    direction = str(row.get("direction", ""))

    if direction not in {"UP", "DOWN"}:
        direction = normalize_direction(str(row.get("zone", "")))

    zone = str(row.get("zone", ""))

    if "HIGH_VALUE" in decision:
        return "high_value_" + direction.lower()

    if "MEDIUM" in decision:
        return "medium_" + direction.lower()

    if "SMALL" in decision or zone in {"UP_0_3", "DOWN_0_3"}:
        return "small_" + direction.lower()

    if "WATCH_BIG" in decision:
        return "high_value_" + direction.lower()

    if "WATCH_MEDIUM" in decision:
        return "medium_" + direction.lower()

    if "WATCH_SMALL" in decision:
        return "small_" + direction.lower()

    return "other_" + direction.lower()


def basic_filter(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    f = cfg["filters"]
    out = df.copy()

    if bool(f.get("require_recent_stability_pass", True)):
        out = out[out["recent_stability_pass"] == True].copy()

    out = out[
        (out["positive_count"] >= int(f["min_positive_count"]))
        & (out["valid_count"] >= int(f["min_valid_count"]))
        & (out["lift_over_global"] >= float(f["min_lift_over_global"]))
    ].copy()

    return out


def compute_pool_score_if_missing(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "pool_score" not in out.columns:
        out["pool_score"] = (
            0.35 * out["reliability_score"].fillna(0)
            + 0.20 * out["hit_rate"].fillna(0)
            + 0.20 * out["lift_over_global"].fillna(0).clip(lower=0)
            + 0.15 * out["last_3m_hit_rate_v2"].fillna(0)
            + 0.10 * out.get("move_size_score_v2", 0)
        )

    return out


def pick_unique_tickers(
    source: pd.DataFrame,
    n: int,
    used_tickers: set[str],
) -> pd.DataFrame:
    if n <= 0 or source.empty:
        return source.head(0).copy()

    work = source[~source["ticker"].astype(str).isin(used_tickers)].copy()

    if work.empty:
        return work

    # Best row per ticker.
    best = (
        work.sort_values(
            ["ticker", "pool_score", "reliability_score", "hit_rate", "positive_count"],
            ascending=[True, False, False, False, False],
        )
        .drop_duplicates(subset=["ticker"], keep="first")
        .sort_values(
            ["pool_score", "reliability_score", "hit_rate", "lift_over_global", "positive_count"],
            ascending=[False, False, False, False, False],
        )
        .head(n)
        .copy()
    )

    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase66_balanced_pool_config.yaml")
    parser.add_argument("--target-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    if args.target_size is not None:
        cfg["pool"]["target_size"] = int(args.target_size)

    stability_path = Path(cfg["input"]["stability"])
    pool_path = Path(cfg["output"]["balanced_pool"])
    tickers_path = Path(cfg["output"]["balanced_tickers"])
    selected_zones_path = Path(cfg["output"]["selected_zones"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    for p in [pool_path, tickers_path, selected_zones_path, summary_path, checkpoint_path]:
        p.parent.mkdir(parents=True, exist_ok=True)

    print("Phase 6.6 balanced candidate pool")
    print(f"Input stability: {stability_path}")

    df = pd.read_csv(stability_path)
    df["ticker"] = df["ticker"].astype(str)

    if "direction" not in df.columns:
        df["direction"] = df["zone"].map(normalize_direction)

    df["balanced_category"] = df.apply(category, axis=1)
    df = compute_pool_score_if_missing(df)
    df = basic_filter(df, cfg)

    print(f"Rows after filter: {len(df):,}")
    print("Available categories:")
    print(df["balanced_category"].value_counts().to_string())

    target_size = int(cfg["pool"]["target_size"])
    quotas = cfg["quotas"]

    selected_parts = []
    used_tickers: set[str] = set()

    # Main quota pass.
    for cat, n in quotas.items():
        sub = df[df["balanced_category"] == cat].copy()
        pick = pick_unique_tickers(sub, int(n), used_tickers)

        if not pick.empty:
            selected_parts.append(pick)
            used_tickers.update(pick["ticker"].astype(str).tolist())

        print(f"Selected {len(pick):3d}/{int(n):3d} from {cat}")

    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else df.head(0).copy()

    # Fill remaining with best not-yet-used candidates.
    remaining_slots = target_size - len(selected)

    if remaining_slots > 0:
        rest = df[~df["ticker"].astype(str).isin(used_tickers)].copy()
        fill = pick_unique_tickers(rest, remaining_slots, used_tickers)

        if not fill.empty:
            selected = pd.concat([selected, fill], ignore_index=True)
            used_tickers.update(fill["ticker"].astype(str).tolist())

        print(f"Filled remaining slots: {len(fill)}")

    # Final sort by category then score, but keep good ranking.
    selected = selected.sort_values(
        ["pool_score", "reliability_score", "hit_rate", "lift_over_global", "positive_count"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)

    selected = selected.head(target_size).copy()
    selected.insert(0, "balanced_refine_rank", range(1, len(selected) + 1))

    selected.to_csv(pool_path, index=False)

    # selected_zones file: keep up to max_zones_per_ticker from filtered df for selected tickers.
    max_zones = int(cfg["pool"]["max_zones_per_ticker"])
    selected_tickers = set(selected["ticker"].astype(str).tolist())

    zones = (
        df[df["ticker"].astype(str).isin(selected_tickers)]
        .sort_values(
            ["ticker", "pool_score", "reliability_score", "hit_rate"],
            ascending=[True, False, False, False],
        )
        .groupby("ticker", group_keys=False)
        .head(max_zones)
        .reset_index(drop=True)
    )

    zones.to_csv(selected_zones_path, index=False)

    tickers_path.write_text(
        "\n".join(selected["ticker"].astype(str).tolist()) + "\n",
        encoding="utf-8",
    )

    lines = []
    lines.append("Phase 6.6 Balanced Candidate Pool Summary")
    lines.append("=========================================")
    lines.append(f"Input rows after filter : {len(df)}")
    lines.append(f"Selected tickers        : {len(selected)}")
    lines.append("")
    lines.append("Selected direction counts")
    lines.append("-------------------------")
    lines.append(selected["direction"].value_counts(dropna=False).to_string())
    lines.append("")
    lines.append("Selected category counts")
    lines.append("------------------------")
    lines.append(selected["balanced_category"].value_counts(dropna=False).to_string())
    lines.append("")
    lines.append("Selected decision counts")
    lines.append("------------------------")
    lines.append(selected["decision"].value_counts(dropna=False).to_string())
    lines.append("")
    lines.append("Top 40 balanced candidates")
    lines.append("--------------------------")

    cols = [
        "balanced_refine_rank", "ticker", "horizon", "zone", "decision",
        "balanced_category", "hit_rate", "positive_count", "valid_count",
        "lift_over_global", "last_3m_hit_rate_v2", "recent_3m_drop", "pool_score",
    ]
    cols = [c for c in cols if c in selected.columns]

    for _, r in selected.head(40)[cols].iterrows():
        lines.append(
            f"{int(r['balanced_refine_rank']):>3d} "
            f"{r['ticker']:>8s} {r['horizon']:>3s} {r['zone']:>14s} "
            f"{r['decision']:>20s} {r['balanced_category']:>16s} "
            f"hit={float(r['hit_rate']):.3f} "
            f"cnt={int(r['positive_count'])}/{int(r['valid_count'])} "
            f"lift={float(r['lift_over_global']):+.3f} "
            f"recent3m={float(r['last_3m_hit_rate_v2']):.3f} "
            f"score={float(r['pool_score']):.3f}"
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    checkpoint_path.write_text(
        "Phase 6.6 balanced candidate pool completed.\n"
        f"Balanced pool: {pool_path}\n"
        f"Balanced tickers: {tickers_path}\n"
        f"Selected zones: {selected_zones_path}\n"
        f"Selected tickers: {len(selected)}\n",
        encoding="utf-8",
    )

    print()
    print("PHASE66_STATUS=OK")
    print(f"Balanced pool    : {pool_path}")
    print(f"Balanced tickers : {tickers_path}")
    print(f"Selected zones   : {selected_zones_path}")
    print(f"Summary          : {summary_path}")
    print(f"Checkpoint       : {checkpoint_path}")
    print()
    print(selected[cols].head(100).to_string(index=False))


if __name__ == "__main__":
    main()
