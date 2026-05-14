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


def canonical_zone(zone: str, suffix: str = "_THR") -> str:
    zone = str(zone)
    if zone.endswith(suffix):
        return zone[: -len(suffix)]
    return zone


def zone_direction(zone: str) -> str:
    zone = str(zone)
    if zone.startswith("UP_"):
        return "UP"
    if zone.startswith("DOWN_"):
        return "DOWN"
    return "UNKNOWN"


def move_size_score(zone: str) -> float:
    z = canonical_zone(zone)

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
    z = canonical_zone(zone)

    if z in {"UP_0_3", "DOWN_0_3"}:
        return "small_0_3"

    if "20_PLUS" in z:
        return "20plus"

    if "15_PLUS" in z:
        return "15plus"

    if "10_PLUS" in z:
        return "10plus"

    if "5_PLUS" in z:
        return "5plus"

    return "other"


def min_hit_for_zone(zone: str, cfg: dict) -> float:
    f = cfg["filters"]
    fam = zone_family(zone)

    if fam == "small_0_3":
        return float(f["min_small_zone_hit_rate"])

    if fam in {"10plus", "15plus", "20plus"}:
        return float(f["min_10plus_hit_rate"])

    if fam == "5plus":
        return float(f["min_5plus_hit_rate"])

    return 0.50


def deduplicate_reliability(rel: pd.DataFrame) -> pd.DataFrame:
    rel = rel.copy()

    rel["canonical_zone"] = rel["zone"].map(canonical_zone)
    rel["is_thr_alias"] = rel["zone"].astype(str).str.endswith("_THR").astype(int)

    rel["canonical_key"] = (
        rel["ticker"].astype(str)
        + "|"
        + rel["horizon"].astype(str)
        + "|"
        + rel["canonical_zone"].astype(str)
    )

    # Prefer non-_THR row if duplicated.
    rel = rel.sort_values(
        ["canonical_key", "is_thr_alias", "reliability_score", "hit_rate", "positive_count"],
        ascending=[True, True, False, False, False],
    )

    out = rel.drop_duplicates(subset=["canonical_key"], keep="first").copy()

    out["zone"] = out["canonical_zone"]
    out["direction"] = out["zone"].map(zone_direction)
    out["move_size_score_v2"] = out["zone"].map(move_size_score)

    out = out.drop(columns=["canonical_key", "canonical_zone", "is_thr_alias"], errors="ignore")

    return out.reset_index(drop=True)


def prefilter_for_stability(rel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    include_decisions = set(cfg["groups"]["include_decisions"])

    f = cfg["filters"]

    work = rel.copy()

    work["pre_min_hit"] = work["zone"].map(lambda z: min_hit_for_zone(z, cfg))

    mask = (
        work["decision"].astype(str).isin(include_decisions)
        & (work["positive_count"] >= int(f["min_positive_count_for_pool"]))
        & (work["valid_count"] >= int(f["min_valid_count_for_pool"]))
        & (work["lift_over_global"] >= float(f["min_lift_over_global"]))
        & (work["hit_rate"] >= work["pre_min_hit"])
    )

    out = work[mask].copy()

    # Keep only strongest rows before expensive recent-stability scan.
    out = out.sort_values(
        ["reliability_score", "hit_rate", "lift_over_global", "positive_count"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    max_rows = int(cfg.get("prefilter", {}).get("max_rows_for_stability", 8000))
    if len(out) > max_rows:
        out = out.head(max_rows).copy()

    out["row_id"] = np.arange(len(out), dtype=int)

    return out


def compute_recent_stats_low_memory(cands: pd.DataFrame, zone_path: Path, cfg: dict) -> pd.DataFrame:
    """
    Memory-safe:
    Read only needed columns for one (horizon, zone) group at a time.
    Do NOT load full zone_labels.parquet.
    """
    cands = cands.copy()

    for name in cfg["recent_windows"].keys():
        cands[f"{name}_valid_count_v2"] = 0
        cands[f"{name}_hit_rate_v2"] = np.nan
        cands[f"{name}_avg_return_v2"] = np.nan

    cands["recent_3m_drop"] = np.nan
    cands["recent_stability_pass"] = False

    if cands.empty:
        return cands

    grouped = cands.groupby(["horizon", "zone"], sort=False)

    for (horizon, zone), gmeta in grouped:
        label_col = f"label_{horizon}_{zone}"
        ret_col = f"future_return_{horizon}"

        cols = ["date", "ticker", label_col, ret_col]

        print(f"[stability] reading columns for {horizon} {zone}")

        try:
            z = pd.read_parquet(zone_path, columns=cols)
        except Exception as e:
            print(f"WARNING: failed reading {label_col}: {e}")
            continue

        keep_tickers = set(gmeta["ticker"].astype(str).tolist())

        z["ticker"] = z["ticker"].astype(str)
        z = z[z["ticker"].isin(keep_tickers)].copy()

        if z.empty:
            continue

        z["date"] = pd.to_datetime(z["date"])
        z[label_col] = pd.to_numeric(z[label_col], errors="coerce")
        z[ret_col] = pd.to_numeric(z[ret_col], errors="coerce")
        z = z.dropna(subset=[label_col, ret_col])
        z = z.sort_values(["ticker", "date"])

        ticker_to_rowids = (
            gmeta.groupby("ticker")["row_id"]
            .apply(list)
            .to_dict()
        )

        for ticker, gt in z.groupby("ticker", sort=False):
            rowids = ticker_to_rowids.get(ticker, [])
            if not rowids:
                continue

            stats = {}

            for name, n in cfg["recent_windows"].items():
                recent = gt.tail(int(n))

                if len(recent) == 0:
                    stats[f"{name}_valid_count_v2"] = 0
                    stats[f"{name}_hit_rate_v2"] = np.nan
                    stats[f"{name}_avg_return_v2"] = np.nan
                else:
                    stats[f"{name}_valid_count_v2"] = int(len(recent))
                    stats[f"{name}_hit_rate_v2"] = float(recent[label_col].mean())
                    stats[f"{name}_avg_return_v2"] = float(recent[ret_col].mean())

            for rid in rowids:
                idx = cands.index[cands["row_id"] == rid]
                if len(idx) == 0:
                    continue

                i = idx[0]
                for k, v in stats.items():
                    cands.at[i, k] = v

                hist_hit = float(cands.at[i, "hit_rate"])
                recent_3m_hit = stats.get("last_3m_hit_rate_v2", np.nan)
                recent_3m_count = int(stats.get("last_3m_valid_count_v2", 0))

                if pd.isna(recent_3m_hit):
                    cands.at[i, "recent_3m_drop"] = np.nan
                    cands.at[i, "recent_stability_pass"] = False
                else:
                    drop = hist_hit - float(recent_3m_hit)
                    cands.at[i, "recent_3m_drop"] = drop

                    cands.at[i, "recent_stability_pass"] = bool(
                        recent_3m_count >= int(cfg["filters"]["min_recent_3m_count"])
                        and drop <= float(cfg["filters"]["max_allowed_3m_hit_rate_drop"])
                    )

        del z

    return cands


def compute_pool_score(df: pd.DataFrame, cfg: dict) -> pd.Series:
    w = cfg["score_weights"]

    reliability = pd.to_numeric(df["reliability_score"], errors="coerce").fillna(0.0)
    hit = pd.to_numeric(df["hit_rate"], errors="coerce").fillna(0.0)
    lift = pd.to_numeric(df["lift_over_global"], errors="coerce").fillna(0.0).clip(lower=0.0)
    recent = pd.to_numeric(df["last_3m_hit_rate_v2"], errors="coerce").fillna(0.0)
    move = pd.to_numeric(df["move_size_score_v2"], errors="coerce").fillna(0.0)

    return (
        float(w["reliability_score"]) * reliability
        + float(w["hit_rate"]) * hit
        + float(w["lift_over_global"]) * lift
        + float(w["recent_3m_hit_rate"]) * recent
        + float(w["move_size_score"]) * move
    )


def choose_pool(stability: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = stability.copy()

    work["pool_pass"] = work["recent_stability_pass"] == True
    passed = work[work["pool_pass"]].copy()

    # If too strict, fallback to rows with enough recent samples and decent recent hit.
    if passed.empty:
        print("WARNING: strict pool filter empty. Applying fallback.")
        passed = work[
            (work["last_3m_valid_count_v2"] >= int(cfg["filters"]["min_recent_3m_count"]))
            & (work["last_3m_hit_rate_v2"].fillna(0.0) >= 0.50)
        ].copy()

    passed["pool_score"] = compute_pool_score(passed, cfg)

    passed = passed.sort_values(
        ["pool_score", "reliability_score", "hit_rate", "lift_over_global", "positive_count"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)

    max_zones = int(cfg["candidate_pool"]["max_zones_per_ticker"])
    top_n = int(cfg["candidate_pool"]["top_n_tickers"])

    selected_zones = passed.groupby("ticker", group_keys=False).head(max_zones).copy()

    best = (
        passed.sort_values(
            ["ticker", "pool_score", "reliability_score", "hit_rate"],
            ascending=[True, False, False, False],
        )
        .drop_duplicates(subset=["ticker"], keep="first")
        .sort_values(["pool_score", "reliability_score", "hit_rate"], ascending=[False, False, False])
        .head(top_n)
        .reset_index(drop=True)
    )

    best.insert(0, "refine_rank", range(1, len(best) + 1))

    return best, selected_zones


def write_summary(dedup: pd.DataFrame, pre: pd.DataFrame, stability: pd.DataFrame, pool: pd.DataFrame, path: Path) -> None:
    lines = []
    lines.append("Phase 6.5 Candidate Pool Summary")
    lines.append("================================")
    lines.append(f"Dedup reliability rows       : {len(dedup)}")
    lines.append(f"Rows sent to stability scan  : {len(pre)}")
    lines.append(f"Stability rows               : {len(stability)}")
    lines.append(f"Selected pool tickers        : {len(pool)}")
    lines.append("")

    if not stability.empty:
        lines.append("Recent stability pass counts")
        lines.append("----------------------------")
        lines.append(stability["recent_stability_pass"].value_counts(dropna=False).to_string())
        lines.append("")

    if not pool.empty:
        lines.append("Direction counts")
        lines.append("----------------")
        lines.append(pool["direction"].value_counts(dropna=False).to_string())
        lines.append("")

        lines.append("Decision counts")
        lines.append("---------------")
        lines.append(pool["decision"].value_counts(dropna=False).to_string())
        lines.append("")

        lines.append("Top 30 candidate pool")
        lines.append("---------------------")

        cols = [
            "refine_rank", "ticker", "horizon", "zone", "decision",
            "hit_rate", "positive_count", "valid_count",
            "lift_over_global", "last_3m_hit_rate_v2",
            "recent_3m_drop", "pool_score",
        ]

        for _, r in pool.head(30)[cols].iterrows():
            lines.append(
                f"{int(r['refine_rank']):>3d} "
                f"{r['ticker']:>8s} {r['horizon']:>3s} {r['zone']:>14s} "
                f"{r['decision']:>20s} "
                f"hit={float(r['hit_rate']):.3f} "
                f"cnt={int(r['positive_count'])}/{int(r['valid_count'])} "
                f"lift={float(r['lift_over_global']):+.3f} "
                f"recent3m={float(r['last_3m_hit_rate_v2']):.3f} "
                f"drop={float(r['recent_3m_drop']):+.3f} "
                f"score={float(r['pool_score']):.3f}"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase65_candidate_pool_config.yaml")
    parser.add_argument("--top-n", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(Path(args.config))

    if "prefilter" not in cfg:
        cfg["prefilter"] = {"max_rows_for_stability": 8000}

    if args.top_n is not None:
        cfg["candidate_pool"]["top_n_tickers"] = int(args.top_n)

    baseline_path = Path(cfg["input"]["baseline_reliability"])
    zone_path = Path(cfg["input"]["zone_labels"])

    dedup_path = Path(cfg["output"]["dedup_reliability"])
    stability_path = Path(cfg["output"]["stability"])
    pool_path = Path(cfg["output"]["candidate_pool"])
    tickers_path = Path(cfg["output"]["refine_tickers"])
    summary_path = Path(cfg["output"]["summary"])
    checkpoint_path = Path(cfg["output"]["checkpoint"])

    for p in [dedup_path, stability_path, pool_path, tickers_path, summary_path, checkpoint_path]:
        p.parent.mkdir(parents=True, exist_ok=True)

    print("Phase 6.5 candidate-pool upgrade: LOW MEMORY")
    print(f"Baseline reliability: {baseline_path}")
    print(f"Zone labels         : {zone_path}")

    rel = pd.read_csv(baseline_path)
    print(f"Loaded baseline rows: {len(rel):,}")

    dedup = deduplicate_reliability(rel)
    dedup.to_csv(dedup_path, index=False)
    print(f"Dedup rows          : {len(dedup):,}")

    pre = prefilter_for_stability(dedup, cfg)
    print(f"Rows for stability  : {len(pre):,}")

    if pre.empty:
        raise RuntimeError("No rows passed prefilter. Relax filters in configs/phase65_candidate_pool_config.yaml")

    stability = compute_recent_stats_low_memory(pre, zone_path, cfg)
    stability["pool_score"] = compute_pool_score(stability, cfg)

    stability = stability.sort_values(
        ["pool_score", "reliability_score", "hit_rate", "lift_over_global", "positive_count"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)

    stability.to_csv(stability_path, index=False)

    pool, selected_zones = choose_pool(stability, cfg)

    pool.to_csv(pool_path, index=False)

    selected_zone_path = Path("reports/phase65_selected_candidate_zones.csv")
    selected_zones.to_csv(selected_zone_path, index=False)

    tickers_path.write_text(
        "\n".join(pool["ticker"].astype(str).tolist()) + "\n",
        encoding="utf-8",
    )

    write_summary(dedup, pre, stability, pool, summary_path)

    checkpoint_path.write_text(
        "Phase 6.5 candidate pool completed with low-memory script.\n"
        f"Dedup reliability: {dedup_path}\n"
        f"Stability: {stability_path}\n"
        f"Candidate pool: {pool_path}\n"
        f"Refine tickers: {tickers_path}\n"
        f"Selected tickers: {len(pool)}\n",
        encoding="utf-8",
    )

    print()
    print("PHASE65_STATUS=OK")
    print(f"Dedup reliability : {dedup_path}")
    print(f"Stability         : {stability_path}")
    print(f"Candidate pool    : {pool_path}")
    print(f"Selected zones    : {selected_zone_path}")
    print(f"Refine tickers    : {tickers_path}")
    print(f"Summary           : {summary_path}")
    print(f"Checkpoint        : {checkpoint_path}")
    print()

    cols = [
        "refine_rank", "ticker", "horizon", "zone", "decision",
        "hit_rate", "positive_count", "valid_count",
        "lift_over_global",
        "last_3m_hit_rate_v2", "recent_3m_drop", "pool_score",
    ]
    cols = [c for c in cols if c in pool.columns]
    print(pool[cols].head(50).to_string(index=False))


if __name__ == "__main__":
    main()
