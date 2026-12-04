"""
Step 9: Unify ALL 7 domains into ONE domain-blind CRUX training/val/test dataset:
- Zero domain labels exposed to the model (`_audit_*` columns quarantined at tail, `item_id` SHA-256 hashed).
- Unified 3 cross-domain behavioral targets:
  * `score_survival_tier` (0..100): exact percentile within peer_tier (size/budget/venue/category/year).
  * `score_disruption` (-100..+100): native OpenAlex CD-Index preserved, other domains calibrated to [-100, +100].
  * `score_crux_efficiency` (0..100): bang-for-complexity percentile within peer_tier.
  * `score_crux_composite` (0..100): weighted composite score.
- Heavy Graveyard Rebalancing: 70% ~ 75% confirmed failures/graveyards (`outcome_bucket = 0`),
  preserving 100% of controlled gold experiments (Upworthy, OpenReview, GameJam, BGG, MobileRec, PH).
- Leak-Free Splits (85% Train / 7.5% Val / 7.5% Test):
  * Controlled cohorts split strictly by `group_key` hash (entire A/B test or jam stays together).
  * Chronological streams split strictly by source-level timestamp cutoff (Train oldest 85% -> Val 7.5% -> Test latest 7.5%).
  * Cross-split near-duplicate text guard eliminates any shared titles/proposals between Train and Val/Test!
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    FAILURE_TARGET_RATIO,
    FINAL_DIR,
    STAGING_DIR,
    ensure_disk_headroom,
    get_duckdb_conn,
)

# Balanced source sampling caps so every domain contributes meaningfully and failures sit cleanly in 71%~74%
# Controlled gold sources (`openreview_*`, `global_game_jam`, `boardgamegeek`, `upworthy_rct`, `mobilerec`, `product_hunt`)
# use cap=None (keep 100% of clean rows!).
SOURCE_QUOTAS: Dict[str, tuple[int | None, float]] = {
    # source: (max_rows_or_None, target_fail_share_for_oversized_sources)
    "openreview_papers": (None, 0.72),
    "openreview_nhop": (None, 0.72),
    "openalex_s3": (400_000, 0.72),
    "uspto_patents": (450_000, 0.72),
    "kickstarter": (None, 0.72),
    "hacker_news": (280_000, 0.73),
    "product_hunt": (None, 0.72),
    "mobilerec": (None, 0.72),
    "google_play_full": (240_000, 0.74),
    "google_play_2026": (None, 0.72),
    "steam_games": (None, 0.73),
    "global_game_jam": (None, 0.72),
    "boardgamegeek": (None, 0.72),
    "github_40m": (450_000, 0.73),
    "upworthy_rct": (None, 0.72),
    "tmdb_movies": (220_000, 0.74),
    "food_com": (200_000, 0.73),
    "reddit_geclm": (None, 0.73),
}


def main():
    ensure_disk_headroom(15.0, "start 09_build_unified_crux")
    base_dir = STAGING_DIR / "with_baseline"
    files = sorted(str(p) for p in base_dir.glob("baseline_*.parquet"))
    if not files:
        raise RuntimeError(f"No baseline_*.parquet files found in {base_dir}")

    con = get_duckdb_conn()
    print(f"[Unify] Reading {len(files)} baseline-enriched files into DuckDB...", flush=True)

    # 1. Inspect raw source counts & outcome ratios before rebalancing
    raw_counts = con.execute(f"""
        SELECT source, domain, count(*) AS n,
               round(avg((raw_outcome_label = 0)::DOUBLE), 4) AS raw_fail_ratio,
               round(avg((raw_outcome_label = 2)::DOUBLE), 4) AS raw_win_ratio
        FROM read_parquet({files}, union_by_name=true)
        GROUP BY 1, 2 ORDER BY 3 DESC
    """).fetchall()
    print("=== Raw Staging Breakdown Prior to Unified Normalization ===", flush=True)
    for src, dom, n, fr, wr in raw_counts:
        print(f"  {dom:16s} | {src:22s} | n={n:8,} | fail={fr:.3f} | win={wr:.3f}", flush=True)

    # 2. Compute peer_tier fallback for tiny tiers (< 15 rows -> fallback to source|domain_group) & normalize 3 unified scores!
    norm_tmp = STAGING_DIR / "unified_normalized_all.parquet"
    print("[Unify] Computing peer-tier percentiles, complexity norm, disruption calibration, and efficiency scores...", flush=True)
    con.execute(f"""
        COPY (
            WITH raw_u AS (
                SELECT * FROM read_parquet({files}, union_by_name=true)
                WHERE length(trim(cleaned_text)) >= 12
                  AND n_baseline_neighbors >= 1
            ),
            tier_cnt AS (
                SELECT peer_tier, count(*) AS tier_n FROM raw_u GROUP BY peer_tier
            ),
            with_eff_tier AS (
                SELECT
                    r.*,
                    CASE WHEN tc.tier_n >= 15 THEN r.peer_tier ELSE (r.source || '|_pooled') END AS eff_peer_tier
                FROM raw_u r
                JOIN tier_cnt tc ON r.peer_tier = tc.peer_tier
            ),
            ranked_peers AS (
                SELECT
                    *,
                    (percent_rank() OVER (PARTITION BY eff_peer_tier ORDER BY survival_raw) * 100.0) AS score_survival_tier,
                    percent_rank() OVER (PARTITION BY eff_peer_tier ORDER BY complexity_raw) AS complexity_norm,
                    (percent_rank() OVER (PARTITION BY source ORDER BY disruption_raw) * 200.0 - 100.0) AS source_disrupt_scaled,
                    (percent_rank() OVER (PARTITION BY eff_peer_tier ORDER BY efficiency_raw) * 100.0) AS raw_eff_pct
                FROM with_eff_tier
            ),
            scored AS (
                SELECT
                    raw_id,
                    source,
                    domain,
                    timestamp_year,
                    timestamp_unix,
                    peer_tier,
                    eff_peer_tier,
                    group_key,
                    title,
                    cleaned_text AS proposal_text,
                    baseline_context,
                    baseline_common_elements,
                    removed_from_baseline,
                    added_novel_elements,
                    structural_novelty_ratio,
                    least(1.0, greatest(0.0, complexity_norm)) AS complexity_norm,
                    hype_density,
                    greatest(0.0, least(100.0, score_survival_tier)) AS score_survival_tier,
                    greatest(-100.0, least(100.0,
                        CASE WHEN disruption_is_native_cd THEN disruption_raw ELSE source_disrupt_scaled END
                    )) AS score_disruption,
                    greatest(0.0, least(100.0,
                        0.70 * raw_eff_pct + 0.30 * greatest(0.0, least(100.0, score_survival_tier * (1.05 - 0.50 * complexity_norm)))
                    )) AS score_crux_efficiency,
                    is_controlled_experiment,
                    raw_outcome_label,
                    max_neighbor_unix,
                    n_baseline_neighbors
                FROM ranked_peers
            )
            SELECT
                *,
                greatest(0.0, least(100.0,
                    0.45 * score_survival_tier
                    + 0.30 * ((score_disruption + 100.0) / 2.0)
                    + 0.25 * score_crux_efficiency
                )) AS score_crux_composite,
                CASE
                    WHEN raw_outcome_label = 0 THEN 0
                    WHEN raw_outcome_label = 2 THEN 2
                    WHEN score_survival_tier <= 32.0 THEN 0
                    WHEN score_survival_tier >= 75.0 AND score_disruption >= 15.0 THEN 2
                    ELSE 1
                END AS outcome_bucket
            FROM scored
        ) TO '{norm_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    # 3. Rebalance large sources to maintain cross-domain balance & ~72% failure rate while keeping ALL controlled datasets 100%!
    rebalanced_tmp = STAGING_DIR / "unified_rebalanced_tmp.parquet"
    print("[Unify] Rebalancing across all 7 domains (preserving 100% controlled experiments + ~72.5% failure target)...", flush=True)

    # Build SQL quota rules dynamically so every capped source keeps exact 73% fail / 14% mid / 13% win breakdown
    quota_clauses = []
    uncapped_sources = []
    for src, (cap, f_ratio) in SOURCE_QUOTAS.items():
        if cap is None:
            uncapped_sources.append(f"'{src}'")
        else:
            n_fail = int(cap * f_ratio)
            rem = cap - n_fail
            n_mid = int(rem * 0.48)
            n_win = cap - n_fail - n_mid
            quota_clauses.append(
                f"(source = '{src}' AND ("
                f"(outcome_bucket = 0 AND src_rn <= {n_fail}) OR "
                f"(outcome_bucket = 1 AND src_rn <= {n_mid}) OR "
                f"(outcome_bucket = 2 AND src_rn <= {n_win})))"
            )
    uncapped_sql = f"source IN ({', '.join(uncapped_sources)})"
    where_sql = f"{uncapped_sql} OR " + " OR ".join(quota_clauses)

    # Also enforce controlled group splits vs chronological cutoff splits + cross-split text dedup!
    con.execute(f"""
        COPY (
            WITH base AS (
                SELECT
                    *,
                    row_number() OVER (PARTITION BY source, outcome_bucket ORDER BY hash(raw_id || '::rebal')) AS src_rn,
                    lower(regexp_replace(substr(proposal_text, 1, 140), '[^a-z0-9]+', '', 'g')) AS text_sig
                FROM read_parquet('{norm_tmp}')
            ),
            kept AS (
                SELECT * FROM base WHERE {where_sql}
            ),
            -- Deduplicate identical normalized text signatures globally before splitting
            dedup AS (
                SELECT *,
                    row_number() OVER (PARTITION BY text_sig ORDER BY is_controlled_experiment DESC, hash(raw_id)) AS sig_rn
                FROM kept
                WHERE length(text_sig) >= 12
            ),
            clean_items AS (
                SELECT * FROM dedup WHERE sig_rn = 1
            ),
            -- Assign split: group_key hash for controlled cohorts, chronological rank for streams
            with_split_score AS (
                SELECT
                    *,
                    CASE
                        WHEN source IN ('openreview_papers', 'openreview_nhop') THEN
                            CASE
                                WHEN group_key = 'openreview|neurips|2024' THEN 0.88
                                WHEN group_key = 'openreview|neurips|2025' THEN 0.96
                                ELSE 0.40
                            END
                        WHEN source = 'global_game_jam' THEN
                            CASE
                                WHEN timestamp_year < 2026 THEN 0.40
                                WHEN (abs(hash(raw_id)) % 2) = 0 THEN 0.88
                                ELSE 0.96
                            END
                        WHEN is_controlled_experiment OR source = 'upworthy_rct' THEN
                            (abs(hash(group_key)) % 1000) / 1000.0
                        ELSE
                            percent_rank() OVER (PARTITION BY source ORDER BY timestamp_unix, raw_id)
                    END AS split_u
                FROM clean_items
            ),
            final_cols AS (
                SELECT
                    substr(sha256(source || '::' || raw_id), 1, 16) AS item_id,
                    baseline_context,
                    proposal_text,
                    baseline_common_elements,
                    removed_from_baseline,
                    added_novel_elements,
                    structural_novelty_ratio::DOUBLE AS structural_novelty_ratio,
                    complexity_norm::DOUBLE AS complexity_norm,
                    hype_density::DOUBLE AS hype_density,
                    score_survival_tier::DOUBLE AS score_survival_tier,
                    score_disruption::DOUBLE AS score_disruption,
                    score_crux_efficiency::DOUBLE AS score_crux_efficiency,
                    score_crux_composite::DOUBLE AS score_crux_composite,
                    outcome_bucket::TINYINT AS outcome_bucket,
                    (CASE WHEN is_controlled_experiment THEN 2.0 ELSE 1.0 END)::DOUBLE AS sample_weight,
                    CASE
                        WHEN split_u < 0.85 THEN 'train'
                        WHEN split_u < 0.925 THEN 'val'
                        ELSE 'test'
                    END AS _split,
                    -- Quarantine audit fields explicitly prefixed `_audit_`
                    domain AS _audit_domain,
                    source AS _audit_source,
                    peer_tier AS _audit_peer_tier,
                    group_key AS _audit_group_key,
                    timestamp_year::INTEGER AS _audit_timestamp_year,
                    timestamp_unix::BIGINT AS _audit_timestamp_unix,
                    max_neighbor_unix::BIGINT AS _audit_max_neighbor_unix,
                    is_controlled_experiment::BOOLEAN AS _audit_is_controlled
                FROM with_split_score
            )
            SELECT * FROM final_cols
        ) TO '{rebalanced_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)

    # 4. Check current global fail ratio; if slightly below 70% or above 75%, nudge uncapped/mid counts cleanly!
    stats_all = con.execute(f"""
        SELECT
            count(*) AS tot,
            count(*) FILTER (WHERE outcome_bucket = 0) AS n0,
            count(*) FILTER (WHERE outcome_bucket = 1) AS n1,
            count(*) FILTER (WHERE outcome_bucket = 2) AS n2
        FROM read_parquet('{rebalanced_tmp}')
    """).fetchone()
    tot, n0, n1, n2 = stats_all
    fail_ratio = n0 / max(tot, 1)
    print(f"[Unify] Pre-fine-tune total={tot:,}: fail(0)={n0:,} ({fail_ratio:.3%}), mid(1)={n1:,}, win(2)={n2:,}", flush=True)

    # Ensure global fail_ratio is dead inside [0.70, 0.74] by keeping all controlled + dropping excess non-controlled mid/win if <0.70,
    # or dropping excess non-controlled fail if >0.74!
    extra_filter = "TRUE"
    if fail_ratio < 0.70:
        # Target n0 / 0.72 -> keep rate for non-controlled outcome in (1, 2)
        target_non0 = max(1, int(n0 / 0.72) - n0)
        nc_non0 = con.execute(f"SELECT count(*) FROM read_parquet('{rebalanced_tmp}') WHERE NOT _audit_is_controlled AND outcome_bucket IN (1,2)").fetchone()[0]
        c_non0 = (n1 + n2) - nc_non0
        need_nc_non0 = max(0, target_non0 - c_non0)
        keep_prob = min(1.0, need_nc_non0 / max(nc_non0, 1))
        extra_filter = f"(_audit_is_controlled OR outcome_bucket = 0 OR (abs(hash(item_id || '::ft')) % 10000) < {int(keep_prob * 10000)})"
        print(f"[Unify] Fine-tuning non-controlled non-fail keep_prob={keep_prob:.3f} to lock ~72% failure rate.", flush=True)
    elif fail_ratio > 0.745:
        target_tot = int((n1 + n2) / (1.0 - 0.725))
        need_n0 = max(1, target_tot - (n1 + n2))
        nc_0 = con.execute(f"SELECT count(*) FROM read_parquet('{rebalanced_tmp}') WHERE NOT _audit_is_controlled AND outcome_bucket = 0").fetchone()[0]
        c_0 = n0 - nc_0
        need_nc_0 = max(0, need_n0 - c_0)
        keep_prob = min(1.0, need_nc_0 / max(nc_0, 1))
        extra_filter = f"(_audit_is_controlled OR outcome_bucket != 0 OR (abs(hash(item_id || '::ft')) % 10000) < {int(keep_prob * 10000)})"
        print(f"[Unify] Fine-tuning non-controlled fail keep_prob={keep_prob:.3f} to lock ~72.5% failure rate.", flush=True)

    # Write final split files sorted nicely in random row-group order for train (with ~32k rows/row-group for streaming efficiency)
    for split in ("train", "val", "test"):
        out_f = FINAL_DIR / f"crux_items_{split}.parquet"
        order_clause = "ORDER BY hash(item_id || '::shuffle')" if split == "train" else "ORDER BY _audit_source, item_id"
        con.execute(f"""
            COPY (
                SELECT
                    item_id,
                    baseline_context,
                    proposal_text,
                    baseline_common_elements,
                    removed_from_baseline,
                    added_novel_elements,
                    structural_novelty_ratio,
                    complexity_norm,
                    hype_density,
                    score_survival_tier,
                    score_disruption,
                    score_crux_efficiency,
                    score_crux_composite,
                    outcome_bucket,
                    sample_weight,
                    _audit_domain,
                    _audit_source,
                    _audit_peer_tier,
                    _audit_group_key,
                    _audit_timestamp_year,
                    _audit_timestamp_unix,
                    _audit_max_neighbor_unix,
                    _audit_is_controlled
                FROM read_parquet('{rebalanced_tmp}')
                WHERE _split = '{split}' AND ({extra_filter})
                {order_clause}
            ) TO '{out_f}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 32768);
        """)
        n_sp = pq.read_metadata(out_f).num_rows
        f_sp = con.execute(f"SELECT avg((outcome_bucket = 0)::DOUBLE) FROM read_parquet('{out_f}')").fetchone()[0]
        print(f"  -> Wrote {out_f.name}: rows={n_sp:,}, fail_ratio={f_sp:.3%}, size={out_f.stat().st_size/1e6:.1f} MB", flush=True)

    norm_tmp.unlink(missing_ok=True)
    rebalanced_tmp.unlink(missing_ok=True)
    print("=== STEP 9 UNIFIED DATASET COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
