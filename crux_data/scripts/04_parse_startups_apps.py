"""
Step 4: Parse Domain 3 (Startups, Tech Products & Mobile Apps) across 6 sources (ZERO LLM):
1. Kickstarter (`bitmorse` 203K + `james-burton` 108K, deduped):
   - Audits raw success rate vs real-world ~43% (Mine 1!).
   - Separates `staff_pick` pre-promotion & goal scale inside `peer_tier` (Mine 2!).
2. Hacker News & Show HN (`julien040` 872K + `open-index/hacker-news` 2024-2026 streams):
   - Preserves ALL `Show HN:` / `Launch HN:` launches + stratified stories (72% ignored 1-3pt graveyard).
3. Product Hunt (`lumalik` 21.7K + `product-hunt-graveyard-2026` 2.2K):
   - Combines upvotes/comments with real DNS/link dead-vs-alive mortality verdict!
4. MobileRec 19.3M user switches (`recmeapp/mobilerec` 4.2GB streamed in DuckDB):
   - Computes real net user category switching inflows (left <=3 star app -> switched to >=4 star same-category app!).
5. Google Play Store (`enesboz9` 2.3M full graveyard + `fliarbi` 2026 100K):
   - Preserves 0~100 install graveyard + separates indie 1-app devs from multi-app corporate publishers!
"""

from __future__ import annotations

import datetime
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    RAW_DIR,
    STAGING_DIR,
    clean_proposal_text,
    compute_hype_density,
    ensure_disk_headroom,
    extract_core_keywords,
    get_duckdb_conn,
    safe_json_dumps,
)

OUT_PATH = STAGING_DIR / "parsed_startups_apps.parquet"


def empty_buf() -> Dict[str, list]:
    return {
        "raw_id": [], "source": [], "domain": [], "timestamp_year": [], "timestamp_unix": [],
        "peer_tier": [], "group_key": [], "title": [], "raw_text": [], "cleaned_text": [],
        "elements_json": [], "complexity_raw": [], "hype_density": [],
        "survival_raw": [], "disruption_raw": [], "disruption_is_native_cd": [],
        "efficiency_raw": [], "is_controlled_experiment": [],
        "raw_outcome_label": [], "raw_metrics_json": [],
    }


def append_row(buf: Dict[str, list], **kw):
    for k in buf:
        buf[k].append(kw[k])


def unix_to_year(ts: Any, fallback: int = 2020) -> tuple[int, int]:
    try:
        v = int(float(ts))
        if v > 100_000_000:
            dt = datetime.datetime.fromtimestamp(v, tz=datetime.timezone.utc)
            return max(2005, min(2026, dt.year)), v
    except Exception:
        pass
    dt = datetime.datetime(fallback, 6, 15, tzinfo=datetime.timezone.utc)
    return fallback, int(dt.timestamp())


def norm_slug(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def goal_bucket(goal_usd: float) -> str:
    if goal_usd < 1500:
        return "micro"
    if goal_usd < 10_000:
        return "small"
    if goal_usd < 50_000:
        return "mid"
    return "large"


def parse_kickstarter(buf: Dict[str, list]) -> int:
    bm_path = RAW_DIR / "startups" / "kickstarter_bitmorse" / "kickstarter_2022-2021_unique_blurbs.csv"
    jb_glob = str(RAW_DIR / "startups" / "kickstarter_burton" / "data" / "*.parquet")

    con = get_duckdb_conn()
    print("[Kickstarter] Auditing & parsing bitmorse + james-burton...", flush=True)
    bm_df = con.execute(f"""
        SELECT id, name, blurb, category, country, goal, converted_pledged_amount,
               backers_count, launched_at, staff_pick, state, disable_communication, usd_pledged
        FROM read_csv_auto('{bm_path}', ignore_errors=true)
        WHERE name IS NOT NULL AND blurb IS NOT NULL AND length(trim(blurb)) >= 20
          AND lower(CAST(state AS VARCHAR)) IN ('1', '0', 'successful', 'failed', 'canceled')
    """).fetchdf()

    raw_succ_rate_bm = float(bm_df["state"].astype(str).str.lower().isin(["1", "successful", "true"]).mean()) if len(bm_df) else 0.0
    print(f"  [Audit KS-bitmorse] n={len(bm_df):,}, raw_success_rate={raw_succ_rate_bm:.3f}", flush=True)

    seen_names = set()
    added = 0
    for _, row in bm_df.iterrows():
        title = str(row["name"] or "").strip()
        blurb = str(row["blurb"] or "").strip()
        nkey = norm_slug(title)
        if not nkey or nkey in seen_names:
            continue
        seen_names.add(nkey)

        cat_full = str(row["category"] or "general").strip().lower()
        cat_top = cat_full.split("/")[0].strip() or "general"
        goal = max(1.0, float(row["goal"] or 1000.0))
        pledged = max(0.0, float(row["converted_pledged_amount"] or row["usd_pledged"] or 0.0))
        backers = max(0.0, float(row["backers_count"] or 0.0))
        yr, ux = unix_to_year(row["launched_at"], 2018)
        sp = bool(row["staff_pick"]) if pd.notna(row["staff_pick"]) else False
        is_win = str(row["state"]).lower() in ("1", "successful", "true")
        ratio = max(0.0, pledged / goal)

        # Tier separates platform-boosted staff_pick & goal scale!
        gb = goal_bucket(goal)
        peer_tier = f"ks|{cat_top}|{gb}|sp{int(sp)}|{yr}"

        surv = (40.0 if is_win else 0.0) + 6.0 * math.log1p(backers) + 12.0 * math.log1p(min(ratio, 50.0))
        disrupt = (2.5 * math.log1p(min(ratio, 30.0)) if is_win else -1.5) + (1.0 if (is_win and not sp) else 0.0)
        comp = 1.0 + 0.35 * math.log1p(goal / 1000.0) + 0.005 * len(blurb.split())
        eff = surv / max(comp, 1.0)

        if not is_win:
            outcome = 0
        elif ratio >= 2.0 or backers >= 150:
            outcome = 2
        else:
            outcome = 1

        raw_text = f"{title} ({cat_full}): {blurb}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 18:
            continue
        kws = extract_core_keywords(f"{title} {blurb}", max_k=12)
        elements = list(dict.fromkeys([f"cat:{cat_top}", f"sub:{cat_full}", f"goal:{gb}"] + kws))[:18]

        append_row(
            buf,
            raw_id=f"ks_bm_{row['id']}",
            source="kickstarter",
            domain="startup",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=peer_tier,
            group_key=f"ks|{cat_top}|{yr}",
            title=title[:300],
            raw_text=raw_text[:2000],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({
                "state": row["state"], "goal": goal, "pledged": pledged,
                "backers": backers, "staff_pick": sp, "ratio": round(ratio, 3),
            }),
        )
        added += 1

    # Add james-burton unique rows
    jb_df = con.execute(f"""
        SELECT name, "desc", keywords, goal, created_at, final_status
        FROM read_parquet('{jb_glob}')
        WHERE name IS NOT NULL AND "desc" IS NOT NULL AND length(trim("desc")) >= 20
    """).fetchdf()
    raw_succ_jb = float(jb_df["final_status"].mean()) if len(jb_df) else 0.0
    print(f"  [Audit KS-burton] n={len(jb_df):,}, raw_success_rate={raw_succ_jb:.3f}", flush=True)

    jb_added = 0
    for idx, row in jb_df.iterrows():
        title = str(row["name"] or "").strip()
        desc = str(row["desc"] or "").strip()
        nkey = norm_slug(title)
        if not nkey or nkey in seen_names:
            continue
        seen_names.add(nkey)

        goal = max(1.0, float(row["goal"] or 1000.0))
        gb = goal_bucket(goal)
        yr, ux = unix_to_year(row["created_at"], 2015)
        is_win = int(row["final_status"] or 0) == 1
        surv = (55.0 if is_win else 5.0) + (3.0 * math.log1p(goal / 1000.0) if is_win else 0.0)
        disrupt = 2.0 if is_win else -1.5
        comp = 1.0 + 0.35 * math.log1p(goal / 1000.0) + 0.005 * len(desc.split())
        eff = surv / max(comp, 1.0)
        outcome = 2 if is_win else 0

        raw_text = f"{title}: {desc}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 18:
            continue
        kws = extract_core_keywords(f"{title} {desc} {row['keywords'] or ''}", max_k=14)
        elements = list(dict.fromkeys([f"goal:{gb}"] + kws))[:18]

        append_row(
            buf,
            raw_id=f"ks_jb_{idx}_{nkey[:16]}",
            source="kickstarter",
            domain="startup",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"ks_jb|general|{gb}|{yr}",
            group_key=f"ks_jb|{yr}",
            title=title[:300],
            raw_text=raw_text[:2000],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({"final_status": int(is_win), "goal": goal}),
        )
        jb_added += 1

    print(f"[Kickstarter] Total deduped: bitmorse={added:,}, burton_unique={jb_added:,}", flush=True)
    return added + jb_added


def parse_hacker_news(buf: Dict[str, list]) -> int:
    con = get_duckdb_conn()
    julien_path = RAW_DIR / "startups" / "hn_posts" / "story.parquet"

    # Also stream 2024-2026 Show HN & stories from open-index/hacker-news (~2GB, processed year-by-year and cleaned!)
    hn_recent_dir = RAW_DIR / "startups" / "hn_recent"
    hn_recent_slim = STAGING_DIR / "hn_2024_2026_slim.parquet"
    if not hn_recent_slim.exists():
        hn_recent_dir.mkdir(parents=True, exist_ok=True)
        api = HfApi()
        all_files = api.list_repo_files("open-index/hacker-news", repo_type="dataset")
        recent_files = sorted(
            f for f in all_files
            if f.startswith(("data/2024/", "data/2025/", "data/2026/")) and f.endswith(".parquet")
        )
        print(f"[HN 2024-2026] Streaming {len(recent_files)} monthly parquet files...", flush=True)
        local_hn_parts: List[str] = []
        for rf in tqdm(recent_files, desc="DL HN 24-26"):
            lp = hf_hub_download(
                repo_id="open-index/hacker-news",
                filename=rf,
                repo_type="dataset",
                local_dir=str(hn_recent_dir),
            )
            local_hn_parts.append(lp)

        con.execute(f"""
            COPY (
                WITH stories AS (
                    SELECT
                        id::BIGINT AS id,
                        trim(title) AS title,
                        coalesce(text, '') AS text_body,
                        coalesce(url, '') AS url,
                        coalesce(score, 1)::DOUBLE AS score,
                        coalesce(epoch(time)::BIGINT, 1717000000) AS ts_unix,
                        coalesce("by", '') AS author,
                        coalesce(descendants, 0)::DOUBLE AS comments
                    FROM read_parquet({local_hn_parts}, union_by_name=true)
                    WHERE type = 1
                      AND title IS NOT NULL
                      AND length(trim(title)) >= 12
                      AND coalesce(dead, 0) = 0
                      AND coalesce(deleted, 0) = 0
                ),
                tagged AS (
                    SELECT *,
                        (lower(title) LIKE 'show hn:%' OR lower(title) LIKE 'launch hn:%' OR lower(title) LIKE 'ask hn:%') AS is_launch,
                        CASE
                            WHEN score <= 3 AND comments <= 1 THEN 0
                            WHEN score >= 80 OR comments >= 40 THEN 2
                            ELSE 1
                        END AS bucket
                    FROM stories
                ),
                sampled AS (
                    SELECT *,
                        row_number() OVER (PARTITION BY is_launch, bucket ORDER BY hash(id::VARCHAR || '::hn')) AS rn
                    FROM tagged
                )
                SELECT id, title, text_body, url, score, ts_unix, author, comments, is_launch, bucket
                FROM sampled
                WHERE is_launch = true
                   OR (bucket = 0 AND rn <= 100000)
                   OR (bucket = 1 AND rn <= 22000)
                   OR (bucket = 2 AND rn <= 22000)
            ) TO '{hn_recent_slim}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        shutil.rmtree(hn_recent_dir, ignore_errors=True)
        print(f"[HN 2024-2026] Extracted slim stories -> {hn_recent_slim.name}", flush=True)

    # Combine julien040 + recent slim, dedup by id, prioritizing ALL Show HN / Launch HN + 72% graveyard!
    combined = con.execute(f"""
        WITH j_stories AS (
            SELECT
                id::BIGINT AS id,
                trim(title) AS title,
                '' AS text_body,
                coalesce(url, '') AS url,
                coalesce(score, 1)::DOUBLE AS score,
                coalesce(time, 1600000000)::BIGINT AS ts_unix,
                coalesce(comments, 0)::DOUBLE AS comments,
                (lower(title) LIKE 'show hn:%' OR lower(title) LIKE 'launch hn:%') AS is_show,
                CASE
                    WHEN coalesce(score, 1) <= 3 AND coalesce(comments, 0) <= 1 THEN 0
                    WHEN coalesce(score, 1) >= 80 OR coalesce(comments, 0) >= 40 THEN 2
                    ELSE 1
                END AS bucket
            FROM read_parquet('{julien_path}')
            WHERE title IS NOT NULL AND length(trim(title)) >= 12
        ),
        j_sampled AS (
            SELECT *, row_number() OVER (PARTITION BY is_show, bucket ORDER BY hash(id::VARCHAR || '::hnj')) AS rn
            FROM j_stories
        ),
        j_keep AS (
            SELECT id, title, text_body, url, score, ts_unix, comments, is_show, bucket
            FROM j_sampled
            WHERE is_show = true
               OR (bucket = 0 AND rn <= 85000)
               OR (bucket = 1 AND rn <= 18000)
               OR (bucket = 2 AND rn <= 18000)
        ),
        r_keep AS (
            SELECT id, title, text_body, url, score, ts_unix, comments,
                   (lower(title) LIKE 'show hn:%' OR lower(title) LIKE 'launch hn:%') AS is_show,
                   bucket
            FROM read_parquet('{hn_recent_slim}')
        ),
        unioned AS (
            SELECT *, 1 AS prio FROM r_keep
            UNION ALL
            SELECT *, 0 AS prio FROM j_keep
        ),
        deduped AS (
            SELECT *, row_number() OVER (PARTITION BY id ORDER BY prio DESC) AS drn
            FROM unioned
        )
        SELECT id, title, text_body, url, score, ts_unix, comments, is_show, bucket
        FROM deduped WHERE drn = 1;
    """).fetchall()

    added = 0
    for hid, title, tbody, url, score, ts_unix, comments, is_show, bucket in tqdm(combined, desc="Parse HN"):
        yr, ux = unix_to_year(ts_unix, 2022)
        body_clean = clean_proposal_text(str(tbody or "")[:800], max_chars=700) if tbody else ""
        raw_text = f"{title}. {body_clean}".strip() if body_clean else title
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 12:
            continue

        surv = math.log1p(max(score, 0.0)) + 0.65 * math.log1p(max(comments, 0.0))
        # High comment-to-score engagement on Show HN signals genuine debate/utility
        disrupt = surv * (1.2 if is_show else 1.0) + (0.6 if comments >= 20 and score >= 30 else (-0.8 if score <= 2 else 0.0))
        comp = 1.0 + 0.12 * math.log1p(max(len(cleaned), 10))
        eff = surv / max(comp, 1.0)

        kws = extract_core_keywords(raw_text, max_k=14)
        elements = list(dict.fromkeys((["hn_type:show_hn"] if is_show else ["hn_type:story"]) + kws))[:18]

        append_row(
            buf,
            raw_id=f"hn_{hid}",
            source="hacker_news",
            domain="startup",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"hn|{'show' if is_show else 'story'}|{yr}",
            group_key="show_hn" if is_show else f"hn_story_{yr}",
            title=title[:300],
            raw_text=raw_text[:2000],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(bucket),
            raw_metrics_json=safe_json_dumps({"score": float(score), "comments": float(comments), "is_show": bool(is_show)}),
        )
        added += 1
    print(f"[Hacker News] Added {added:,} posts (incl. all Show HN).", flush=True)
    return added


def parse_product_hunt(buf: Dict[str, list]) -> int:
    ph_path = RAW_DIR / "startups" / "product_hunt" / "data" / "train-00000-of-00001-59a08e4706a68c0d.parquet"
    gy_path = RAW_DIR / "startups" / "ph_graveyard" / "ph-graveyard-2026.csv"
    df_ph = pd.read_parquet(ph_path)
    df_gy = pd.read_csv(gy_path)

    # Map dead vs alive verdicts from 2026 link-probe graveyard audit
    gy_map: Dict[str, tuple] = {}
    for _, r in df_gy.iterrows():
        k1 = norm_slug(r.get("name"))
        k2 = norm_slug(r.get("slug"))
        info = (str(r.get("verdict") or "").lower(), bool(r.get("isAI")), int(r.get("votesCount") or 0))
        if k1:
            gy_map[k1] = info
        if k2:
            gy_map[k2] = info

    added = 0
    for idx, row in df_ph.iterrows():
        title = str(row.get("title") or "").strip()
        tagline = str(row.get("tagline") or "").strip()
        if not title or not tagline or len(tagline) < 10:
            continue
        up_raw = str(row.get("upvotes") or "0").replace(",", "").strip()
        try:
            upvotes = max(0.0, float(up_raw))
        except Exception:
            upvotes = 0.0
        try:
            comments = max(0.0, float(str(row.get("number_of_comments") or "0").replace(",", "").strip() or 0))
        except Exception:
            comments = 0.0
        try:
            yr = int(row.get("year") or 2020)
        except Exception:
            yr = 2020
        _, ux = unix_to_year(None, fallback=yr)

        industry = str(row.get("industry") or "tech").strip().lower()
        ptype = str(row.get("product_type") or "saas").strip().lower()
        status_str = str(row.get("status") or "").lower()
        gy_info = gy_map.get(norm_slug(title))
        is_dead = ("down" in status_str or "dead" in status_str or "err" in status_str) or (gy_info is not None and gy_info[0] == "dead")

        raw_text = f"{title} ({industry} / {ptype}): {tagline}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 12:
            continue

        # Penalize dead-domain zombies vs sustained live products
        surv = (0.3 * math.log1p(upvotes) + math.log1p(comments)) - (4.0 if is_dead else 0.0)
        disrupt = (math.log1p(comments) - 0.1 * math.log1p(upvotes)) + (1.5 if not is_dead and upvotes >= 400 else -1.5)
        comp = 1.0 + 0.05 * len(tagline.split())
        eff = surv / max(comp, 1.0)

        if is_dead or upvotes < 60:
            outcome = 0
        elif upvotes >= 450 and comments >= 25 and not is_dead:
            outcome = 2
        else:
            outcome = 1

        kws = extract_core_keywords(f"{title} {tagline}", max_k=12)
        elements = list(dict.fromkeys([f"ind:{industry}", f"ptype:{ptype}"] + kws))[:16]

        append_row(
            buf,
            raw_id=f"ph_{idx}_{norm_slug(title)[:16]}",
            source="product_hunt",
            domain="startup",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"ph|{industry[:20]}|{yr}",
            group_key=f"ph|{industry[:20]}|{yr}",
            title=title[:300],
            raw_text=raw_text[:1500],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({"upvotes": upvotes, "comments": comments, "is_dead": is_dead}),
        )
        added += 1
    print(f"[Product Hunt] Added {added:,} products (joined w/ Graveyard).", flush=True)
    return added


def parse_apps_and_mobilerec(buf: Dict[str, list]) -> int:
    ensure_disk_headroom(18.0, "start MobileRec + PlayStore")
    con = get_duckdb_conn()
    mr_stats_path = STAGING_DIR / "mobilerec_app_stats.parquet"
    mr_meta_path = RAW_DIR / "apps" / "mobilerec" / "app_meta" / "app_meta.csv"

    # 1. Stream & aggregate MobileRec 19.3M user app-switch trajectories (4.21GB)
    if not mr_stats_path.exists():
        mr_raw_dir = RAW_DIR / "apps" / "mobilerec"
        print("[MobileRec] Downloading 4.21GB 19.3M-interaction sequence file...", flush=True)
        inter_path = hf_hub_download(
            repo_id="recmeapp/mobilerec",
            filename="interactions/mobilerec_final.csv",
            repo_type="dataset",
            local_dir=str(mr_raw_dir),
        )
        print("[MobileRec] Computing per-app user switch-in vs churn-out rates in DuckDB...", flush=True)
        con.execute(f"""
            COPY (
                WITH raw_mr AS (
                    SELECT
                        uid,
                        app_package,
                        app_category,
                        try_cast(rating AS DOUBLE) AS rating,
                        coalesce(try_cast(unix_timestamp AS DOUBLE), 0.0)::BIGINT AS ts
                    FROM read_csv_auto('{inter_path}', ignore_errors=true)
                    WHERE app_package IS NOT NULL AND uid IS NOT NULL
                ),
                seq AS (
                    SELECT
                        uid,
                        app_package,
                        app_category,
                        rating,
                        ts,
                        LAG(app_package) OVER (PARTITION BY uid ORDER BY ts) AS prev_app,
                        LAG(app_category) OVER (PARTITION BY uid ORDER BY ts) AS prev_cat,
                        LAG(rating) OVER (PARTITION BY uid ORDER BY ts) AS prev_rating
                    FROM raw_mr
                ),
                switches AS (
                    SELECT
                        app_package AS win_app,
                        prev_app AS lose_app
                    FROM seq
                    WHERE prev_app IS NOT NULL
                      AND prev_app != app_package
                      AND app_category = prev_cat
                      AND prev_rating <= 3.0
                      AND rating >= 4.0
                ),
                base_agg AS (
                    SELECT
                        app_package,
                        count(*) AS mr_interactions,
                        avg(rating) AS mr_avg_rating
                    FROM raw_mr
                    GROUP BY app_package
                ),
                in_agg AS (SELECT win_app AS app_package, count(*) AS switch_in FROM switches GROUP BY 1),
                out_agg AS (SELECT lose_app AS app_package, count(*) AS switch_out FROM switches GROUP BY 1)
                SELECT
                    b.app_package,
                    b.mr_interactions,
                    b.mr_avg_rating,
                    coalesce(i.switch_in, 0) AS switch_in,
                    coalesce(o.switch_out, 0) AS switch_out
                FROM base_agg b
                LEFT JOIN in_agg i ON b.app_package = i.app_package
                LEFT JOIN out_agg o ON b.app_package = o.app_package
            ) TO '{mr_stats_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        Path(inter_path).unlink(missing_ok=True)
        print(f"[MobileRec] Aggregated switching stats -> {mr_stats_path.name} (deleted 4.2GB raw CSV).", flush=True)

    # 2. Load MobileRec rich 10K apps with descriptions + switching flows
    mr_added = 0
    mr_joined = con.execute(f"""
        SELECT m.app_package, m.app_name, m.developer_name, m.app_category,
               m.description, m.num_reviews, m.price, m.avg_rating,
               coalesce(s.mr_interactions, 0) AS mr_inter,
               coalesce(s.switch_in, 0) AS sw_in,
               coalesce(s.switch_out, 0) AS sw_out
        FROM read_csv_auto('{mr_meta_path}', ignore_errors=true) m
        LEFT JOIN read_parquet('{mr_stats_path}') s ON m.app_package = s.app_package
        WHERE m.app_name IS NOT NULL AND m.description IS NOT NULL AND length(trim(m.description)) >= 30
    """).fetchall()

    def _to_float(val, default=0.0):
        if val is None:
            return default
        if isinstance(val, (int, float)):
            return default if (val != val) else float(val)
        s = str(val).replace(",", "").strip()
        if not s:
            return default
        try:
            v = float(s)
            return default if (v != v) else v
        except (TypeError, ValueError):
            return default

    seen_app_ids = set()
    for pkg, name, dev, cat, desc, nrev, price, avg_r, mr_inter, sw_in, sw_out in mr_joined:
        seen_app_ids.add(str(pkg))
        cat_clean = str(cat or "app").strip().lower()
        avg_rf = _to_float(avg_r, 3.5)
        nrev_f = max(0.0, _to_float(nrev, 0.0))
        mr_inter = max(0.0, _to_float(mr_inter, 0.0))
        sw_in_f = _to_float(sw_in, 0.0)
        sw_out_f = _to_float(sw_out, 0.0)
        net_switch = float(sw_in_f - sw_out_f)
        switch_ratio = (sw_in_f + 1.0) / (sw_in_f + sw_out_f + 2.0)

        raw_text = f"{name} ({cat_clean}): {desc}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 25:
            continue

        surv = 2.0 * (avg_rf - 3.0) + 0.5 * math.log1p(nrev_f + mr_inter) + 1.5 * math.copysign(math.log1p(abs(net_switch)), net_switch)
        disrupt = 4.0 * (switch_ratio - 0.5) + 0.8 * math.copysign(math.log1p(abs(net_switch)), net_switch)
        comp = 1.0 + 0.002 * min(len(cleaned), 2000)
        eff = surv / max(comp, 1.0)

        if net_switch < -5 or avg_rf < 3.5 or switch_ratio < 0.35:
            outcome = 0
        elif (net_switch >= 10 and avg_rf >= 4.2) or (switch_ratio >= 0.65 and sw_in_f >= 15):
            outcome = 2
        else:
            outcome = 1

        kws = extract_core_keywords(f"{name} {desc}", max_k=14)
        elements = list(dict.fromkeys([f"app_cat:{cat_clean}"] + kws))[:18]

        append_row(
            buf,
            raw_id=f"mr_{pkg}",
            source="mobilerec",
            domain="apps",
            timestamp_year=2022,
            timestamp_unix=unix_to_year(None, 2022)[1],
            peer_tier=f"apps_mr|{cat_clean[:24]}",
            group_key=f"apps|{cat_clean[:24]}",
            title=str(name)[:300],
            raw_text=raw_text[:2400],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({
                "avg_rating": avg_rf, "sw_in": int(sw_in_f), "sw_out": int(sw_out_f),
                "net_switch": int(net_switch), "nrev": nrev_f,
            }),
        )
        mr_added += 1

    # 3. Google Play 2.3M full catalog (INCLUDES 0~100 install graveyard!)
    gp_full_path = RAW_DIR / "apps" / "google_play_full" / "Google-Playstore.csv"
    print("[Google Play 2.3M] Extracting graveyard + winners with dev-size peer normalization...", flush=True)
    gp_rows = con.execute(f"""
        WITH raw_gp AS (
            SELECT
                "App Id" AS app_id,
                trim("App Name") AS title,
                coalesce("Category", 'General') AS category,
                coalesce(try_cast("Rating" AS DOUBLE), 0.0) AS rating,
                coalesce(try_cast("Rating Count" AS DOUBLE), 0.0) AS rating_cnt,
                coalesce(try_cast("Minimum Installs" AS DOUBLE), 0.0) AS min_inst,
                coalesce(try_cast("Free" AS BOOLEAN), true) AS is_free,
                coalesce(try_cast("Price" AS DOUBLE), 0.0) AS price,
                coalesce("Developer Id", 'solo') AS dev_id,
                coalesce("Size", '') AS app_size,
                coalesce(try_cast("Ad Supported" AS BOOLEAN), false) AS has_ads,
                coalesce(try_cast("In App Purchases" AS BOOLEAN), false) AS has_iap,
                coalesce(CAST("Released" AS VARCHAR), '') AS released
            FROM read_csv_auto('{gp_full_path}', ignore_errors=true)
            WHERE "App Name" IS NOT NULL AND length(trim("App Name")) >= 3
        ),
        dev_counts AS (
            SELECT dev_id, count(*) AS dev_apps FROM raw_gp GROUP BY dev_id
        ),
        enriched AS (
            SELECT r.*, dc.dev_apps,
                CASE
                    WHEN r.min_inst <= 100 AND r.rating_cnt <= 5 THEN 0
                    WHEN r.min_inst >= 100000 AND r.rating >= 4.1 AND r.rating_cnt >= 500 THEN 2
                    WHEN r.rating_cnt >= 20 AND r.rating < 3.0 THEN 0
                    ELSE 1
                END AS gp_bucket
            FROM raw_gp r
            JOIN dev_counts dc ON r.dev_id = dc.dev_id
        ),
        sampled AS (
            SELECT *,
                row_number() OVER (PARTITION BY gp_bucket ORDER BY hash(app_id || '::gp')) AS rn
            FROM enriched
        )
        SELECT app_id, title, category, rating, rating_cnt, min_inst, is_free, price,
               dev_apps, app_size, has_ads, has_iap, released, gp_bucket
        FROM sampled
        WHERE (gp_bucket = 0 AND rn <= 185000)
           OR (gp_bucket = 1 AND rn <= 35000)
           OR (gp_bucket = 2 AND rn <= 35000)
    """).fetchall()

    gp_added = 0
    yr_re = re.compile(r"(20[0-2]\d)")
    for row in tqdm(gp_rows, desc="Parse GPlay 2.3M"):
        app_id, title, cat, rating, rcnt, minst, is_free, price, dev_apps, app_size, has_ads, has_iap, released, gp_bucket = row
        if str(app_id) in seen_app_ids:
            continue
        seen_app_ids.add(str(app_id))
        m = yr_re.search(str(released or ""))
        yr = int(m.group(1)) if m else 2020
        _, ux = unix_to_year(None, yr)

        dev_tier = "corp_dev" if dev_apps >= 10 else ("mid_dev" if dev_apps >= 3 else "indie_dev")
        cat_clean = str(cat).strip().lower()
        free_str = "free" if is_free else "paid"
        monetization = "iap" if has_iap else ("ads" if has_ads else ("paid" if not is_free else "clean_free"))

        raw_text = f"{title} ({cat_clean} mobile app, {monetization}, package: {app_id})"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 12:
            continue

        surv = 0.6 * math.log1p(max(minst, 0.0)) + 0.4 * math.log1p(max(rcnt, 0.0)) + (1.5 * (rating - 3.0) if rcnt >= 10 else 0.0)
        disrupt = surv + (1.2 if (dev_tier == "indie_dev" and minst >= 100_000 and rating >= 4.2) else 0.0)
        comp = 1.0 + (0.3 if has_iap else 0.0) + (0.2 if has_ads else 0.0) + 0.1 * len(title.split())
        eff = surv / max(comp, 1.0)

        kws = extract_core_keywords(f"{title} {cat_clean} {str(app_id).replace('.', ' ')}", max_k=12)
        elements = list(dict.fromkeys([f"app_cat:{cat_clean}", f"mon:{monetization}", f"dev:{dev_tier}"] + kws))[:16]

        append_row(
            buf,
            raw_id=f"gp_{app_id}",
            source="google_play_full",
            domain="apps",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"gplay|{cat_clean[:20]}|{free_str}|{dev_tier}|{yr}",
            group_key=f"gplay|{cat_clean[:20]}|{yr}",
            title=str(title)[:300],
            raw_text=raw_text[:1000],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(title),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(gp_bucket),
            raw_metrics_json=safe_json_dumps({
                "min_installs": minst, "rating": rating, "rating_cnt": rcnt, "dev_apps": int(dev_apps),
            }),
        )
        gp_added += 1

    # 4. Also add fliarbi Google Play 2026 recent apps (~100K)
    gp26_path = RAW_DIR / "apps" / "google_play_2026" / "data" / "train.parquet"
    gp26_rows = con.execute(f"""
        SELECT app_id, title, genre, installs, score, ratings, reviews, free, price, contains_ads, offers_iap, released
        FROM read_parquet('{gp26_path}')
        WHERE title IS NOT NULL AND length(trim(title)) >= 3
    """).fetchall()
    gp26_added = 0
    for app_id, title, genre, installs, score, ratings, reviews, is_free, price, has_ads, has_iap, released in gp26_rows:
        if str(app_id) in seen_app_ids:
            continue
        seen_app_ids.add(str(app_id))
        inst_num = float(re.sub(r"[^0-9]", "", str(installs or "0")) or 0)
        sc = _to_float(score, 0.0)
        rev = max(0.0, _to_float(ratings if ratings is not None else reviews, 0.0))
        cat_clean = str(genre or "app").strip().lower()
        monet = "iap" if has_iap else ("ads" if has_ads else ("paid" if not is_free else "clean_free"))
        m = yr_re.search(str(released or ""))
        yr = int(m.group(1)) if m else 2025
        _, ux = unix_to_year(None, yr)

        raw_text = f"{title} ({cat_clean} app, {monet}, id: {app_id})"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 12:
            continue
        surv = 0.6 * math.log1p(inst_num) + 0.4 * math.log1p(rev) + (1.5 * (sc - 3.0) if rev >= 20 else 0.0)
        disrupt = surv
        comp = 1.0 + (0.3 if has_iap else 0.0) + (0.2 if has_ads else 0.0)
        eff = surv / max(comp, 1.0)
        outcome = 0 if (inst_num <= 5000 and rev < 25) else (2 if (inst_num >= 100_000 and sc >= 4.2) else 1)
        kws = extract_core_keywords(f"{title} {cat_clean} {str(app_id).replace('.', ' ')}", max_k=12)
        elements = list(dict.fromkeys([f"app_cat:{cat_clean}", f"mon:{monet}"] + kws))[:16]

        append_row(
            buf,
            raw_id=f"gp26_{app_id}",
            source="google_play_2026",
            domain="apps",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"gplay26|{cat_clean[:20]}|{'free' if is_free else 'paid'}|{yr}",
            group_key=f"gplay|{cat_clean[:20]}|{yr}",
            title=str(title)[:300],
            raw_text=raw_text[:1000],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(title),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=False,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({"installs": inst_num, "score": sc, "ratings": rev}),
        )
        gp26_added += 1

    print(f"[Apps] MobileRec={mr_added:,}, PlayFull={gp_added:,}, Play2026={gp26_added:,}", flush=True)
    return mr_added + gp_added + gp26_added


def main():
    ensure_disk_headroom(18.0, "start 04_parse_startups_apps")
    args = set(sys.argv[1:])
    run_stages = args if args else {"ks", "hn", "ph", "apps", "merge"}
    parts_dir = STAGING_DIR / "startups_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_map = {
        "ks": (parts_dir / "ks_part.parquet", parse_kickstarter),
        "hn": (parts_dir / "hn_part.parquet", parse_hacker_news),
        "ph": (parts_dir / "ph_part.parquet", parse_product_hunt),
        "apps": (parts_dir / "apps_part.parquet", parse_apps_and_mobilerec),
    }

    for name, (ppath, fn) in part_map.items():
        if name not in run_stages:
            continue
        if ppath.exists() and ppath.stat().st_size > 100_000:
            n_ex = pq.read_metadata(ppath).num_rows
            print(f"[04 SKIP {name}] Reusing cached {ppath.name} ({n_ex:,} rows)", flush=True)
            continue
        buf = empty_buf()
        fn(buf)
        ptmp = parts_dir / f"{name}_part.tmp.parquet"
        pq.write_table(pa.table(buf), ptmp, compression="zstd")
        ptmp.replace(ppath)
        del buf
        import gc
        gc.collect()

    if "merge" in run_stages:
        all_parts = [str(parts_dir / f"{k}_part.parquet") for k in ("ks", "hn", "ph", "apps")]
        missing = [p for p in all_parts if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"Missing startups/apps parts for merge: {missing}")
        con = get_duckdb_conn()
        out_tmp = STAGING_DIR / "parsed_startups_apps.tmp.parquet"
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet({all_parts}, union_by_name=true)
            ) TO '{out_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        out_tmp.replace(OUT_PATH)
        n_tot = pq.read_metadata(OUT_PATH).num_rows
        if n_tot > 300_000:
            shutil.rmtree(parts_dir, ignore_errors=True)
        print(f"=== STARTUPS & APPS COMPLETE: TOTAL={n_tot:,} -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
