"""
Step 7: Parse Domain 6 & 7 (Content Experiments, Movies, Cooking & Reddit Communities) — ZERO LLM:
1. Upworthy Research Archive (OSF 4 files: exploratory, confirmatory, holdout, undeployed):
   - Controlled A/B/N RCTs on identical news stories (32K+ tests, 370M impressions, 5.7M clicks).
   - Computes exact CTR lift within each `clickability_test_id`!
2. TMDB Movies (`TMDB_movie_dataset_v11.csv`, 1.14M movies):
   - Separates budget tiers (indie low-budget vs blockbuster) + includes zero-revenue / ignored movie graveyard!
3. Food.com Recipes (`Karo8870` 490K parsed + `mr19/BITE_app_food_recipes` 522K full real ratings + `KingName1` steps):
   - Core efficiency metric: rating * log1p(reviews) divided by ingredient/step/time complexity!
4. Reddit HF GECLM (`HuggingFaceGECLM/REDDIT_submissions`):
   - Real historical submissions across 14 diverse subreddits, keeping ~70% low-engagement flops
     alongside mid/breakout discussions & builds!
"""

from __future__ import annotations

import datetime
import gc
import gzip
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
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

OUT_PATH = STAGING_DIR / "parsed_content_everyday.parquet"

REDDIT_SUBS = [
    "DIY", "programming", "technology", "boardgames", "Games",
    "science", "LifeProTips", "changemyview", "personalfinance",
    "EatCheapAndHealthy", "buildapc", "gadgets", "WritingPrompts",
    "explainlikeimfive",
]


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


def parse_iso_year_unix(s: Any, fallback: int = 2015) -> tuple[int, int]:
    if not s:
        dt = datetime.datetime(fallback, 6, 15, tzinfo=datetime.timezone.utc)
        return fallback, int(dt.timestamp())
    txt = str(s).strip()
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", txt)
    if m:
        try:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            dt = datetime.datetime(max(1950, min(2026, y)), max(1, min(12, mo)), max(1, min(28, d)), tzinfo=datetime.timezone.utc)
            return y, int(dt.timestamp())
        except Exception:
            pass
    m2 = re.search(r"(19\d\d|20[0-2]\d)", txt)
    if m2:
        y = int(m2.group(1))
        return y, int(datetime.datetime(y, 6, 15, tzinfo=datetime.timezone.utc).timestamp())
    return fallback, int(datetime.datetime(fallback, 6, 15, tzinfo=datetime.timezone.utc).timestamp())


def parse_upworthy(buf: Dict[str, list]) -> int:
    up_dir = RAW_DIR / "content" / "upworthy"
    frames = []
    for fname, tag in [
        ("exploratory.csv", "exploratory"),
        ("confirmatory.csv", "confirmatory"),
        ("holdout.csv", "holdout"),
        ("undeployed.csv", "undeployed"),
    ]:
        p = up_dir / fname
        df = pd.read_csv(p, low_memory=False)
        df["_split_tag"] = tag
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    # Deduplicate identical headline packages within the same test
    all_df["headline"] = all_df["headline"].fillna("").astype(str).str.strip()
    all_df["lede"] = all_df["lede"].fillna("").astype(str).str.strip()
    all_df["excerpt"] = all_df["excerpt"].fillna("").astype(str).str.strip()
    all_df["clickability_test_id"] = all_df["clickability_test_id"].fillna("").astype(str).str.strip()
    all_df["impressions"] = pd.to_numeric(all_df["impressions"], errors="coerce").fillna(0.0)
    all_df["clicks"] = pd.to_numeric(all_df["clicks"], errors="coerce").fillna(0.0)
    all_df = all_df[(all_df["headline"].str.len() >= 10) & (all_df["clickability_test_id"].str.len() >= 5)]
    all_df = all_df.drop_duplicates(subset=["clickability_test_id", "headline"], keep="first").reset_index(drop=True)

    # Filter tests with >=2 variants (including undeployed ones if test exists!)
    all_df["ctr"] = np.where(all_df["impressions"] >= 100, all_df["clicks"] / np.maximum(all_df["impressions"], 1.0), np.nan)
    test_stats = all_df.groupby("clickability_test_id").agg(
        n_vars=("headline", "count"),
        mean_ctr=("ctr", "mean"),
        std_ctr=("ctr", "std"),
        max_ctr=("ctr", "max"),
        min_ctr=("ctr", "min"),
    ).reset_index()
    all_df = pd.merge(all_df, test_stats, on="clickability_test_id", how="left")
    all_df = all_df[all_df["n_vars"] >= 2].copy()

    added = 0
    for idx, row in all_df.iterrows():
        tid = row["clickability_test_id"]
        hl = row["headline"]
        lede_clean = clean_proposal_text(row["lede"], max_chars=500)
        exc_clean = clean_proposal_text(row["excerpt"], max_chars=300)
        raw_text = f"{hl}"
        if lede_clean:
            raw_text += f" | Story context: {lede_clean}"
        elif exc_clean:
            raw_text += f" | Excerpt: {exc_clean}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 12:
            continue

        is_undep = row["_split_tag"] == "undeployed" or float(row["impressions"]) < 100
        ctr = float(row["ctr"]) if pd.notna(row["ctr"]) else 0.0
        mctr = float(row["mean_ctr"]) if pd.notna(row["mean_ctr"]) else 0.015
        sctr = float(row["std_ctr"]) if pd.notna(row["std_ctr"]) and float(row["std_ctr"]) > 1e-4 else 0.005
        lift = -1.5 if is_undep else (ctr - mctr) / sctr

        is_winner = str(row.get("winner", "")).lower() in ("true", "1", "t") or str(row.get("first_place", "")).lower() in ("true", "1", "t")
        yr, ux = parse_iso_year_unix(row.get("created_at"), 2014)

        surv = (-5.0 if is_undep else ctr * 1000.0) + (15.0 if is_winner else 0.0)
        disrupt = lift * 2.0 + (1.5 if is_winner else 0.0)
        comp = 1.0 + 0.05 * len(hl.split())
        eff = surv / max(comp, 1.0)

        if is_undep or (not is_winner and lift < -0.15):
            outcome = 0
        elif is_winner or lift >= 0.75:
            outcome = 2
        else:
            outcome = 1

        kws = extract_core_keywords(raw_text, max_k=14)
        elements = list(dict.fromkeys([f"hook_words:{len(hl.split())}"] + kws))[:16]

        append_row(
            buf,
            raw_id=f"up_{tid}_{idx}",
            source="upworthy_rct",
            domain="content",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"upworthy|{yr}",
            group_key=f"up_{tid}",
            title=hl[:300],
            raw_text=raw_text[:1500],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(hl),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=True,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({
                "impressions": float(row["impressions"]), "clicks": float(row["clicks"]),
                "ctr": round(ctr, 5), "lift": round(lift, 3), "winner": bool(is_winner), "undeployed": bool(is_undep),
            }),
        )
        added += 1
    print(f"[Upworthy RCT] Added {added:,} headline experiment variants.", flush=True)
    return added


def parse_tmdb(buf: Dict[str, list]) -> int:
    tmdb_path = RAW_DIR / "content" / "tmdb" / "TMDB_movie_dataset_v11.csv"
    con = get_duckdb_conn()
    print("[TMDB 1.14M] Selecting commercial ROI hits + ignored/flop movie graveyard...", flush=True)
    rows = con.execute(f"""
        WITH m AS (
            SELECT
                id,
                trim(title) AS title,
                trim(overview) AS overview,
                coalesce(genres, '') AS genres,
                coalesce(keywords, '') AS keywords,
                coalesce(CAST(release_date AS VARCHAR), '') AS release_date,
                coalesce(budget, 0)::DOUBLE AS budget,
                coalesce(revenue, 0)::DOUBLE AS revenue,
                coalesce(vote_average, 0.0)::DOUBLE AS vote_avg,
                coalesce(vote_count, 0.0)::DOUBLE AS vote_cnt,
                coalesce(runtime, 90.0)::DOUBLE AS runtime,
                coalesce(original_language, 'en') AS lang
            FROM read_csv_auto('{tmdb_path}', ignore_errors=true)
            WHERE overview IS NOT NULL AND length(trim(overview)) >= 35
              AND title IS NOT NULL AND length(trim(title)) >= 2
              AND adult IS NOT TRUE
              AND status = 'Released'
              AND original_language = 'en'
        ),
        tagged AS (
            SELECT *,
                try_cast(substr(CAST(release_date AS VARCHAR), 1, 4) AS INTEGER) AS rel_yr,
                CASE
                    WHEN (budget > 5000 AND revenue >= 1.8 * budget AND vote_avg >= 5.8 AND vote_cnt >= 15)
                      OR (vote_cnt >= 25 AND vote_avg >= 6.5) THEN 2
                    WHEN (budget > 50000 AND revenue < 0.7 * budget AND vote_cnt >= 10)
                      OR (vote_cnt <= 3 AND revenue = 0)
                      OR (vote_cnt >= 10 AND vote_avg < 5.2) THEN 0
                    ELSE 1
                END AS tmdb_bucket
            FROM m
        ),
        sampled AS (
            SELECT *,
                row_number() OVER (
                    PARTITION BY tmdb_bucket
                    ORDER BY (budget > 10000 AND revenue > 0) DESC, hash(id::VARCHAR || '::tmdb')
                ) AS rn
            FROM tagged
            WHERE rel_yr BETWEEN 1970 AND 2026
        )
        SELECT id, title, overview, genres, keywords, release_date, rel_yr, budget, revenue, vote_avg, vote_cnt, runtime, tmdb_bucket
        FROM sampled
        WHERE (tmdb_bucket = 0 AND rn <= 180000)
           OR (tmdb_bucket = 1 AND rn <= 40000)
           OR (tmdb_bucket = 2 AND rn <= 40000)
    """).fetchall()

    added = 0
    for mid, title, ov, genres_s, kw_s, rel_d, yr, budget, revenue, vavg, vcnt, runtime, bucket in tqdm(rows, desc="Parse TMDB"):
        budget = max(0.0, float(budget or 0.0))
        revenue = max(0.0, float(revenue or 0.0))
        vcnt = max(0.0, float(vcnt or 0.0))
        vavg = float(vavg or 0.0)

        g_list = [g.strip().lower() for g in str(genres_s).split(",") if g.strip()][:4]
        k_list = [k.strip().lower() for k in str(kw_s).split(",") if k.strip()][:10]
        primary_genre = g_list[0] if g_list else "drama"
        budget_tier = "zero_micro" if budget < 50_000 else ("indie" if budget < 5_000_000 else ("mid" if budget < 40_000_000 else "blockbuster"))
        decade = (int(yr) // 10) * 10
        _, ux = parse_iso_year_unix(rel_d, int(yr))

        raw_text = f"{title} ({', '.join(g_list) if g_list else 'film'}): {ov}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 25:
            continue

        roi_log = math.log1p(revenue) - math.log1p(max(budget, 10_000.0)) if (budget > 1000 or revenue > 0) else -1.5
        surv = 0.5 * math.log1p(vcnt) + (1.5 * (vavg - 5.5) if vcnt >= 10 else -2.0) + 1.2 * roi_log
        disrupt = (2.0 * roi_log if budget > 5000 and budget < 5_000_000 else 0.8 * roi_log) + (vavg - 6.0 if vcnt >= 30 else -1.0)
        comp = 1.0 + 0.35 * math.log1p(max(budget, 0.0) / 100_000.0) + 0.2 * len(g_list)
        eff = surv / max(comp, 1.0)

        kws_txt = extract_core_keywords(f"{title} {ov}", max_k=8)
        elements = list(dict.fromkeys([f"genre:{g}" for g in g_list] + [f"motif:{k}" for k in k_list[:6]] + kws_txt))[:18]

        append_row(
            buf,
            raw_id=f"tmdb_{mid}",
            source="tmdb_movies",
            domain="content",
            timestamp_year=int(yr),
            timestamp_unix=ux,
            peer_tier=f"tmdb|{primary_genre}|{budget_tier}|{decade}",
            group_key=f"tmdb|{primary_genre}|{decade}",
            title=str(title)[:300],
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
            raw_metrics_json=safe_json_dumps({"budget": budget, "revenue": revenue, "vavg": vavg, "vcnt": vcnt}),
        )
        added += 1
    print(f"[TMDB] Added {added:,} movies cleanly.", flush=True)
    return added


def _stream_bite_json_to_parquet(bite_gz: Path, raw_tmp: Path) -> int:
    dec = json.JSONDecoder()
    schema = pa.schema([
        ("lname", pa.string()),
        ("rating", pa.float64()),
        ("reviews", pa.float64()),
        ("b_steps", pa.int32()),
        ("b_ings", pa.int32()),
        ("b_mins", pa.float64()),
        ("b_ins", pa.string()),
    ])
    writer = pq.ParquetWriter(str(raw_tmp), schema, compression="zstd")
    batch: Dict[str, list] = {
        "lname": [], "rating": [], "reviews": [],
        "b_steps": [], "b_ings": [], "b_mins": [], "b_ins": [],
    }
    buf_s = ""
    pos = 0
    eof = False
    total = 0
    with gzip.open(bite_gz, "rt", encoding="utf-8", errors="replace") as f:
        while True:
            while not eof and (len(buf_s) - pos) < 524288:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    eof = True
                    break
                if pos > 0:
                    buf_s = buf_s[pos:]
                    pos = 0
                buf_s += chunk
            n = len(buf_s)
            while pos < n and buf_s[pos] in " \t\r\n,[":
                pos += 1
            if pos >= n:
                if eof:
                    break
                continue
            if buf_s[pos] == "]":
                break
            try:
                obj, next_pos = dec.raw_decode(buf_s, pos)
                pos = next_pos
            except json.JSONDecodeError:
                if eof:
                    break
                buf_s = buf_s[pos:]
                pos = 0
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf_s += chunk
                continue
            if isinstance(obj, dict):
                nm = str(obj.get("en") or obj.get("n") or "").strip().lower()
                if nm:
                    ins_l = obj.get("ins") if isinstance(obj.get("ins"), list) else []
                    ing_l = obj.get("ing") if isinstance(obj.get("ing"), list) else []
                    batch["lname"].append(nm)
                    batch["rating"].append(max(0.0, float(obj.get("r") or 0.0)))
                    batch["reviews"].append(max(0.0, float(obj.get("rc") or 0.0)))
                    batch["b_steps"].append(int(len(ins_l)))
                    batch["b_ings"].append(int(len(ing_l)))
                    batch["b_mins"].append(max(0.0, float(obj.get("tt") or 0.0)))
                    batch["b_ins"].append(". ".join(str(x).strip() for x in ins_l[:5] if x)[:500])
                    total += 1
                    if len(batch["lname"]) >= 50_000:
                        writer.write_table(pa.table(batch, schema=schema))
                        for k in batch:
                            batch[k].clear()
            if pos > 2 * 1024 * 1024:
                buf_s = buf_s[pos:]
                pos = 0
    if batch["lname"]:
        writer.write_table(pa.table(batch, schema=schema))
    writer.close()
    gc.collect()
    print(f"[Food.com BITE] Stream-decoded {total:,} recipes -> {raw_tmp.name}", flush=True)
    return total


def parse_food_com(buf: Dict[str, list]) -> int:
    parsed_csv = RAW_DIR / "food" / "foodcom_parsed" / "parsed_recipes.csv"
    king_glob = str(RAW_DIR / "food" / "foodcom_kingname" / "data" / "*.parquet")
    bite_cache = STAGING_DIR / "foodcom_bite_ratings.parquet"
    con = get_duckdb_conn()

    if not (bite_cache.exists() and bite_cache.stat().st_size > 1_000_000):
        bite_dir = RAW_DIR / "food" / "foodcom_bite"
        bite_dir.mkdir(parents=True, exist_ok=True)
        print("[Food.com BITE] Downloading mr19/BITE_app_food_recipes all_recipes.json.gz (164MB)...", flush=True)
        bite_gz = Path(hf_hub_download(
            repo_id="mr19/BITE_app_food_recipes",
            filename="all_recipes.json.gz",
            repo_type="dataset",
            local_dir=str(bite_dir),
        ))
        raw_tmp = STAGING_DIR / "foodcom_bite_raw_tmp.parquet"
        _stream_bite_json_to_parquet(bite_gz, raw_tmp)
        bite_tmp = STAGING_DIR / "foodcom_bite_ratings.tmp.parquet"
        con.execute(f"""
            COPY (
                SELECT
                    lname,
                    max(rating)::DOUBLE AS rating,
                    max(reviews)::DOUBLE AS reviews,
                    max(b_steps)::INTEGER AS b_steps,
                    max(b_ings)::INTEGER AS b_ings,
                    max(b_mins)::DOUBLE AS b_mins,
                    any_value(b_ins) AS b_ins
                FROM read_parquet('{raw_tmp}')
                GROUP BY lname
            ) TO '{bite_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        bite_tmp.replace(bite_cache)
        raw_tmp.unlink(missing_ok=True)
        shutil.rmtree(bite_dir, ignore_errors=True)
        print(f"[Food.com BITE] Cached deduped ratings -> {bite_cache.name} (deleted raw .json.gz)", flush=True)
    else:
        print(f"[Food.com BITE] Reusing cached {bite_cache.name}", flush=True)

    print("[Food.com] Joining Karo8870 parsed recipes INNER JOIN BITE 522K ratings + KingName1 steps...", flush=True)
    rows = con.execute(f"""
        WITH king AS (
            SELECT
                lower(trim(name)) AS lname,
                max(try_cast(n_steps AS DOUBLE)) AS k_steps,
                max(try_cast(n_ingredients AS DOUBLE)) AS k_ings,
                max(try_cast(minutes AS DOUBLE)) AS k_mins,
                any_value(CAST(steps AS VARCHAR)) AS k_steps_txt
            FROM read_parquet('{king_glob}')
            WHERE name IS NOT NULL
            GROUP BY 1
        ),
        parsed_base AS (
            SELECT
                trim(p.name) AS name,
                lower(trim(p.name)) AS lname,
                coalesce(p.cooking_time, 0)::DOUBLE + coalesce(p.preparation_time, 0)::DOUBLE AS tot_time,
                coalesce(CAST(p.created_at AS VARCHAR), '') AS created_at,
                coalesce(description, '') AS description,
                coalesce(RecipeCategory, 'general') AS category,
                coalesce(tags, '') AS tags,
                coalesce(k.k_steps_txt, b.b_ins, '') AS steps_raw,
                coalesce(ingredients, '') AS ings_raw,
                coalesce(b.rating, 0.0) AS rating,
                coalesce(b.reviews, 0.0) AS reviews,
                coalesce(k.k_steps, b.b_steps::DOUBLE) AS k_steps,
                coalesce(k.k_ings, b.b_ings::DOUBLE) AS k_ings,
                coalesce(k.k_mins, b.b_mins) AS k_mins
            FROM read_csv_auto('{parsed_csv}', ignore_errors=true) p
            INNER JOIN read_parquet('{bite_cache}') b ON lower(trim(p.name)) = b.lname
            LEFT JOIN king k ON lower(trim(p.name)) = k.lname
            WHERE p.name IS NOT NULL AND length(trim(p.name)) >= 4
              AND p.ingredients IS NOT NULL AND length(trim(p.ingredients)) >= 10
        ),
        bucketed AS (
            SELECT *,
                CASE
                    WHEN reviews = 0 OR (reviews >= 2 AND rating < 4.0) THEN 0
                    WHEN reviews >= 10 AND rating >= 4.5 THEN 2
                    ELSE 1
                END AS f_bucket
            FROM parsed_base
        ),
        sampled AS (
            SELECT *,
                row_number() OVER (PARTITION BY f_bucket ORDER BY (reviews > 0) DESC, hash(name || '::food')) AS rn
            FROM bucketed
        )
        SELECT name, tot_time, created_at, description, category, tags, steps_raw, ings_raw,
               rating, reviews, k_steps, k_ings, k_mins, f_bucket
        FROM sampled
        WHERE (f_bucket = 0 AND rn <= 150000)
           OR (f_bucket = 1 AND rn <= 35000)
           OR (f_bucket = 2 AND rn <= 25000)
    """).fetchall()

    added = 0
    for name, tot_time, created_at, desc, cat, tags_s, steps_s, ings_s, rating, reviews, k_steps, k_ings, k_mins, bucket in tqdm(rows, desc="Parse Food.com"):
        ing_names: List[str] = []
        try:
            parsed_ings = json.loads(ings_s)
            if isinstance(parsed_ings, list):
                ing_names = [str(x.get("name", "")).strip().lower() for x in parsed_ings if isinstance(x, dict) and x.get("name")]
        except Exception:
            pass
        if not ing_names:
            ing_names = extract_core_keywords(ings_s, max_k=12)

        step_list: List[str] = []
        s_str = str(steps_s or "").strip()
        if s_str:
            if s_str.startswith("c("):
                step_list = [x.strip() for x in re.findall(r'"([^"]{4,})"', s_str) if not x.startswith("http")]
            elif s_str.startswith("["):
                try:
                    import ast
                    ps = ast.literal_eval(s_str)
                    if isinstance(ps, list):
                        step_list = [str(s).strip() for s in ps if not str(s).startswith("http")]
                except Exception:
                    step_list = [s_str[:400]] if not s_str.startswith("http") else []
            else:
                step_list = [s_str[:500]] if not s_str.startswith("http") else []

        n_ings = int(k_ings) if (k_ings and k_ings > 0) else max(len(ing_names), 2)
        n_steps = int(k_steps) if (k_steps and k_steps > 0) else max(len(step_list), 2)
        mins = float(k_mins) if (k_mins and k_mins > 0) else float(tot_time or 30.0)
        mins = max(2.0, min(mins, 1440.0))

        reviews = max(0.0, float(reviews or 0.0))
        rating = max(0.0, float(rating or 0.0))

        yr, ux = parse_iso_year_unix(created_at, 2010)
        cat_clean = str(cat or "general").strip().lower()
        steps_preview = ". ".join(step_list[:5])[:500]
        raw_text = f"{name} ({cat_clean}). Ingredients ({n_ings}): {', '.join(ing_names[:14])}. {clean_proposal_text(desc, 350)}"
        if steps_preview:
            raw_text += f" Steps ({n_steps}, {int(mins)}m): {steps_preview}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 25:
            continue

        comp = 0.35 * n_ings + 0.30 * n_steps + 0.45 * math.log1p(mins)
        surv = (rating if reviews > 0 else 2.5) * math.log1p(reviews)
        eff = surv / max(math.log1p(max(comp, 0.5)), 0.7)
        disrupt = eff - (0.3 * max(0, n_ings - 10))

        final_bucket = int(bucket)
        if final_bucket == 1 and n_ings <= 6 and reviews >= 8 and rating >= 4.7:
            final_bucket = 2

        kws = extract_core_keywords(f"{name} {desc}", max_k=8)
        elements = list(dict.fromkeys([f"ing:{i}" for i in ing_names[:12]] + [f"cat:{cat_clean}"] + kws))[:20]

        append_row(
            buf,
            raw_id=f"food_{added}_{abs(hash(name)) % 10000000}",
            source="food_com",
            domain="everyday_cooking",
            timestamp_year=yr,
            timestamp_unix=ux,
            peer_tier=f"food|{cat_clean[:24]}",
            group_key=f"food|{cat_clean[:24]}",
            title=str(name)[:300],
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
            raw_outcome_label=final_bucket,
            raw_metrics_json=safe_json_dumps({
                "rating": rating, "reviews": reviews,
                "n_ings": n_ings, "n_steps": n_steps, "mins": mins,
            }),
        )
        added += 1
    print(f"[Food.com] Added {added:,} joined recipes.", flush=True)
    return added


def collect_reddit_geclm(buf: Dict[str, list]) -> int:
    cache_path = STAGING_DIR / "reddit_geclm_cache.parquet"
    posts_rows: List[Dict[str, Any]] = []
    if cache_path.exists() and cache_path.stat().st_size > 1_000_000:
        print(f"[Reddit GECLM] Reusing cached {cache_path.name}", flush=True)
        posts_rows = pq.read_table(cache_path).to_pylist()
    else:
        print(f"[Reddit GECLM] Fetching stratified submissions across {len(REDDIT_SUBS)} HF subreddits...", flush=True)
        api = HfApi()
        repo_files = [
            f for f in api.list_repo_files("HuggingFaceGECLM/REDDIT_submissions", repo_type="dataset")
            if f.startswith("data/") and f.endswith(".parquet")
        ]
        con = get_duckdb_conn()
        rd_tmp_dir = RAW_DIR / "content" / "reddit_tmp"
        rd_tmp_dir.mkdir(parents=True, exist_ok=True)
        subs_cache_dir = STAGING_DIR / "content_parts" / "reddit_subs"
        subs_cache_dir.mkdir(parents=True, exist_ok=True)

        for sub in REDDIT_SUBS:
            sub_pq = subs_cache_dir / f"{sub}.parquet"
            if sub_pq.exists() and sub_pq.stat().st_size > 5_000:
                sub_cached = pq.read_table(sub_pq).to_pylist()
                posts_rows.extend(sub_cached)
                print(f"  r/{sub}: reused {len(sub_cached):,} cached posts (running total {len(posts_rows):,})", flush=True)
                continue

            sub_cands = sorted(f for f in repo_files if f.startswith(f"data/{sub}-"))
            if not sub_cands:
                print(f"  [WARN] No parquet shard found for r/{sub}", flush=True)
                continue
            shards_to_try = [sub_cands[0]]
            sub_rows: List[Dict[str, Any]] = []
            seen_sub_ids = set()

            for idx_try, fname in enumerate(shards_to_try):
                try:
                    lp = Path(hf_hub_download(
                        repo_id="HuggingFaceGECLM/REDDIT_submissions",
                        filename=fname,
                        repo_type="dataset",
                        local_dir=str(rd_tmp_dir),
                    ))
                    qrows = con.execute(f"""
                        WITH base AS (
                            SELECT
                                CAST(id AS VARCHAR) AS id,
                                '{sub}' AS subreddit,
                                try_cast(created_utc AS BIGINT) AS created_utc,
                                trim(title) AS title,
                                CASE
                                    WHEN selftext IS NULL OR trim(selftext) IN ('', '[deleted]', '[removed]') THEN ''
                                    ELSE substr(trim(selftext), 1, 1500)
                                END AS selftext,
                                coalesce(try_cast(score AS BIGINT), 0) AS sc,
                                coalesce(try_cast(num_comments AS BIGINT), 0) AS nc
                            FROM read_parquet('{lp}')
                            WHERE title IS NOT NULL
                              AND length(trim(title)) >= 15
                              AND try_cast(created_utc AS BIGINT) BETWEEN 1262304000 AND 1767225600
                              AND (selftext IS NULL OR trim(selftext) != '[removed]')
                        ),
                        tagged AS (
                            SELECT *,
                                CASE
                                    WHEN sc <= 3 AND nc <= 2 THEN 0
                                    WHEN sc >= 50 OR nc >= 30 THEN 2
                                    ELSE 1
                                END AS rb
                            FROM base
                        ),
                        sampled AS (
                            SELECT *, row_number() OVER (PARTITION BY rb ORDER BY hash(id || '::geclm')) AS rn
                            FROM tagged
                        )
                        SELECT id, subreddit, created_utc, title, selftext, sc AS score, nc AS num_comments
                        FROM sampled
                        WHERE (rb = 0 AND rn <= 5200)
                           OR (rb = 1 AND rn <= 1100)
                           OR (rb = 2 AND rn <= 1100)
                    """).fetchall()
                    for pid, sname, ts_u, t_txt, b_txt, sc_v, nc_v in qrows:
                        spid = str(pid)
                        if spid in seen_sub_ids:
                            continue
                        seen_sub_ids.add(spid)
                        sub_rows.append({
                            "id": spid,
                            "subreddit": str(sname),
                            "created_utc": int(ts_u),
                            "title": str(t_txt),
                            "selftext": str(b_txt or ""),
                            "score": int(sc_v),
                            "num_comments": int(nc_v),
                        })
                    lp.unlink(missing_ok=True)
                    # If first shard had <500 recent posts (e.g. chronological old shard), also pull latest shard!
                    if idx_try == 0 and len(sub_rows) < 500 and len(sub_cands) > 1 and sub_cands[-1] not in shards_to_try:
                        shards_to_try.append(sub_cands[-1])
                except Exception as e:
                    print(f"  [WARN] Failed r/{sub} ({fname}): {e}", flush=True)

            if sub_rows:
                stmp = subs_cache_dir / f"{sub}.tmp.parquet"
                pq.write_table(pa.Table.from_pylist(sub_rows), stmp, compression="zstd")
                stmp.replace(sub_pq)
                posts_rows.extend(sub_rows)
            print(f"  r/{sub}: sampled {len(sub_rows):,} posts (running total {len(posts_rows):,})", flush=True)

        shutil.rmtree(rd_tmp_dir, ignore_errors=True)
        if posts_rows:
            tmp_cache = STAGING_DIR / "reddit_geclm_cache.tmp.parquet"
            pq.write_table(pa.Table.from_pylist(posts_rows), tmp_cache, compression="zstd")
            tmp_cache.replace(cache_path)

    seen = set()
    added = 0
    for p in posts_rows:
        pid = p["id"]
        if pid in seen:
            continue
        seen.add(pid)
        sub = p["subreddit"]
        ts = int(p["created_utc"])
        yr = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).year
        title = p["title"]
        body = p["selftext"]
        raw_text = f"{title}. {body}".strip() if body else title
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 20:
            continue

        sc = max(0, int(p["score"]))
        nc = max(0, int(p["num_comments"]))
        surv = math.log1p(sc) + 0.6 * math.log1p(nc)
        disrupt = surv + (0.8 if nc >= 25 else (-0.8 if sc <= 2 and nc <= 1 else 0.0))
        comp = 1.0 + 0.1 * math.log1p(max(1, len(cleaned)))
        eff = surv / max(comp, 1.0)

        if sc <= 3 and nc <= 2:
            outcome = 0
        elif sc >= 50 or nc >= 30:
            outcome = 2
        else:
            outcome = 1

        kws = extract_core_keywords(raw_text, max_k=14)
        elements = list(dict.fromkeys([f"sub:{sub.lower()}"] + kws))[:18]

        append_row(
            buf,
            raw_id=f"rd_{pid}",
            source="reddit_geclm",
            domain="community_ideas",
            timestamp_year=int(yr),
            timestamp_unix=ts,
            peer_tier=f"reddit|{sub.lower()}|{yr}",
            group_key=f"reddit|{sub.lower()}|{yr}",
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
            raw_metrics_json=safe_json_dumps({"score": sc, "num_comments": nc, "subreddit": sub}),
        )
        added += 1
    print(f"[Reddit GECLM] Added {added:,} community ideas/discussions.", flush=True)
    return added


def main():
    ensure_disk_headroom(15.0, "start 07_parse_content_everyday")
    args = set(sys.argv[1:])
    run_stages = args if args else {"upworthy", "tmdb", "food", "reddit", "merge"}
    parts_dir = STAGING_DIR / "content_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    part_map = {
        "upworthy": (parts_dir / "upworthy_part.parquet", parse_upworthy),
        "tmdb": (parts_dir / "tmdb_part.parquet", parse_tmdb),
        "food": (parts_dir / "food_part.parquet", parse_food_com),
        "reddit": (parts_dir / "reddit_part.parquet", collect_reddit_geclm),
    }

    for name, (ppath, fn) in part_map.items():
        if name not in run_stages:
            continue
        if ppath.exists() and ppath.stat().st_size > 100_000:
            n_ex = pq.read_metadata(ppath).num_rows
            print(f"[07 SKIP {name}] Reusing cached {ppath.name} ({n_ex:,} rows)", flush=True)
            continue
        buf = empty_buf()
        fn(buf)
        ptmp = parts_dir / f"{name}_part.tmp.parquet"
        pq.write_table(pa.table(buf), ptmp, compression="zstd")
        ptmp.replace(ppath)
        del buf
        gc.collect()

    if "merge" in run_stages:
        all_parts = [str(parts_dir / f"{k}_part.parquet") for k in ("upworthy", "tmdb", "food", "reddit")]
        missing = [p for p in all_parts if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"Missing content parts for merge: {missing}")
        con = get_duckdb_conn()
        out_tmp = STAGING_DIR / "parsed_content_everyday.tmp.parquet"
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet({all_parts}, union_by_name=true)
            ) TO '{out_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        out_tmp.replace(OUT_PATH)
        n_tot = pq.read_metadata(OUT_PATH).num_rows
        if n_tot > 450_000:
            shutil.rmtree(parts_dir, ignore_errors=True)
        print(f"=== CONTENT & EVERYDAY COMPLETE: TOTAL={n_tot:,} -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
