"""
Step 5: Parse Domain 4 (Games — Pure Gameplay Mechanics vs Playtime & Graveyard).

Sources (ZERO LLM):
1. Steam Games Dataset (`FronkonGames/steam-games-dataset`, 124,146 games):
   - Core outcome: `median_playtime_forever` (players voting with hours, not trailer hype!),
     `positive`/`negative` reviews (Wilson lower bound), `estimated_owners`.
   - Preserves ALL zero-playtime / zero-owner graveyard titles with valid descriptions!
   - Peer tier: `(publisher_tier, price_tier, primary_genre, release_year)` so 1-person indie devs
     are never compared unfairly against AAA marketing machines.
2. Global Game Jam Dataset (`FronkonGames/Global-Game-Jam-Dataset`, 31,918 games):
   - Zero budget, zero marketing, 48-72 hour controlled creative arena grouped by `(year, theme)`.
3. BoardGameGeek 3-way Joined Dataset (`games_all.csv` + TidyTuesday `details.csv` + `ratings.csv`):
   - Pure paper rules complexity (`weight` 1~5) vs Bayesian fun rating (`bayes_rating`) & mechanics list!
   - Primary efficiency showcase: `crux_efficiency = (bayes_rating - 5.0) / max(weight, 0.8)`.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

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
    wilson_lower_bound,
)

OUT_PATH = STAGING_DIR / "parsed_games.parquet"

_NOISE_TITLE_RE_WORDS = ("playtest", "soundtrack", "dedicated server", "artbook", "wallpaper", "ost")


def parse_list_or_dict(val: Any, limit: int = 12) -> List[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    if isinstance(val, dict):
        # e.g. Steam tags dict {'Action': 123, ...}
        items = sorted(val.items(), key=lambda kv: -float(kv[1] or 0))
        return [str(k).strip().lower() for k, _ in items[:limit] if str(k).strip()]
    if isinstance(val, (list, tuple, np.ndarray)):
        return [str(x).strip().lower() for x in val[:limit] if str(x).strip()]
    s = str(val).strip()
    if not s or s in ("[]", "{}", "nan", "None"):
        return []
    try:
        parsed = ast.literal_eval(s)
        return parse_list_or_dict(parsed, limit=limit)
    except Exception:
        return [x.strip(" '\"\t").lower() for x in s.split(",")[:limit] if x.strip(" '\"\t")]


def parse_owners_mid(s: Any) -> float:
    if not s:
        return 0.0
    txt = str(s).strip()
    if "-" in txt:
        parts = txt.replace(",", "").split("-")
        try:
            lo = float(parts[0].strip())
            hi = float(parts[1].strip())
            return (lo + hi) / 2.0
        except Exception:
            return 0.0
    return 0.0


def parse_year_any(s: Any, default_year: int = 2020) -> tuple[int, int]:
    import datetime
    if not s:
        return default_year, int(datetime.datetime(default_year, 6, 15, tzinfo=datetime.timezone.utc).timestamp())
    txt = str(s).strip()
    for fmt in ("%b %d, %Y", "%b %Y", "%Y-%m-%d", "%Y"):
        try:
            dt = datetime.datetime.strptime(txt[:20], fmt).replace(tzinfo=datetime.timezone.utc)
            y = max(1975, min(2026, dt.year))
            return y, int(dt.timestamp())
        except Exception:
            pass
    # Fallback grab 4 digits
    import re
    m = re.search(r"(19\d\d|20[0-2]\d)", txt)
    if m:
        y = int(m.group(1))
        return y, int(datetime.datetime(y, 6, 15, tzinfo=datetime.timezone.utc).timestamp())
    return default_year, int(datetime.datetime(default_year, 6, 15, tzinfo=datetime.timezone.utc).timestamp())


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


def parse_steam(buf: Dict[str, list]) -> int:
    steam_path = RAW_DIR / "games" / "steam" / "data" / "train-00000-of-00001.parquet"
    print(f"[Steam] Loading {steam_path} ...", flush=True)
    df = pd.read_parquet(
        steam_path,
        columns=[
            "appID", "name", "release_date", "estimated_owners", "peak_ccu",
            "price", "dlc_count", "short_description", "detailed_description",
            "positive", "negative", "median_playtime_forever", "average_playtime_forever",
            "publishers", "categories", "genres", "tags",
        ],
    )
    # Count titles per publisher to distinguish solo/indie publishers vs major publishers
    pub_counts: Counter[str] = Counter()
    for pubs in df["publishers"]:
        for p in parse_list_or_dict(pubs, limit=3):
            pub_counts[p] += 1

    # Estimate global tag rarity for Steam disruption calculation
    tag_doc_freq: Counter[str] = Counter()
    parsed_tags_all: List[List[str]] = []
    for t in df["tags"]:
        tl = parse_list_or_dict(t, limit=12)
        parsed_tags_all.append(tl)
        for x in set(tl):
            tag_doc_freq[x] += 1
    n_games = max(len(df), 1)

    added = 0
    for idx, row in df.iterrows():
        title = str(row["name"] or "").strip()
        if not title or len(title) < 2:
            continue
        tlow = title.lower()
        short_d = str(row["short_description"] or "").strip()
        det_d = str(row["detailed_description"] or "").strip()
        desc = short_d if len(short_d) >= 35 else (short_d + " " + det_d).strip()
        if len(desc) < 25:
            continue
        if any(w in tlow for w in _NOISE_TITLE_RE_WORDS) and len(short_d) < 40:
            continue

        genres = parse_list_or_dict(row["genres"], limit=5)
        cats = parse_list_or_dict(row["categories"], limit=5)
        tags = parsed_tags_all[idx]
        pubs = parse_list_or_dict(row["publishers"], limit=2)
        year, unix_ts = parse_year_any(row["release_date"], 2021)
        if year > 2026:
            year = 2026

        med_pt = float(row["median_playtime_forever"] or 0.0)
        avg_pt = float(row["average_playtime_forever"] or 0.0)
        pos = float(row["positive"] or 0.0)
        neg = float(row["negative"] or 0.0)
        owners_mid = parse_owners_mid(row["estimated_owners"])
        ccu = float(row["peak_ccu"] or 0.0)
        price = float(row["price"] or 0.0)
        dlc = float(row["dlc_count"] or 0.0)

        primary_genre = genres[0] if genres else (tags[0] if tags else "indie")
        max_pub_games = max((pub_counts.get(p, 1) for p in pubs), default=1)
        pub_tier = "major_pub" if max_pub_games >= 15 else ("mid_pub" if max_pub_games >= 4 else "indie_pub")
        price_tier = "free" if price <= 0.01 else ("low" if price < 10.0 else ("mid" if price < 25.0 else "full"))
        peer_tier = f"steam|{pub_tier}|{price_tier}|{primary_genre}|{year}"

        raw_text = f"{title}. {desc}"
        if genres or tags:
            raw_text += f" Mechanics & tags: {', '.join(list(dict.fromkeys(genres + tags))[:12])}."
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 20:
            continue

        tot_rev = pos + neg
        wilson = wilson_lower_bound(pos, tot_rev) if tot_rev >= 5 else (0.5 * pos / max(tot_rev, 1))
        playtime_signal = math.log1p(max(med_pt, 0.3 * avg_pt))
        surv = (
            0.45 * playtime_signal
            + 0.30 * math.log1p(pos)
            + 0.15 * math.log1p(owners_mid / 1000.0 + ccu)
            + 2.0 * wilson
            - 0.25 * math.log1p(neg)
        )

        # Disruption: inverse document frequency rarity of mechanic tag combination weighted by real retention
        if tags:
            rarities = [-math.log((tag_doc_freq.get(tg, 1) + 1.0) / n_games) for tg in tags[:6]]
            tag_rarity = float(np.mean(rarities))
        else:
            tag_rarity = 1.0
        retention_ok = 1.0 if (med_pt >= 60 or tot_rev >= 50) else 0.0
        disrupt = (tag_rarity * (0.4 + 0.6 * retention_ok)) + 0.35 * playtime_signal - 0.3 * (1.0 - wilson if tot_rev >= 10 else 0.3)

        comp = 1.0 + 0.35 * len(genres) + 0.2 * len(tags) + 0.3 * math.log1p(price) + 0.4 * math.log1p(dlc)
        eff = surv / max(comp, 1.0)

        # Graveyard vs Mid vs Winner label grounded in real player hours + reviews
        if tot_rev < 15 and med_pt < 15 and owners_mid <= 10_000:
            outcome = 0
        elif tot_rev >= 20 and wilson < 0.55 and med_pt < 45:
            outcome = 0
        elif med_pt >= 120 and wilson >= 0.78 and pos >= 100:
            outcome = 2
        elif pos >= 1000 and wilson >= 0.80:
            outcome = 2
        else:
            outcome = 1

        kws = extract_core_keywords(f"{title} {desc}", max_k=10)
        elements = list(dict.fromkeys([f"mech:{t}" for t in (genres + tags + cats)[:12]] + kws))[:20]

        append_row(
            buf,
            raw_id=f"steam_{row['appID']}",
            source="steam_games",
            domain="game",
            timestamp_year=int(year),
            timestamp_unix=int(unix_ts),
            peer_tier=peer_tier,
            group_key=f"steam_{primary_genre}_{year}",
            title=title[:300],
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
                "med_playtime": med_pt, "avg_playtime": avg_pt, "pos": pos, "neg": neg,
                "owners_mid": owners_mid, "price": price, "wilson": round(wilson, 4),
            }),
        )
        added += 1
    print(f"[Steam] Parsed {added:,} games cleanly.", flush=True)
    return added


def parse_gamejam(buf: Dict[str, list]) -> int:
    ggj_path = RAW_DIR / "games" / "gamejam" / "games.csv"
    print(f"[GameJam] Loading {ggj_path} ...", flush=True)
    df = pd.read_csv(ggj_path, low_memory=False)

    # Precompute tag rarity within Game Jam
    tag_freq: Counter[str] = Counter()
    all_tags: List[List[str]] = []
    for t, d in zip(df["tags"], df["diversifiers"]):
        tl = list(dict.fromkeys(parse_list_or_dict(t, 10) + parse_list_or_dict(d, 6)))
        all_tags.append(tl)
        for x in set(tl):
            tag_freq[x] += 1
    n_tot = max(len(df), 1)

    added = 0
    for idx, row in df.iterrows():
        title = str(row["name"] or "").strip()
        about = str(row["about"] or "").strip()
        theme = str(row["theme"] or "open_theme").strip()
        if title in ("", "None", "nan") or about in ("", "None", "nan") or len(about) < 25:
            continue
        year_val = row["year"]
        try:
            year = int(year_val)
        except Exception:
            year = 2020
        _, unix_ts = parse_year_any(str(year), year)

        tags = all_tags[idx]
        diversifiers = parse_list_or_dict(row["diversifiers"], 6)
        plats = parse_list_or_dict(row["platforms"], 5)
        techs = parse_list_or_dict(row["technologies"], 5)

        has_exec = pd.notna(row["executable"]) and str(row["executable"]).strip() not in ("", "None", "nan")
        has_vid = pd.notna(row["video"]) and str(row["video"]).strip() not in ("", "None", "nan")
        has_src = pd.notna(row["source"]) and str(row["source"]).strip() not in ("", "None", "nan")

        # Controlled 48h experiment: complete playable delivery + showcase + rarity of mechanic/diversifier combo
        completeness = (1.5 if has_exec else 0.0) + (1.0 if has_vid else 0.0) + (0.8 if has_src else 0.0) + 0.15 * len(plats)
        rarity = float(np.mean([-math.log((tag_freq.get(tg, 1) + 1.0) / n_tot) for tg in tags[:6]])) if tags else 0.5

        surv = completeness + 0.004 * min(len(about), 800) + 0.25 * len(diversifiers)
        disrupt = rarity * (0.5 + 0.5 * (1.0 if has_exec else 0.0)) + 0.3 * len(diversifiers)
        comp = 1.0 + 0.25 * len(techs) + 0.15 * len(plats) + 0.0015 * min(len(about), 1500)
        eff = surv / max(comp, 1.0)

        if not has_exec and not has_vid and len(about) < 90:
            outcome = 0  # Incomplete / barely shipped in 48h
        elif has_exec and has_vid and (has_src or len(diversifiers) >= 2) and len(about) >= 160:
            outcome = 2
        else:
            outcome = 1

        raw_text = f"Theme: {theme}. {title}. {about}"
        if diversifiers:
            raw_text += f" Design constraints: {', '.join(diversifiers)}."
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 20:
            continue

        kws = extract_core_keywords(f"{title} {about}", max_k=10)
        elements = list(dict.fromkeys([f"jam_tag:{t}" for t in tags[:10]] + [f"div:{d}" for d in diversifiers[:4]] + kws))[:20]

        append_row(
            buf,
            raw_id=f"ggj_{idx}_{title[:24]}",
            source="global_game_jam",
            domain="game",
            timestamp_year=year,
            timestamp_unix=unix_ts,
            peer_tier=f"gamejam|{year}|{theme[:40].lower()}",
            group_key=f"gamejam|{year}|{theme[:40].lower()}",
            title=title[:300],
            raw_text=raw_text[:2400],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=True,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({
                "has_exec": has_exec, "has_vid": has_vid, "has_src": has_src,
                "n_diversifiers": len(diversifiers), "theme": theme,
            }),
        )
        added += 1
    print(f"[GameJam] Parsed {added:,} jam entries cleanly.", flush=True)
    return added


def parse_bgg(buf: Dict[str, list]) -> int:
    bgg_dir = RAW_DIR / "games" / "bgg"
    ga = pd.read_csv(bgg_dir / "games_all.csv", low_memory=False)
    det = pd.read_csv(bgg_dir / "details.csv", low_memory=False)
    rat = pd.read_csv(bgg_dir / "ratings.csv", low_memory=False)

    # TidyTuesday details + ratings joined cleanly by `id`, plus `games_all.csv` (`weight`, `bayes_rating`, `rating`)
    tt = pd.merge(det, rat[["id", "rank", "average", "bayes_average", "users_rated"]], on="id", how="outer", suffixes=("", "_rat"))
    ga_sub = ga[["id", "name", "publish_date", "description", "weight", "weight_votes", "bayes_rating", "rating", "rating_votes", "owned", "avg_play_time", "honor_count"]].copy()
    ga_sub = ga_sub.drop_duplicates(subset=["id"])

    merged = pd.merge(
        tt,
        ga_sub,
        on="id",
        how="outer",
        suffixes=("_tt", "_ga"),
    )
    print(f"[BGG] Merged universe: {len(merged):,} unique board games.", flush=True)

    # Mechanic frequency for disruption scoring
    mech_freq: Counter[str] = Counter()
    all_mechs: List[List[str]] = []
    for m in merged["boardgamemechanic"]:
        ml = parse_list_or_dict(m, limit=12)
        all_mechs.append(ml)
        for x in set(ml):
            mech_freq[x] += 1
    n_bgg = max(len(merged), 1)

    added = 0
    for idx, row in merged.iterrows():
        title = row.get("primary")
        if pd.isna(title) or not str(title).strip():
            title = row.get("name")
        title = str(title or "").strip()
        if not title or title == "nan":
            continue

        d1 = str(row.get("description_tt") or "").strip()
        d2 = str(row.get("description_ga") or "").strip()
        desc = d1 if len(d1) >= len(d2) else d2
        if not desc or desc == "nan" or len(desc) < 25:
            continue

        year_raw = row.get("yearpublished")
        if pd.isna(year_raw) or not year_raw:
            year_raw = row.get("publish_date")
        try:
            year = int(float(year_raw))
            if year < 1950 or year > 2026:
                year = 2015
        except Exception:
            year = 2015
        _, unix_ts = parse_year_any(str(year), year)

        rating = row.get("bayes_rating")
        if pd.isna(rating) or float(rating or 0) <= 0:
            rating = row.get("bayes_average")
        if pd.isna(rating) or float(rating or 0) <= 0:
            rating = row.get("average")
        if pd.isna(rating) or float(rating or 0) <= 0:
            rating = row.get("rating")
        rating = float(rating or 0.0)
        avg_raw = float(row.get("average") if pd.notna(row.get("average")) else (row.get("rating") if pd.notna(row.get("rating")) else rating))

        votes = float(row.get("users_rated") if pd.notna(row.get("users_rated")) else (row.get("rating_votes") if pd.notna(row.get("rating_votes")) else 0.0))
        owned = float(row.get("owned_tt") if pd.notna(row.get("owned_tt")) else (row.get("owned_ga") if pd.notna(row.get("owned_ga")) else 0.0))
        weight = float(row.get("weight") if pd.notna(row.get("weight")) and float(row.get("weight") or 0) > 0 else 2.2)

        mechs = all_mechs[idx]
        cats = parse_list_or_dict(row.get("boardgamecategory"), limit=6)
        primary_cat = cats[0] if cats else "tabletop"

        # Crucial CRUX metric: fun per unit of rules weight!
        fun_base = rating if rating > 0 else avg_raw
        if fun_base <= 0 and votes <= 0:
            continue

        surv = (fun_base - 5.0) * 1.5 + 0.6 * math.log1p(votes) + 0.4 * math.log1p(owned)
        rarity = float(np.mean([-math.log((mech_freq.get(m, 1) + 1.0) / n_bgg) for m in mechs[:6]])) if mechs else 0.5
        disrupt = rarity * (1.0 if fun_base >= 6.8 else 0.2) + 0.25 * (fun_base - 6.0)
        comp = max(0.8, weight) + 0.15 * len(mechs)
        # Reward simple rules with huge fun!
        eff = ((fun_base - 4.5) / max(weight, 0.8)) + 0.3 * math.log1p(owned) / max(weight, 0.8)

        if fun_base < 6.0 or votes < 40 or (weight >= 3.2 and fun_base < 6.7):
            outcome = 0
        elif (fun_base >= 7.2 and votes >= 200) or (eff >= 2.3 and votes >= 150):
            outcome = 2
        else:
            outcome = 1

        raw_text = f"{title}. {desc}"
        if mechs:
            raw_text += f" Game rules mechanics: {', '.join(mechs)}."
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 20:
            continue

        kws = extract_core_keywords(f"{title} {desc}", max_k=10)
        elements = list(dict.fromkeys([f"mech:{m}" for m in mechs[:12]] + [f"cat:{c}" for c in cats[:4]] + kws))[:20]

        decade = (year // 5) * 5
        weight_tier = "light" if weight < 2.0 else ("medium" if weight < 3.2 else "heavy")
        peer_tier = f"bgg|{weight_tier}|{primary_cat}|{decade}"

        append_row(
            buf,
            raw_id=f"bgg_{int(row['id'])}",
            source="boardgamegeek",
            domain="game",
            timestamp_year=year,
            timestamp_unix=unix_ts,
            peer_tier=peer_tier,
            group_key=f"bgg|{primary_cat}|{decade}",
            title=title[:300],
            raw_text=raw_text[:2400],
            cleaned_text=cleaned,
            elements_json=safe_json_dumps(elements),
            complexity_raw=float(comp),
            hype_density=compute_hype_density(raw_text),
            survival_raw=float(surv),
            disruption_raw=float(disrupt),
            disruption_is_native_cd=False,
            efficiency_raw=float(eff),
            is_controlled_experiment=True,
            raw_outcome_label=int(outcome),
            raw_metrics_json=safe_json_dumps({
                "bayes_rating": fun_base, "weight": weight, "votes": votes, "owned": owned,
                "n_mechs": len(mechs),
            }),
        )
        added += 1
    print(f"[BGG] Parsed {added:,} board games cleanly.", flush=True)
    return added


def main():
    ensure_disk_headroom(15.0, "start 05_parse_games")
    buf = empty_buf()
    n_steam = parse_steam(buf)
    n_ggj = parse_gamejam(buf)
    n_bgg = parse_bgg(buf)
    tbl = pa.table(buf)
    pq.write_table(tbl, OUT_PATH, compression="zstd")
    print(
        f"=== GAMES COMPLETE: Steam={n_steam:,}, GameJam={n_ggj:,}, BGG={n_bgg:,}, TOTAL={len(tbl):,} -> {OUT_PATH} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
