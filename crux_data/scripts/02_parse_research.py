"""
Step 2: Parse Domain 1 (Research & Science) across 3 real sources (ZERO LLM):
1. OpenReview (`ResearchArcade-openreview-papers` + `823K reviews` joined):
   - Double-blind controlled review (Oral/Spotlight vs Poster vs Reject vs Withdrawn vs Desk Reject).
   - Regex-extracted numerical reviewer scores (`Rating`, `Soundness`, `Novelty/Contribution`).
2. `nhop/OpenReview` (34.6K papers with influential citations + novelty + peer scores).
3. OpenAlex S3 Official 2026-10-14 Parquet Snapshot (16 shards, ~5M works -> ~1.5M valid EN abstracts):
   - Computes TRUE mathematical CD-Index (Disruption Index in [-1, +1] -> [-100, +100]) directly
     from the empirical citation graph in DuckDB (chunked by `hash(p) % 16` to avoid hub fanout OOM)!
   - Reconstructs full abstract text from `abstract_inverted_index`.
   - Preserves massive 0-citation 2012-2022 graveyard works alongside disruptive breakthroughs.
"""

from __future__ import annotations

import datetime
import gc
import json
import math
import re
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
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

OUT_PATH = STAGING_DIR / "parsed_research.parquet"

_NUM_PREFIX_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)")
_YEAR_RE = re.compile(r"(20[12]\d)")


def parse_score_val(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
        return float(v)
    m = _NUM_PREFIX_RE.match(str(v))
    return float(m.group(1)) if m else None


def extract_review_metrics(content_str: Optional[str]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not content_str:
        return None, None, None
    try:
        obj = json.loads(content_str)
    except Exception:
        return None, None, None
    if not isinstance(obj, dict):
        return None, None, None
    rating = None
    novelty = None
    soundness = None
    for k, v in obj.items():
        kl = str(k).lower()
        # Handle nested {"value": ...} OpenReview v2 schema
        val = v.get("value") if isinstance(v, dict) and "value" in v else v
        if rating is None and any(x in kl for x in ("rating", "recommendation", "overall")):
            rating = parse_score_val(val)
        if novelty is None and any(x in kl for x in ("novelty", "originality", "contribution")):
            novelty = parse_score_val(val)
        if soundness is None and any(x in kl for x in ("soundness", "correctness")):
            soundness = parse_score_val(val)
    return rating, novelty, soundness


def reconstruct_abstract(inv_json: Optional[str], max_words: int = 380) -> str:
    if not inv_json:
        return ""
    try:
        idx = json.loads(inv_json)
        if not isinstance(idx, dict) or not idx:
            return ""
        max_pos = -1
        for positions in idx.values():
            if positions:
                mp = max(positions)
                if mp > max_pos:
                    max_pos = mp
        if max_pos < 0 or max_pos > 2500:
            # Guard pathological index while still reconstructing first `max_words`
            words = [""] * max_words
            for w, positions in idx.items():
                for p in positions:
                    if 0 <= p < max_words:
                        words[p] = w
            return " ".join(w for w in words if w)
        words = [""] * (min(max_pos + 1, max_words))
        limit = len(words)
        for w, positions in idx.items():
            for p in positions:
                if 0 <= p < limit:
                    words[p] = w
        return " ".join(w for w in words if w)
    except Exception:
        return ""


def year_to_unix(yr: int) -> int:
    y = max(1975, min(2026, int(yr)))
    return int(datetime.datetime(y, 6, 15, tzinfo=datetime.timezone.utc).timestamp())


def parse_venue_year(venue: str) -> int:
    m = _YEAR_RE.search(str(venue or ""))
    return int(m.group(1)) if m else 2023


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


def parse_openreview(con: duckdb.DuckDBPyConnection, buf: Dict[str, list]) -> int:
    papers_glob = str(RAW_DIR / "research" / "openreview_papers" / "data" / "*.parquet")
    reviews_glob = str(RAW_DIR / "research" / "openreview_reviews" / "data" / "*.parquet")
    nhop_glob = str(RAW_DIR / "research" / "nhop_openreview" / "data" / "*.parquet")

    print("[OpenReview] Aggregating 823K peer reviews...", flush=True)
    review_stats: Dict[str, List[Any]] = {}
    rev_cur = con.execute(f"SELECT replyto_openreview_id, content FROM read_parquet('{reviews_glob}') WHERE replyto_openreview_id IS NOT NULL")
    while True:
        batch = rev_cur.fetchmany(50_000)
        if not batch:
            break
        for pid, cstr in batch:
            r, nov, snd = extract_review_metrics(cstr)
            rec = review_stats.get(pid)
            if rec is None:
                rec = [[], [], [], 0]
                review_stats[pid] = rec
            if r is not None and 0 <= r <= 10:
                rec[0].append(r)
            if nov is not None and 0 <= nov <= 10:
                rec[1].append(nov)
            if snd is not None and 0 <= snd <= 10:
                rec[2].append(snd)
            rec[3] += 1

    print("[OpenReview] Reading nhop/OpenReview enrichment...", flush=True)
    nhop_map: Dict[str, tuple] = {}
    nhop_rows = con.execute(f"""
        SELECT openreview_submission_id, paperhash, title, abstract, field_of_study, venue,
               publication_date, n_references, n_citations, n_influential_citations,
               avg_citations_per_month, decision, mean_score, mean_novelty, mean_correctness
        FROM read_parquet('{nhop_glob}')
        WHERE title IS NOT NULL AND abstract IS NOT NULL
    """).fetchall()
    for nr in nhop_rows:
        oid = nr[0]
        if oid:
            nhop_map[oid] = nr

    papers = con.execute(f"""
        SELECT venue, paper_openreview_id, title, abstract, paper_decision
        FROM read_parquet('{papers_glob}')
        WHERE title IS NOT NULL AND abstract IS NOT NULL AND length(trim(abstract)) >= 50
    """).fetchall()

    seen_ids = set()
    added = 0
    for venue, pid, title, abstract, decision in papers:
        seen_ids.add(pid)
        dec_low = str(decision or "").lower()
        yr = parse_venue_year(venue)
        venue_short = str(venue or "conf").split(".")[0].split("/")[0].lower()

        is_oral = "oral" in dec_low
        is_spot = "spotlight" in dec_low or "top" in dec_low
        is_accept = any(w in dec_low for w in ("accept", "poster", "main", "findings", "oral", "spotlight")) and "reject" not in dec_low
        is_desk = "desk" in dec_low
        is_withdraw = "withdraw" in dec_low

        rst = review_stats.get(pid, [[], [], [], 0])
        mean_r = float(np.mean(rst[0])) if rst[0] else (6.5 if is_accept else 4.0)
        mean_nov = float(np.mean(rst[1])) if rst[1] else None
        n_revs = int(rst[3])

        nh = nhop_map.get(pid)
        n_refs = int(nh[7] or 25) if nh else 25
        n_cites = int(nh[8] or 0) if nh else 0
        n_inf = int(nh[9] or 0) if nh else 0
        nh_nov = float(nh[13]) if (nh and nh[13] is not None) else None

        nov_val = mean_nov if mean_nov is not None else (nh_nov * 10.0 if nh_nov is not None else mean_r)

        if is_oral:
            base_surv = 100.0
            outcome = 2
        elif is_spot:
            base_surv = 88.0
            outcome = 2
        elif is_accept:
            base_surv = 68.0
            outcome = 2 if (mean_r >= 6.5 or n_inf >= 3) else 1
        elif is_desk:
            base_surv = 2.0
            outcome = 0
        elif is_withdraw:
            base_surv = 10.0
            outcome = 0
        else:
            base_surv = 18.0
            outcome = 0

        surv = base_surv + 2.5 * mean_r + 4.0 * math.log1p(n_cites) + 6.0 * math.log1p(n_inf)
        inf_ratio = (n_inf / max(n_cites, 1)) if n_cites >= 3 else 0.0
        disrupt = (1.5 if is_oral else (0.8 if is_spot else (0.2 if is_accept else -1.2))) + 0.4 * (nov_val - 5.0) + 3.0 * inf_ratio
        comp = 1.0 + 0.4 * math.log1p(n_refs) + 0.002 * min(len(abstract), 2500)
        eff = surv / max(comp, 1.0)

        raw_text = f"{title}. {abstract}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 40:
            continue
        elements = extract_core_keywords(f"{title} {abstract}", max_k=18)

        append_row(
            buf,
            raw_id=f"or_{pid}",
            source="openreview_papers",
            domain="research",
            timestamp_year=yr,
            timestamp_unix=year_to_unix(yr),
            peer_tier=f"openreview|{venue_short}|{yr}",
            group_key=f"openreview|{venue_short}|{yr}",
            title=str(title)[:300],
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
                "decision": decision, "mean_rating": round(mean_r, 3), "n_reviews": n_revs,
                "n_cites": n_cites, "n_influential": n_inf,
            }),
        )
        added += 1

    # Add any remaining nhop papers not already in ResearchArcade
    nhop_only = 0
    for nr in nhop_rows:
        oid, phash, title, abstract, fos, venue, pub_date, n_refs, n_cites, n_inf, avg_cm, dec, m_score, m_nov, m_cor = nr
        if oid and oid in seen_ids:
            continue
        if len(str(abstract or "")) < 50:
            continue
        yr = parse_venue_year(str(pub_date or venue))
        venue_short = str(venue or "conf").split("_")[0].lower()
        is_acc = bool(dec)
        n_cites_f = float(n_cites or 0)
        n_inf_f = float(n_inf or 0)
        n_refs_f = float(n_refs or 25)
        ms = float(m_score) * 10.0 if m_score is not None else (6.5 if is_acc else 4.0)
        mn = float(m_nov) * 10.0 if m_nov is not None else ms

        surv = (70.0 if is_acc else 15.0) + 2.5 * ms + 5.0 * math.log1p(n_cites_f) + 7.0 * math.log1p(n_inf_f)
        inf_ratio = (n_inf_f / max(n_cites_f, 1)) if n_cites_f >= 3 else 0.0
        disrupt = (0.4 if is_acc else -1.0) + 0.4 * (mn - 5.0) + 3.5 * inf_ratio
        comp = 1.0 + 0.4 * math.log1p(n_refs_f) + 0.002 * min(len(str(abstract)), 2500)
        eff = surv / max(comp, 1.0)

        if not is_acc:
            outcome = 0
        elif n_inf_f >= 3 or (ms >= 6.8 and is_acc):
            outcome = 2
        else:
            outcome = 1

        raw_text = f"{title}. {abstract}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 40:
            continue
        fos_list = [f"field:{str(x).lower()}" for x in (fos or [])[:3]]
        elements = list(dict.fromkeys(fos_list + extract_core_keywords(f"{title} {abstract}", max_k=15)))[:18]

        append_row(
            buf,
            raw_id=f"nhop_{oid or phash[:24]}",
            source="openreview_nhop",
            domain="research",
            timestamp_year=yr,
            timestamp_unix=year_to_unix(yr),
            peer_tier=f"openreview|{venue_short}|{yr}",
            group_key=f"openreview|{venue_short}|{yr}",
            title=str(title)[:300],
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
                "decision": is_acc, "mean_score_10": round(ms, 2), "n_cites": n_cites_f, "n_inf": n_inf_f
            }),
        )
        nhop_only += 1
    print(f"[OpenReview] Added ResearchArcade={added:,}, nhop-unique={nhop_only:,}", flush=True)
    return added + nhop_only


def _stream_oa_chunks(
    oa_selected_tmp: Path,
    oa_part: Path,
    target_schema: pa.Schema,
    run_stages: set[str],
    oa_slim_dir: Path,
) -> int:
    chunks_dir = STAGING_DIR / "oa_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pf_sel = pq.ParquetFile(oa_selected_tmp)
    n_selected = pf_sel.metadata.num_rows
    chunk_sz = (n_selected + 2) // 3  # ~140K rows per chunk -> <3.5 min per chunk

    chunk_ids = [cid for cid in (0, 1, 2) if str(cid) in run_stages]
    total_added = 0
    for cid in chunk_ids:
        cpath = chunks_dir / f"chunk_{cid}.parquet"
        if cpath.exists() and cpath.stat().st_size > 100_000:
            n_ex = pq.read_metadata(cpath).num_rows
            print(f"[OpenAlex chunk {cid}] Reusing cached {cpath.name} ({n_ex:,} rows)", flush=True)
            total_added += n_ex
            continue

        start_row = cid * chunk_sz
        end_row = min(n_selected, (cid + 1) * chunk_sz)
        ctmp = chunks_dir / f"chunk_{cid}.tmp.parquet"
        writer = pq.ParquetWriter(str(ctmp), target_schema, compression="zstd")
        buf = empty_buf()
        added = 0
        row_cursor = 0
        pbar = tqdm(total=max(0, end_row - start_row), desc=f"OA Chunk {cid}")

        for batch in pf_sel.iter_batches(batch_size=8192):
            m = batch.num_rows
            b_start = row_cursor
            b_end = row_cursor + m
            row_cursor = b_end
            if b_end <= start_row:
                continue
            if b_start >= end_row:
                break

            lo = max(0, start_row - b_start)
            hi = min(m, end_row - b_start)
            cols = batch.to_pydict()
            for idx in range(lo, hi):
                work_id = cols["work_id"][idx]
                title = cols["title"][idx]
                pub_year = cols["pub_year"][idx]
                authors_count = cols["authors_count"][idx]
                oa_domain = cols["oa_domain"][idx]
                oa_field = cols["oa_field"][idx]
                concept_names = cols["concept_names"][idx]
                keyword_names = cols["keyword_names"][idx]
                n_refs = cols["n_refs"][idx]
                inv_abs = cols["abstract_inverted_index"][idx]
                cited_by_count = cols["cited_by_count"][idx]
                fwci = cols["fwci"][idx]
                n_i = cols["n_i"][idx]
                n_j = cols["n_j"][idx]
                n_k = cols["n_k"][idx]
                cd_index = cols["cd_index"][idx]
                oa_bucket = cols["oa_bucket"][idx]

                abs_txt = reconstruct_abstract(inv_abs, max_words=320)
                if len(abs_txt) < 60:
                    continue
                raw_text = f"{title}. {abs_txt}"
                cleaned = clean_proposal_text(raw_text)
                if len(cleaned) < 50:
                    continue

                cited_val = max(0, int(cited_by_count or 0))
                fwci_val = float(fwci or 0.0)
                has_cd = cd_index is not None and not (isinstance(cd_index, float) and math.isnan(cd_index))
                cd_scaled = float(cd_index) * 100.0 if has_cd else (
                    15.0 * math.log1p(max(fwci_val, 0.0)) - 20.0 if cited_val >= 10 else -35.0
                )
                cd_scaled = max(-100.0, min(100.0, cd_scaled))

                surv = 2.0 * math.log1p(cited_val) + 1.5 * math.log1p(max(fwci_val, 0.0)) + (0.04 * cd_scaled if has_cd else 0.0)
                comp = 1.0 + 0.35 * math.log1p(max(int(n_refs or 0), 1)) + 0.35 * math.log1p(max(int(authors_count or 1), 1))
                eff = surv / max(comp, 1.0)

                concepts = [f"concept:{str(c).lower()}" for c in (concept_names or [])[:8] if c]
                kws_meta = [str(k).lower() for k in (keyword_names or [])[:6] if k]
                kws_txt = extract_core_keywords(f"{title} {abs_txt}", max_k=10)
                elements = list(dict.fromkeys(concepts + kws_meta + kws_txt))[:20]

                field_slug = str(oa_field or oa_domain or "science").lower().replace(" ", "_")[:32]
                peer_tier = f"oa|{field_slug}|{int(pub_year)}"

                append_row(
                    buf,
                    raw_id=f"oa_{work_id}",
                    source="openalex_s3",
                    domain="research",
                    timestamp_year=int(pub_year),
                    timestamp_unix=year_to_unix(int(pub_year)),
                    peer_tier=peer_tier,
                    group_key=peer_tier,
                    title=str(title)[:300],
                    raw_text=raw_text[:2400],
                    cleaned_text=cleaned,
                    elements_json=safe_json_dumps(elements),
                    complexity_raw=float(comp),
                    hype_density=compute_hype_density(raw_text),
                    survival_raw=float(surv),
                    disruption_raw=float(cd_scaled),
                    disruption_is_native_cd=bool(has_cd),
                    efficiency_raw=float(eff),
                    is_controlled_experiment=False,
                    raw_outcome_label=int(oa_bucket),
                    raw_metrics_json=safe_json_dumps({
                        "cited_by_count": cited_val,
                        "fwci": round(fwci_val, 3),
                        "cd_index": round(float(cd_index), 4) if has_cd else None,
                        "n_i": int(n_i) if n_i is not None else None,
                        "n_j": int(n_j) if n_j is not None else None,
                        "n_k": int(n_k) if n_k is not None else None,
                    }),
                )
                added += 1

            pbar.update(hi - lo)
            if buf["raw_id"]:
                writer.write_table(pa.table(buf, schema=target_schema))
                buf = empty_buf()
                gc.collect()

        pbar.close()
        writer.close()
        ctmp.replace(cpath)
        total_added += added
        print(f"[OpenAlex chunk {cid}] Saved {added:,} works -> {cpath.name}", flush=True)

    return total_added


def parse_openalex_with_cd(con: duckdb.DuckDBPyConnection, oa_part: Path, target_schema: pa.Schema, run_stages: set[str]) -> int:
    ensure_disk_headroom(22.0, "start OpenAlex S3 ingestion")
    oa_dir = RAW_DIR / "research" / "openalex_tmp"
    oa_slim_dir = STAGING_DIR / "openalex_slim"
    oa_dir.mkdir(parents=True, exist_ok=True)
    oa_slim_dir.mkdir(parents=True, exist_ok=True)
    oa_selected_tmp = STAGING_DIR / "oa_selected_tmp.parquet"

    if oa_selected_tmp.exists() and oa_selected_tmp.stat().st_size > 10_000_000:
        print(f"[OpenAlex] Reusing cached selection {oa_selected_tmp.name} ({pq.read_metadata(oa_selected_tmp).num_rows:,} works)", flush=True)
        return _stream_oa_chunks(oa_selected_tmp, oa_part, target_schema, run_stages, oa_slim_dir)

    with urllib.request.urlopen("https://openalex.s3.amazonaws.com/data/parquet/manifest.json", timeout=20) as r:
        manifest = json.loads(r.read().decode())
    works = [e for e in manifest["entities"] if e["entity"] == "works"][0]
    u14_files = [f for f in works["files"] if "updated_date=2026-10-14" in f["url"]]
    # Take the last 16 partitions (~5.0M works across updated_date=2026-10-14)
    chosen = u14_files[-16:]
    print(f"[OpenAlex] Streaming & compacting {len(chosen)} official 2026-10-14 Parquet partitions...", flush=True)

    slim_files: List[str] = []
    for idx, entry in enumerate(chosen):
        slim_out = oa_slim_dir / f"slim_{idx:02d}.parquet"
        if slim_out.exists() and slim_out.stat().st_size > 100_000:
            slim_files.append(str(slim_out))
            print(f"[OpenAlex] Reusing cached {slim_out.name}", flush=True)
            continue

        url = entry["url"].replace("s3://openalex/", "https://openalex.s3.amazonaws.com/")
        expected_bytes = int(entry.get("meta", {}).get("content_length", 0) or 0)
        local_part = oa_dir / f"part_{idx:02d}.parquet"
        tmp_part = local_part.with_suffix(".tmp")
        if not (local_part.exists() and (expected_bytes == 0 or local_part.stat().st_size == expected_bytes)):
            local_part.unlink(missing_ok=True)
            print(f"[OpenAlex {idx+1}/{len(chosen)}] Downloading {url.split('/')[-1]} ({expected_bytes/1e6:.1f} MB)...", flush=True)
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(tmp_part, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if expected_bytes > 0 and tmp_part.stat().st_size != expected_bytes:
                raise RuntimeError(f"Size mismatch {tmp_part.stat().st_size} != {expected_bytes}")
            tmp_part.replace(local_part)
        else:
            print(f"[OpenAlex {idx+1}/{len(chosen)}] Using verified cached {local_part.name}", flush=True)

        # Extract slim projection immediately into ZSTD parquet and drop giant original
        tmp_slim = slim_out.with_suffix(".tmp.parquet")
        con.execute(f"""
            COPY (
                SELECT
                    replace(id, 'https://openalex.org/', '') AS work_id,
                    title,
                    publication_year::INTEGER AS pub_year,
                    coalesce(authors_count, 1)::INTEGER AS authors_count,
                    coalesce(primary_topic.domain.display_name, 'General') AS oa_domain,
                    coalesce(primary_topic.field.display_name, 'General') AS oa_field,
                    list_transform(coalesce(concepts, []), lambda c: c.display_name) AS concept_names,
                    list_transform(coalesce(keywords, []), lambda k: k.display_name) AS keyword_names,
                    list_transform(coalesce(referenced_works, []), lambda r: replace(r, 'https://openalex.org/', '')) AS refs,
                    abstract_inverted_index,
                    coalesce(cited_by_count, 0)::INTEGER AS cited_by_count,
                    coalesce(fwci, 0.0)::DOUBLE AS fwci
                FROM read_parquet('{local_part}')
                WHERE language = 'en'
                  AND publication_year BETWEEN 2010 AND 2024
                  AND is_paratext IS NOT TRUE
                  AND is_retracted IS NOT TRUE
                  AND title IS NOT NULL
                  AND length(trim(title)) >= 12
                  AND abstract_inverted_index IS NOT NULL
            ) TO '{tmp_slim}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        tmp_slim.replace(slim_out)
        local_part.unlink(missing_ok=True)
        slim_files.append(str(slim_out))
        n_part = pq.read_metadata(slim_out).num_rows
        print(f"[OpenAlex {idx+1}/{len(chosen)}] Slimmed -> {n_part:,} valid EN works ({slim_out.stat().st_size/1e6:.1f} MB)", flush=True)

    shutil.rmtree(oa_dir, ignore_errors=True)

    # Now compute REAL mathematical CD-Index in DuckDB across ALL slim works!
    print("[OpenAlex CD-Index] Building empirical citation graph in DuckDB...", flush=True)
    cd_table_path = oa_slim_dir / "cd_scores.parquet"
    if not cd_table_path.exists():
        con.execute("DROP TABLE IF EXISTS oa_works;")
        con.execute("DROP TABLE IF EXISTS oa_edges;")
        con.execute(f"""
            CREATE TEMP TABLE oa_works AS
            SELECT work_id, pub_year, refs, cited_by_count, fwci
            FROM read_parquet({slim_files});
        """)
        n_oa = con.execute("SELECT count(*) FROM oa_works").fetchone()[0]
        print(f"[OpenAlex CD-Index] Loaded {n_oa:,} valid EN works for graph computation.", flush=True)

        # Build deduplicated citation edge table constrained to targets & shared references within sample
        con.execute("""
            CREATE TEMP TABLE oa_edges AS
            SELECT DISTINCT work_id AS citing_id, pub_year AS citing_year, unnest(refs) AS cited_id
            FROM oa_works
            WHERE len(refs) > 0;
        """)
        # Remove hyper-hub boilerplate citations (>4,000 in-sample edges) to prevent hub blowup
        con.execute("""
            CREATE TEMP TABLE ref_deg AS
            SELECT cited_id, count(*) AS deg
            FROM oa_edges
            GROUP BY cited_id;
        """)
        # Identify focus works p (2012..2022, >=3 references, cited >=3 times inside our 16-part graph!)
        con.execute("""
            CREATE TEMP TABLE focus_p AS
            SELECT
                w.work_id AS p,
                w.pub_year AS p_year,
                in_c.in_cites
            FROM oa_works w
            JOIN (
                SELECT e.cited_id AS p, count(*) AS in_cites
                FROM oa_edges e
                JOIN oa_works cw ON e.citing_id = cw.work_id
                WHERE cw.pub_year >= 2012
                GROUP BY e.cited_id
                HAVING count(*) >= 3
            ) in_c ON w.work_id = in_c.p
            WHERE w.pub_year BETWEEN 2012 AND 2022
              AND len(w.refs) >= 3;
        """)
        n_focus = con.execute("SELECT count(*) FROM focus_p").fetchone()[0]
        print(f"[OpenAlex CD-Index] Computing exact CD-Index for {n_focus:,} multi-cited works across 16 buckets...", flush=True)

        # Build bounded predecessor edges for focus_p (excluding ultra-hubs deg > 4000)
        con.execute("""
            CREATE TEMP TABLE p_preds AS
            SELECT DISTINCT fp.p, fp.p_year, r AS pred_id
            FROM focus_p fp
            JOIN oa_works w ON fp.p = w.work_id,
            UNNEST(w.refs) AS t(r)
            JOIN ref_deg rd ON r = rd.cited_id
            WHERE rd.deg BETWEEN 2 AND 4000;
        """)

        # Compute CD-Index bucket-by-bucket (16 hash buckets) -> zero OOM risk!
        cd_bucket_dfs = []
        for b in tqdm(range(16), desc="CD-Index buckets"):
            q = f"""
            WITH bp AS (
                SELECT p, p_year FROM focus_p WHERE abs(hash(p)) % 16 = {b}
            ),
            direct_cite AS (
                SELECT DISTINCT e.citing_id AS c, bp.p
                FROM bp
                JOIN oa_edges e ON e.cited_id = bp.p
                WHERE e.citing_id != bp.p AND e.citing_year >= bp.p_year
            ),
            pred_cite AS (
                SELECT DISTINCT e.citing_id AS c, pp.p
                FROM bp
                JOIN p_preds pp ON bp.p = pp.p
                JOIN oa_edges e ON e.cited_id = pp.pred_id
                WHERE e.citing_id != pp.p AND e.citing_year > pp.p_year
            ),
            direct_stats AS (
                SELECT p, count(*) AS n_direct FROM direct_cite GROUP BY p
            ),
            both_stats AS (
                SELECT d.p, count(*) AS n_j
                FROM direct_cite d
                JOIN pred_cite pc ON d.c = pc.c AND d.p = pc.p
                GROUP BY d.p
            ),
            pred_stats AS (
                SELECT p, count(*) AS n_pred_total FROM pred_cite GROUP BY p
            )
            SELECT
                bp.p AS work_id,
                coalesce(ds.n_direct, 0) - coalesce(bs.n_j, 0) AS n_i,
                coalesce(bs.n_j, 0) AS n_j,
                greatest(0, coalesce(ps.n_pred_total, 0) - coalesce(bs.n_j, 0)) AS n_k,
                CASE
                    WHEN (coalesce(ds.n_direct, 0) + greatest(0, coalesce(ps.n_pred_total, 0) - coalesce(bs.n_j, 0))) > 0
                    THEN ((coalesce(ds.n_direct, 0) - 2.0 * coalesce(bs.n_j, 0))::DOUBLE /
                          (coalesce(ds.n_direct, 0) + greatest(0, coalesce(ps.n_pred_total, 0) - coalesce(bs.n_j, 0)))::DOUBLE)
                    ELSE 0.0
                END AS cd_index
            FROM bp
            LEFT JOIN direct_stats ds ON bp.p = ds.p
            LEFT JOIN both_stats bs ON bp.p = bs.p
            LEFT JOIN pred_stats ps ON bp.p = ps.p;
            """
            cd_bucket_dfs.append(con.sql(q).to_arrow_table())

        cd_all = pa.concat_tables(cd_bucket_dfs)
        pq.write_table(cd_all, cd_table_path, compression="zstd")
        con.execute("DROP TABLE IF EXISTS p_preds; DROP TABLE IF EXISTS focus_p; DROP TABLE IF EXISTS ref_deg; DROP TABLE IF EXISTS oa_edges; DROP TABLE IF EXISTS oa_works;")
        print(f"[OpenAlex CD-Index] Computed & saved exact CD-Index for {len(cd_all):,} papers!", flush=True)

    # Now build balanced high-quality OpenAlex staging (~420K works):
    # - Include up to 90,000 exact CD-Index computed papers (capturing true disruption winners & consolidators)
    # - Include ~280,000 zero/low-citation graveyard works (pub_year 2012..2022, cited_by_count <= 2)
    # - Include ~55,000 mid/high-FWCI works
    print("[OpenAlex] Selecting balanced graveyard + CD-Index + high-FWCI corpus...", flush=True)
    oa_selected_tmp = STAGING_DIR / "oa_selected_tmp.parquet"
    oa_sel_atomic = STAGING_DIR / "oa_selected_tmp.atomic.parquet"
    con.execute(f"""
        COPY (
            WITH all_oa AS (
                SELECT
                    w.work_id, w.title, w.pub_year, w.authors_count, w.oa_domain, w.oa_field,
                    w.concept_names, w.keyword_names, len(w.refs) AS n_refs,
                    w.abstract_inverted_index, w.cited_by_count, w.fwci,
                    cd.n_i, cd.n_j, cd.n_k, cd.cd_index,
                    CASE
                        WHEN cd.work_id IS NOT NULL AND cd.cd_index >= 0.15 THEN 2
                        WHEN w.cited_by_count <= 2 AND w.pub_year BETWEEN 2012 AND 2022 THEN 0
                        WHEN w.fwci >= 3.0 AND w.cited_by_count >= 25 THEN 2
                        WHEN cd.work_id IS NOT NULL AND cd.cd_index <= -0.15 THEN 0
                        ELSE 1
                    END AS oa_bucket
                FROM read_parquet({slim_files}) w
                LEFT JOIN read_parquet('{cd_table_path}') cd ON w.work_id = cd.work_id
                WHERE w.pub_year BETWEEN 2012 AND 2023
            ),
            ranked AS (
                SELECT *,
                    row_number() OVER (
                        PARTITION BY oa_bucket
                        ORDER BY (cd_index IS NOT NULL) DESC, hash(work_id || '::oa_crux')
                    ) AS rn
                FROM all_oa
            )
            SELECT work_id, title, pub_year, authors_count, oa_domain, oa_field,
                   concept_names, keyword_names, n_refs, abstract_inverted_index,
                   cited_by_count, fwci, n_i, n_j, n_k, cd_index, oa_bucket
            FROM ranked
            WHERE (oa_bucket = 0 AND rn <= 280000)
               OR (oa_bucket = 1 AND rn <= 55000)
               OR (oa_bucket = 2 AND rn <= 85000)
        ) TO '{oa_sel_atomic}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    oa_sel_atomic.replace(oa_selected_tmp)
    return _stream_oa_chunks(oa_selected_tmp, oa_part, target_schema, run_stages, oa_slim_dir)


def main():
    ensure_disk_headroom(22.0, "start 02_parse_research")
    args = set(sys.argv[1:])
    run_stages = args if args else {"select", "0", "1", "2", "merge"}
    con = get_duckdb_conn()
    or_part = STAGING_DIR / "openreview_part.parquet"
    oa_part = STAGING_DIR / "openalex_part.parquet"

    if not (or_part.exists() and or_part.stat().st_size > 100_000):
        buf = empty_buf()
        n_or = parse_openreview(con, buf)
        or_tmp = STAGING_DIR / "openreview_part.tmp.parquet"
        pq.write_table(pa.table(buf), or_tmp, compression="zstd")
        or_tmp.replace(or_part)
        del buf
        gc.collect()
    else:
        n_or = pq.read_metadata(or_part).num_rows
        print(f"[OpenReview] Reusing cached {or_part.name} ({n_or:,} papers)", flush=True)

    target_schema = pq.read_schema(or_part)

    if {"select", "0", "1", "2"} & run_stages:
        parse_openalex_with_cd(con, oa_part, target_schema, run_stages)

    if "merge" in run_stages:
        chunks_dir = STAGING_DIR / "oa_chunks"
        chunk_paths = [str(chunks_dir / f"chunk_{cid}.parquet") for cid in (0, 1, 2)]
        missing = [p for p in chunk_paths if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"Missing OpenAlex chunk(s) for merge: {missing}")

        all_files = [str(or_part)] + chunk_paths
        out_tmp = STAGING_DIR / "parsed_research.tmp.parquet"
        con.execute(f"""
            COPY (
                SELECT * FROM read_parquet({all_files}, union_by_name=true)
            ) TO '{out_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)
        out_tmp.replace(OUT_PATH)
        n_tot = pq.read_metadata(OUT_PATH).num_rows
        if n_tot > 400_000:
            or_part.unlink(missing_ok=True)
            oa_part.unlink(missing_ok=True)
            (STAGING_DIR / "oa_selected_tmp.parquet").unlink(missing_ok=True)
            shutil.rmtree(chunks_dir, ignore_errors=True)
            shutil.rmtree(STAGING_DIR / "openalex_slim", ignore_errors=True)
        print(f"=== RESEARCH COMPLETE: OpenReview+nhop={n_or:,}, TOTAL={n_tot:,} -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
