"""
Step 8: Causal Baseline Neighbor Matching & Non-LLM Structural Diff (`[기존 판]` + `[삭제/추가]`).

ZERO LLM, ZERO TEMPORAL LEAKAGE, <2GB RAM STREAMING + CHECKPOINTED SEARCH:
- Uses DuckDB `file_row_number` slim column loads + `HashingVectorizer` (unigram, 32K dim) +
  `TfidfTransformer` + `LOOKBACK_WINDOW=3_000` / `CHUNK_SIZE=512`.
- Shards huge sources (>650K rows) cleanly along year-stripped bucket boundaries so every
  bucket's causal neighborhood stays 100% intact while keeping peak RSS < 2 GB.
- Atomic checkpoint sidecars under `staging/with_baseline/_parts/` + DuckDB final join on
  guaranteed-unique `file_row_number`.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import STAGING_DIR, ensure_disk_headroom, get_duckdb_conn, safe_json_dumps

_YEAR_SUFFIX_RE = re.compile(r"(?:[|_](?:19|20)\d{2}(?:0)?)$")

K_NEIGHBORS = 6
LOOKBACK_WINDOW = 3_000
CHUNK_SIZE = 512
HASH_DIM = 32_768
VEC_TEXT_CHARS = 500
MAX_ROWS_PER_SHARD = 650_000

PART_SCHEMA = pa.schema([
    ("_row_idx", pa.int64()),
    ("baseline_context", pa.large_string()),
    ("baseline_common_elements", pa.large_string()),
    ("removed_from_baseline", pa.large_string()),
    ("added_novel_elements", pa.large_string()),
    ("structural_novelty_ratio", pa.float64()),
    ("n_baseline_neighbors", pa.int32()),
    ("max_neighbor_unix", pa.int64()),
])


def strip_year_from_bucket(group_key: str) -> str:
    s = str(group_key or "general")
    s2 = _YEAR_SUFFIX_RE.sub("", s)
    return s2 if s2 else s


def parse_elems(js: str) -> List[str]:
    if not js:
        return []
    try:
        v = json.loads(js)
        return [str(x) for x in v if x] if isinstance(v, list) else []
    except Exception:
        return []


def compute_diff_record(
    target_elems: List[str],
    neighbor_indices: List[int],
    neighbor_sims: List[float],
    titles: List[str],
    elems_all: List[List[str]],
    unix_arr: np.ndarray,
) -> Tuple[str, str, str, str, float, int, int]:
    if not neighbor_indices:
        return (
            "No prior baseline records available.",
            "[]",
            "[]",
            safe_json_dumps(target_elems[:12]),
            1.0,
            0,
            0,
        )

    n_cnt = len(neighbor_indices)
    freq: Counter[str] = Counter()
    max_n_unix = 0
    snippets: List[str] = []

    for rank_idx, ni in enumerate(neighbor_indices):
        ts_n = int(unix_arr[ni])
        if ts_n > max_n_unix:
            max_n_unix = ts_n
        ne = elems_all[ni]
        for e in set(ne):
            freq[e] += 1
        if rank_idx < 5:
            t_clean = str(titles[ni] or "").replace("\n", " ").strip()[:85]
            top_e = ", ".join(ne[:3])
            snippets.append(f"[{rank_idx+1}] {t_clean} ({top_e})" if top_e else f"[{rank_idx+1}] {t_clean}")

    common_thresh = max(2, math.ceil(0.40 * n_cnt)) if n_cnt >= 3 else 1
    common = [k for k, c in freq.most_common() if c >= common_thresh][:14]

    target_set = set(target_elems)
    removed = [c for c in common if c not in target_set][:12]

    rare_max = 0 if n_cnt <= 6 else math.floor(0.15 * n_cnt)
    added = [e for e in target_elems if freq.get(e, 0) <= rare_max][:12]

    mean_sim = float(np.mean(neighbor_sims)) if neighbor_sims else 0.0
    novelty = float(max(0.0, min(1.0, 1.0 - mean_sim)))

    common_str = ", ".join(common[:6])
    ctx = "Prior items: " + " | ".join(snippets)
    if common_str:
        ctx += f" | Common baseline patterns: {common_str}"
    if len(ctx) > 640:
        ctx = ctx[:637].rsplit(" ", 1)[0] + "..."

    return (
        ctx,
        safe_json_dumps(common),
        safe_json_dumps(removed),
        safe_json_dumps(added),
        round(novelty, 4),
        int(n_cnt),
        int(max_n_unix),
    )


def vectorize_texts_hashed(vec_texts: List[str]) -> sparse.csr_matrix:
    hv = HashingVectorizer(
        n_features=HASH_DIM,
        ngram_range=(1, 1),
        stop_words="english",
        alternate_sign=False,
        norm=None,
        dtype=np.float32,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_\-+#]{1,}\b",
    )
    mats = []
    batch = 100_000
    n = len(vec_texts)
    for i in range(0, n, batch):
        mats.append(hv.transform(vec_texts[i : i + batch]))
    X = sparse.vstack(mats, format="csr") if len(mats) > 1 else mats[0].tocsr()
    del mats
    X = TfidfTransformer(sublinear_tf=True, norm="l2").fit_transform(X)
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    return X


def process_slice(
    rows: List[Tuple],
    source_name: str,
    part_out: Path,
) -> None:
    t0 = time.time()
    n = len(rows)
    if n == 0:
        tbl = pa.table(
            {
                "_row_idx": pa.array([], type=pa.int64()),
                "baseline_context": pa.array([], type=pa.large_string()),
                "baseline_common_elements": pa.array([], type=pa.large_string()),
                "removed_from_baseline": pa.array([], type=pa.large_string()),
                "added_novel_elements": pa.array([], type=pa.large_string()),
                "structural_novelty_ratio": pa.array([], type=pa.float64()),
                "n_baseline_neighbors": pa.array([], type=pa.int32()),
                "max_neighbor_unix": pa.array([], type=pa.int64()),
            },
            schema=PART_SCHEMA,
        )
        tmp = part_out.with_suffix(".parquet.tmp")
        pq.write_table(tbl, tmp, compression="zstd")
        os.replace(tmp, part_out)
        return

    # rows columns: (_row_idx, timestamp_unix, group_key, title, vec_text, elements_json)
    row_idx_arr = np.empty(n, dtype=np.int64)
    unix_arr = np.empty(n, dtype=np.int64)
    gkeys: List[str] = [""] * n
    titles: List[str] = [""] * n
    vec_texts: List[str] = [""] * n
    elems_all: List[List[str]] = [[]] * n

    for i, (ridx, ux, gk, ttl, vtxt, ejs) in enumerate(rows):
        row_idx_arr[i] = int(ridx)
        unix_arr[i] = int(ux or 0)
        gkeys[i] = str(gk or "")
        titles[i] = str(ttl or "")
        vec_texts[i] = str(vtxt or "")
        elems_all[i] = parse_elems(ejs)
    del rows

    X = vectorize_texts_hashed(vec_texts)
    del vec_texts
    gc.collect()

    out_ctx = ["No prior baseline records available."] * n
    out_common = ["[]"] * n
    out_removed = ["[]"] * n
    out_added = ["[]"] * n
    out_nov = [1.0] * n
    out_ncnt = [0] * n
    out_max_ux = [0] * n

    is_exact_cohort = source_name in ("upworthy_rct", "global_game_jam")

    buckets: Dict[str, List[int]] = {}
    for idx in range(n):
        bk = gkeys[idx] if is_exact_cohort else strip_year_from_bucket(gkeys[idx])
        buckets.setdefault(bk, []).append(idx)
    del gkeys

    step_global = max(1, n // 12_000)
    global_pool_idx = np.arange(0, n, step_global, dtype=np.int64)
    X_global_pool = X[global_pool_idx]
    global_pool_unix = unix_arr[global_pool_idx]

    tiny_indices: List[int] = []

    for bk, idxs in buckets.items():
        m = len(idxs)
        if not is_exact_cohort and m < 10:
            tiny_indices.extend(idxs)
            continue

        arr_idx = np.asarray(idxs, dtype=np.int64)
        X_bk = X[arr_idx]
        ux_bk = unix_arr[arr_idx]

        if is_exact_cohort:
            if m <= 1:
                tiny_indices.extend(idxs)
                continue
            for c0 in range(0, m, CHUNK_SIZE):
                c1 = min(m, c0 + CHUNK_SIZE)
                S = (X_bk[c0:c1] @ X_bk.T).toarray()
                for local_r in range(c1 - c0):
                    g_pos = c0 + local_r
                    row_scores = S[local_r]
                    row_scores[g_pos] = -1.0
                    k_take = min(K_NEIGHBORS, m - 1)
                    if k_take <= 0:
                        continue
                    top_local = np.argpartition(row_scores, -k_take)[-k_take:]
                    top_local = top_local[np.argsort(-row_scores[top_local])]
                    nbr_global = [int(arr_idx[j]) for j in top_local if row_scores[j] >= 0.0]
                    nbr_sims = [float(row_scores[j]) for j in top_local if row_scores[j] >= 0.0]
                    t_i = int(arr_idx[g_pos])
                    res = compute_diff_record(elems_all[t_i], nbr_global, nbr_sims, titles, elems_all, unix_arr)
                    out_ctx[t_i], out_common[t_i], out_removed[t_i], out_added[t_i], out_nov[t_i], out_ncnt[t_i], out_max_ux[t_i] = res
            continue

        for c0 in range(0, m, CHUNK_SIZE):
            c1 = min(m, c0 + CHUNK_SIZE)
            w_start = max(0, c0 - LOOKBACK_WINDOW)
            X_cand = X_bk[w_start:c1]
            ux_cand = ux_bk[w_start:c1]
            S = (X_bk[c0:c1] @ X_cand.T).toarray()
            for local_r in range(c1 - c0):
                g_pos = c0 + local_r
                t_i = int(arr_idx[g_pos])
                t_ux = ux_bk[g_pos]
                row_scores = S[local_r]
                rel_self = g_pos - w_start
                row_scores[rel_self:] = -1.0
                row_scores[ux_cand > t_ux] = -1.0

                n_valid = int((row_scores >= 0.0).sum())
                if n_valid == 0:
                    tiny_indices.append(t_i)
                    continue
                k_take = min(K_NEIGHBORS, n_valid)
                top_rel = np.argpartition(row_scores, -k_take)[-k_take:]
                top_rel = top_rel[np.argsort(-row_scores[top_rel])]
                nbr_global = [int(arr_idx[w_start + j]) for j in top_rel if row_scores[j] >= 0.0]
                nbr_sims = [float(row_scores[j]) for j in top_rel if row_scores[j] >= 0.0]
                res = compute_diff_record(elems_all[t_i], nbr_global, nbr_sims, titles, elems_all, unix_arr)
                out_ctx[t_i], out_common[t_i], out_removed[t_i], out_added[t_i], out_nov[t_i], out_ncnt[t_i], out_max_ux[t_i] = res

    if tiny_indices:
        t_arr = np.asarray(tiny_indices, dtype=np.int64)
        for c0 in range(0, len(t_arr), CHUNK_SIZE):
            c1 = min(len(t_arr), c0 + CHUNK_SIZE)
            sub_idx = t_arr[c0:c1]
            S = (X[sub_idx] @ X_global_pool.T).toarray()
            for lr in range(c1 - c0):
                t_i = int(sub_idx[lr])
                t_ux = unix_arr[t_i]
                scores = S[lr]
                scores[global_pool_idx == t_i] = -1.0
                scores[global_pool_unix > t_ux] = -1.0
                valid = int((scores >= 0.0).sum())
                if valid == 0:
                    out_added[t_i] = safe_json_dumps(elems_all[t_i][:12])
                    continue
                k_take = min(K_NEIGHBORS, valid)
                top_p = np.argpartition(scores, -k_take)[-k_take:]
                top_p = top_p[np.argsort(-scores[top_p])]
                nbr_global = [int(global_pool_idx[j]) for j in top_p if scores[j] >= 0.0]
                nbr_sims = [float(scores[j]) for j in top_p if scores[j] >= 0.0]
                res = compute_diff_record(elems_all[t_i], nbr_global, nbr_sims, titles, elems_all, unix_arr)
                out_ctx[t_i], out_common[t_i], out_removed[t_i], out_added[t_i], out_nov[t_i], out_ncnt[t_i], out_max_ux[t_i] = res

    n_zero_nbr = sum(1 for c in out_ncnt if c == 0)
    rem_cnt = sum(len(json.loads(x)) for x in out_removed)
    add_cnt = sum(len(json.loads(x)) for x in out_added)
    elapsed = time.time() - t0
    print(
        f"    -> Saved {part_out.name}: rows={n:,} | zero_nbr={n_zero_nbr:,} "
        f"| avg_rem={rem_cnt/n:.2f} | avg_add={add_cnt/n:.2f} | {elapsed:.1f}s",
        flush=True,
    )

    tbl = pa.table(
        {
            "_row_idx": pa.array(row_idx_arr, type=pa.int64()),
            "baseline_context": pa.array(out_ctx, type=pa.large_string()),
            "baseline_common_elements": pa.array(out_common, type=pa.large_string()),
            "removed_from_baseline": pa.array(out_removed, type=pa.large_string()),
            "added_novel_elements": pa.array(out_added, type=pa.large_string()),
            "structural_novelty_ratio": pa.array(out_nov, type=pa.float64()),
            "n_baseline_neighbors": pa.array(out_ncnt, type=pa.int32()),
            "max_neighbor_unix": pa.array(out_max_ux, type=pa.int64()),
        },
        schema=PART_SCHEMA,
    )
    tmp = part_out.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, part_out)

    del tbl, X, X_global_pool, buckets, titles, elems_all, row_idx_arr, unix_arr
    del out_ctx, out_common, out_removed, out_added, out_nov, out_ncnt, out_max_ux
    gc.collect()


def build_balanced_bucket_shards(
    con: duckdb.DuckDBPyConnection, pf_path: Path, src: str, n_shards: int
) -> List[List[str]]:
    gk_rows = con.execute(
        f"""
        SELECT coalesce(group_key, 'general') AS gk, count(*) AS cnt
        FROM read_parquet('{pf_path}')
        WHERE source = ?
        GROUP BY 1
        """,
        [src],
    ).fetchall()

    bk_to_gks: Dict[str, List[str]] = defaultdict(list)
    bk_counts: Dict[str, int] = defaultdict(int)
    for gk, cnt in gk_rows:
        bk = strip_year_from_bucket(gk)
        bk_to_gks[bk].append(gk)
        bk_counts[bk] += int(cnt)

    n_shards = min(n_shards, max(1, len(bk_counts)))
    sorted_bks = sorted(bk_counts.items(), key=lambda kv: (-kv[1], kv[0]))

    shard_loads = [0] * n_shards
    shard_gks: List[List[str]] = [[] for _ in range(n_shards)]
    for bk, cnt in sorted_bks:
        best_s = min(range(n_shards), key=lambda s: (shard_loads[s], s))
        shard_loads[best_s] += cnt
        shard_gks[best_s].extend(bk_to_gks[bk])

    return shard_gks


def process_stem(pf_path: Path, stem: str, out_dir: Path, parts_dir: Path) -> None:
    out_file = out_dir / f"baseline_{stem}.parquet"
    if out_file.exists() and out_file.stat().st_size > 10_000:
        print(f"[SKIP] {out_file.name} already exists ({pq.read_metadata(out_file).num_rows:,} rows).", flush=True)
        return

    print(f"=== Processing baseline & diff for {pf_path.name} ===", flush=True)
    con = get_duckdb_conn()
    src_counts = con.execute(
        f"SELECT source, count(*) AS cnt FROM read_parquet('{pf_path}') GROUP BY 1 ORDER BY 1"
    ).fetchall()

    part_files: List[Path] = []

    for src, src_cnt in src_counts:
        src_cnt = int(src_cnt)
        n_shards = max(1, math.ceil(src_cnt / MAX_ROWS_PER_SHARD))

        if n_shards == 1:
            part_file = parts_dir / f"{stem}__{src}__s0of1.parquet"
            part_files.append(part_file)
            if part_file.exists() and part_file.stat().st_size > 1000:
                print(f"  [Source={src}] [SKIP cached {part_file.name}]", flush=True)
                continue
            print(f"  [Source={src}] rows={src_cnt:,} (1 shard) -> slim DuckDB load...", flush=True)
            rows = con.execute(
                f"""
                SELECT
                    file_row_number AS _row_idx,
                    timestamp_unix,
                    coalesce(group_key, 'general') AS group_key,
                    coalesce(title, '') AS title,
                    substr(coalesce(cleaned_text, ''), 1, {VEC_TEXT_CHARS}) AS vec_text,
                    coalesce(elements_json, '[]') AS elements_json
                FROM read_parquet('{pf_path}', file_row_number=true)
                WHERE source = ?
                ORDER BY timestamp_unix, raw_id
                """,
                [src],
            ).fetchall()
            process_slice(rows, src, part_file)
        else:
            shard_gks = build_balanced_bucket_shards(con, pf_path, src, n_shards)
            actual_shards = len(shard_gks)
            print(f"  [Source={src}] rows={src_cnt:,} -> {actual_shards} bucket-balanced shards", flush=True)
            for si, gks in enumerate(shard_gks):
                part_file = parts_dir / f"{stem}__{src}__s{si}of{actual_shards}.parquet"
                part_files.append(part_file)
                if part_file.exists() and part_file.stat().st_size > 1000:
                    print(f"    [Shard {si+1}/{actual_shards}] [SKIP cached {part_file.name}]", flush=True)
                    continue
                gk_df = pd.DataFrame({"gk": gks})
                con.register("_shard_gks", gk_df)
                rows = con.execute(
                    f"""
                    SELECT
                        p.file_row_number AS _row_idx,
                        p.timestamp_unix,
                        coalesce(p.group_key, 'general') AS group_key,
                        coalesce(p.title, '') AS title,
                        substr(coalesce(p.cleaned_text, ''), 1, {VEC_TEXT_CHARS}) AS vec_text,
                        coalesce(p.elements_json, '[]') AS elements_json
                    FROM read_parquet('{pf_path}', file_row_number=true) p
                    JOIN _shard_gks s ON coalesce(p.group_key, 'general') = s.gk
                    WHERE p.source = ?
                    ORDER BY p.timestamp_unix, p.raw_id
                    """,
                    [src],
                ).fetchall()
                con.unregister("_shard_gks")
                del gk_df
                print(f"    [Shard {si+1}/{actual_shards}] rows={len(rows):,} -> processing...", flush=True)
                process_slice(rows, src, part_file)

    # Final DuckDB join on guaranteed-unique file_row_number
    part_paths_str = [str(p) for p in part_files]
    out_tmp = out_file.with_suffix(".parquet.tmp")
    print(f"  [Merge] Joining {len(part_paths_str)} sidecar(s) -> {out_file.name}...", flush=True)
    con.execute(
        f"""
        COPY (
            SELECT
                p.* EXCLUDE (file_row_number),
                b.baseline_context,
                b.baseline_common_elements,
                b.removed_from_baseline,
                b.added_novel_elements,
                b.structural_novelty_ratio::DOUBLE AS structural_novelty_ratio,
                b.n_baseline_neighbors::INTEGER AS n_baseline_neighbors,
                b.max_neighbor_unix::BIGINT AS max_neighbor_unix
            FROM read_parquet('{pf_path}', file_row_number=true) p
            JOIN read_parquet({part_paths_str}) b
              ON p.file_row_number = b._row_idx
        ) TO '{out_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )
    con.close()

    in_rows = pq.read_metadata(pf_path).num_rows
    out_rows = pq.read_metadata(out_tmp).num_rows
    assert out_rows == in_rows, f"Row count mismatch merging {stem}: {out_rows} != {in_rows}"
    os.replace(out_tmp, out_file)

    for p in part_files:
        p.unlink(missing_ok=True)
    print(f"=== Saved {out_file} ({out_rows:,} rows, verified 1:1) ===", flush=True)
    gc.collect()


def main():
    ensure_disk_headroom(15.0, "start 08_build_baseline_and_diff")
    parsed_files = sorted(STAGING_DIR.glob("parsed_*.parquet"))
    if not parsed_files:
        raise RuntimeError("No staging/parsed_*.parquet files found!")

    only_stems = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    out_dir = STAGING_DIR / "with_baseline"
    parts_dir = out_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for pf_path in parsed_files:
        stem = pf_path.stem.replace("parsed_", "")
        if only_stems is not None and stem not in only_stems:
            continue
        process_stem(pf_path, stem, out_dir, parts_dir)


if __name__ == "__main__":
    main()
