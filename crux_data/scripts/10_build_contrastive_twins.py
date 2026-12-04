"""
Step 10: Build Contrastive Lookalike Pairs (`쌍둥이 공개 처형` — `crux_twins_{train,val,test}.parquet`).

ZERO LLM, ZERO CROSS-SPLIT LEAKAGE, <1.5GB RAM STREAMING:
- Built strictly WITHIN each split (`train`, `val`, `test`) separately.
- Queries DuckDB per `_audit_source` (zero full-split Pandas DataFrame load) and streams
  each source's pairs into a single atomic `ParquetWriter` (`row_group_size=16384`).
- Uses unigram `HashingVectorizer(n_features=32_768)` + `TfidfTransformer` matching Step 08.
- Type A (Controlled Twins, weight=2.0):
  Same exact `clickability_test_id` (Upworthy RCT), same `(year, theme)` (Global Game Jam),
  or high-similarity same `(venue, year)` (OpenReview Accept vs Reject).
- Type B (Market/Research Lookalike Twins, weight=1.0):
  Same peer tier (`_audit_peer_tier`, falling back to year-stripped peer tier)
  with high surface similarity (`>= 0.22`) yet massive real-world score gap (`>= 40.0`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import FINAL_DIR, ensure_disk_headroom, get_duckdb_conn, safe_json_dumps

_YEAR_SUFFIX_RE = re.compile(r"(?:[|_](?:19|20)\d{2}(?:0)?)$")

MAX_TWINS_PER_SOURCE_SPLIT = {
    "train": 95_000,
    "val": 12_000,
    "test": 12_000,
}

HASH_DIM = 32_768
VEC_TEXT_CHARS = 500

TWIN_SCHEMA = pa.schema([
    ("twin_id", pa.large_string()),
    ("winner_item_id", pa.large_string()),
    ("loser_item_id", pa.large_string()),
    ("shared_baseline_context", pa.large_string()),
    ("winner_text", pa.large_string()),
    ("loser_text", pa.large_string()),
    ("winner_only_elements", pa.large_string()),
    ("loser_only_elements", pa.large_string()),
    ("surface_similarity", pa.float64()),
    ("winner_score_survival", pa.float64()),
    ("winner_score_disruption", pa.float64()),
    ("winner_score_efficiency", pa.float64()),
    ("winner_score_composite", pa.float64()),
    ("loser_score_survival", pa.float64()),
    ("loser_score_disruption", pa.float64()),
    ("loser_score_efficiency", pa.float64()),
    ("loser_score_composite", pa.float64()),
    ("score_gap", pa.float64()),
    ("pair_weight", pa.float64()),
    ("_audit_domain", pa.large_string()),
    ("_audit_source", pa.large_string()),
    ("_audit_group_key", pa.large_string()),
    ("_audit_is_controlled", pa.bool_()),
])


def parse_elems_set(js: str) -> List[str]:
    if not js:
        return []
    try:
        v = json.loads(js)
        return [str(x) for x in v if x] if isinstance(v, list) else []
    except Exception:
        return []


def make_twin_id(w_id: str, l_id: str) -> str:
    return hashlib.sha256(f"{w_id}::vs::{l_id}".encode("utf-8")).hexdigest()[:16]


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


def build_twins_for_split(split: str):
    in_path = FINAL_DIR / f"crux_items_{split}.parquet"
    out_path = FINAL_DIR / f"crux_twins_{split}.parquet"
    out_tmp = out_path.with_suffix(".parquet.tmp")
    print(f"=== [Twins {split}] Streaming sources from {in_path.name} ===", flush=True)

    con = get_duckdb_conn()
    sources = [
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT _audit_source FROM read_parquet('{in_path}') ORDER BY 1"
        ).fetchall()
    ]

    cap_per_source = MAX_TWINS_PER_SOURCE_SPLIT[split]
    total_twins = 0
    writer = pq.ParquetWriter(out_tmp, TWIN_SCHEMA, compression="zstd")

    try:
        for src in sources:
            rows = con.execute(
                f"""
                SELECT
                    item_id,
                    coalesce(baseline_context, '') AS baseline_context,
                    coalesce(proposal_text, '') AS proposal_text,
                    coalesce(baseline_common_elements, '[]') AS baseline_common_elements,
                    coalesce(removed_from_baseline, '[]') AS removed_from_baseline,
                    coalesce(added_novel_elements, '[]') AS added_novel_elements,
                    score_crux_composite,
                    score_survival_tier,
                    score_disruption,
                    score_crux_efficiency,
                    outcome_bucket,
                    _audit_domain,
                    _audit_group_key,
                    _audit_peer_tier,
                    _audit_is_controlled
                FROM read_parquet('{in_path}')
                WHERE _audit_source = ?
                """,
                [src],
            ).fetchall()

            n = len(rows)
            if n < 20:
                del rows
                gc.collect()
                continue

            item_ids: List[str] = [""] * n
            b_ctx: List[str] = [""] * n
            texts: List[str] = [""] * n
            active_elems: List[List[str]] = [[]] * n
            comp_arr = np.empty(n, dtype=np.float64)
            surv_arr = np.empty(n, dtype=np.float64)
            dis_arr = np.empty(n, dtype=np.float64)
            eff_arr = np.empty(n, dtype=np.float64)
            out_arr = np.empty(n, dtype=np.int8)
            doms: List[str] = [""] * n
            gkeys: List[str] = [""] * n
            peers: List[str] = [""] * n
            ctrls: List[bool] = [False] * n

            for i, r in enumerate(rows):
                (
                    iid, bc, ptxt, c_js, r_js, a_js,
                    sc_comp, sc_surv, sc_dis, sc_eff, out_b,
                    dom, gk, pt, is_c,
                ) = r
                item_ids[i] = str(iid)
                b_ctx[i] = str(bc or "")
                texts[i] = str(ptxt or "")
                c_set = set(parse_elems_set(c_js)) - set(parse_elems_set(r_js))
                active_elems[i] = list(dict.fromkeys(parse_elems_set(a_js) + sorted(c_set)))
                comp_arr[i] = float(sc_comp or 0.0)
                surv_arr[i] = float(sc_surv or 0.0)
                dis_arr[i] = float(sc_dis or 0.0)
                eff_arr[i] = float(sc_eff or 0.0)
                out_arr[i] = int(out_b or 0)
                doms[i] = str(dom or "")
                gkeys[i] = str(gk or "")
                peers[i] = str(pt or "")
                ctrls[i] = bool(is_c)
            del rows

            vec_texts = [t[:VEC_TEXT_CHARS] for t in texts]
            X = vectorize_texts_hashed(vec_texts)
            del vec_texts

            src_pairs: List[Tuple[int, int, float, float, float]] = []

            if src in ("upworthy_rct", "global_game_jam"):
                groups: Dict[str, List[int]] = {}
                for i, gk in enumerate(gkeys):
                    groups.setdefault(gk, []).append(i)
                for gk, idxs in groups.items():
                    if len(idxs) < 2:
                        continue
                    idxs_sorted = sorted(idxs, key=lambda idx: comp_arr[idx], reverse=True)
                    best_i = idxs_sorted[0]
                    worst_i = idxs_sorted[-1]
                    gap = float(comp_arr[best_i] - comp_arr[worst_i])
                    min_gap = 18.0 if src == "upworthy_rct" else 28.0
                    if gap >= min_gap:
                        sim = float((X[best_i] @ X[worst_i].T).toarray()[0, 0])
                        src_pairs.append((best_i, worst_i, sim, gap, 2.0))
                    if len(idxs_sorted) >= 4:
                        second_w = idxs_sorted[1]
                        second_l = idxs_sorted[-2]
                        gap2 = float(comp_arr[second_w] - comp_arr[second_l])
                        if gap2 >= min_gap:
                            sim2 = float((X[second_w] @ X[second_l].T).toarray()[0, 0])
                            src_pairs.append((second_w, second_l, sim2, gap2, 2.0))
            else:
                is_or = src.startswith("openreview")
                min_sim = 0.16 if is_or else 0.22
                min_gap = 32.0 if is_or else 40.0
                pair_w = 2.0 if is_or else 1.0

                tiers: Dict[str, List[int]] = {}
                for i, pt in enumerate(peers):
                    pt_broad = pt if is_or else _YEAR_SUFFIX_RE.sub("", str(pt))
                    tiers.setdefault(pt_broad, []).append(i)

                loser_use_count: Dict[int, int] = {}
                leftover_wins: List[int] = []
                all_loses: List[int] = []
                rng = np.random.default_rng(42)

                for pt_key, idxs in tiers.items():
                    if len(src_pairs) >= cap_per_source:
                        break
                    wins = [i for i in idxs if (out_arr[i] == 2 or comp_arr[i] >= 68.0)]
                    loses = [i for i in idxs if (out_arr[i] == 0 or comp_arr[i] <= 28.0)]
                    all_loses.extend(loses)
                    if not wins or not loses:
                        leftover_wins.extend(wins)
                        continue

                    if len(wins) > 2000:
                        wins = list(rng.choice(wins, size=2000, replace=False))
                    if len(loses) > 3500:
                        loses = list(rng.choice(loses, size=3500, replace=False))

                    w_arr = np.asarray(wins, dtype=np.int64)
                    l_arr = np.asarray(loses, dtype=np.int64)
                    X_w = X[w_arr]
                    X_l = X[l_arr]

                    for c0 in range(0, len(w_arr), 500):
                        if len(src_pairs) >= cap_per_source:
                            break
                        c1 = min(len(w_arr), c0 + 500)
                        S = (X_w[c0:c1] @ X_l.T).toarray()
                        for lr in range(c1 - c0):
                            wi = int(w_arr[c0 + lr])
                            sims = S[lr]
                            if float(sims.max()) < min_sim:
                                continue
                            top_k = min(8, len(l_arr))
                            cand_pos = np.argpartition(sims, -top_k)[-top_k:]
                            cand_pos = cand_pos[np.argsort(-sims[cand_pos])]
                            picked = 0
                            for lp in cand_pos:
                                sim = float(sims[lp])
                                if sim < min_sim:
                                    break
                                li = int(l_arr[lp])
                                if loser_use_count.get(li, 0) >= 3:
                                    continue
                                gap = float(comp_arr[wi] - comp_arr[li])
                                if gap >= min_gap:
                                    src_pairs.append((wi, li, sim, gap, pair_w))
                                    loser_use_count[li] = loser_use_count.get(li, 0) + 1
                                    picked += 1
                                    if picked >= 2:
                                        break

                if leftover_wins and all_loses and len(src_pairs) < cap_per_source:
                    if len(leftover_wins) > 1500:
                        leftover_wins = list(rng.choice(leftover_wins, size=1500, replace=False))
                    if len(all_loses) > 4000:
                        all_loses = list(rng.choice(all_loses, size=4000, replace=False))
                    w_arr = np.asarray(leftover_wins, dtype=np.int64)
                    l_arr = np.asarray(all_loses, dtype=np.int64)
                    X_w = X[w_arr]
                    X_l = X[l_arr]
                    fb_sim = max(min_sim, 0.24)
                    for c0 in range(0, len(w_arr), 500):
                        if len(src_pairs) >= cap_per_source:
                            break
                        c1 = min(len(w_arr), c0 + 500)
                        S = (X_w[c0:c1] @ X_l.T).toarray()
                        for lr in range(c1 - c0):
                            wi = int(w_arr[c0 + lr])
                            sims = S[lr]
                            if float(sims.max()) < fb_sim:
                                continue
                            top_k = min(6, len(l_arr))
                            cand_pos = np.argpartition(sims, -top_k)[-top_k:]
                            cand_pos = cand_pos[np.argsort(-sims[cand_pos])]
                            for lp in cand_pos:
                                sim = float(sims[lp])
                                if sim < fb_sim:
                                    break
                                li = int(l_arr[lp])
                                if loser_use_count.get(li, 0) >= 3:
                                    continue
                                gap = float(comp_arr[wi] - comp_arr[li])
                                if gap >= min_gap:
                                    src_pairs.append((wi, li, sim, gap, pair_w))
                                    loser_use_count[li] = loser_use_count.get(li, 0) + 1
                                    break

            if len(src_pairs) > cap_per_source:
                src_pairs.sort(key=lambda x: (x[4], x[2] * x[3]), reverse=True)
                src_pairs = src_pairs[:cap_per_source]

            if src_pairs:
                src_buf = {
                    "twin_id": [],
                    "winner_item_id": [],
                    "loser_item_id": [],
                    "shared_baseline_context": [],
                    "winner_text": [],
                    "loser_text": [],
                    "winner_only_elements": [],
                    "loser_only_elements": [],
                    "surface_similarity": [],
                    "winner_score_survival": [],
                    "winner_score_disruption": [],
                    "winner_score_efficiency": [],
                    "winner_score_composite": [],
                    "loser_score_survival": [],
                    "loser_score_disruption": [],
                    "loser_score_efficiency": [],
                    "loser_score_composite": [],
                    "score_gap": [],
                    "pair_weight": [],
                    "_audit_domain": [],
                    "_audit_source": [],
                    "_audit_group_key": [],
                    "_audit_is_controlled": [],
                }
                for wi, li, sim, gap, pw in src_pairs:
                    w_set = set(active_elems[wi])
                    l_set = set(active_elems[li])
                    w_only = [e for e in active_elems[wi] if e not in l_set][:12]
                    l_only = [e for e in active_elems[li] if e not in w_set][:12]

                    src_buf["twin_id"].append(make_twin_id(item_ids[wi], item_ids[li]))
                    src_buf["winner_item_id"].append(item_ids[wi])
                    src_buf["loser_item_id"].append(item_ids[li])
                    src_buf["shared_baseline_context"].append(b_ctx[wi])
                    src_buf["winner_text"].append(texts[wi])
                    src_buf["loser_text"].append(texts[li])
                    src_buf["winner_only_elements"].append(safe_json_dumps(w_only))
                    src_buf["loser_only_elements"].append(safe_json_dumps(l_only))
                    src_buf["surface_similarity"].append(round(float(sim), 4))
                    src_buf["winner_score_survival"].append(float(surv_arr[wi]))
                    src_buf["winner_score_disruption"].append(float(dis_arr[wi]))
                    src_buf["winner_score_efficiency"].append(float(eff_arr[wi]))
                    src_buf["winner_score_composite"].append(float(comp_arr[wi]))
                    src_buf["loser_score_survival"].append(float(surv_arr[li]))
                    src_buf["loser_score_disruption"].append(float(dis_arr[li]))
                    src_buf["loser_score_efficiency"].append(float(eff_arr[li]))
                    src_buf["loser_score_composite"].append(float(comp_arr[li]))
                    src_buf["score_gap"].append(round(float(gap), 4))
                    src_buf["pair_weight"].append(float(pw))
                    src_buf["_audit_domain"].append(doms[wi])
                    src_buf["_audit_source"].append(src)
                    src_buf["_audit_group_key"].append(gkeys[wi])
                    src_buf["_audit_is_controlled"].append(bool(ctrls[wi]))

                tbl = pa.table(src_buf, schema=TWIN_SCHEMA)
                writer.write_table(tbl, row_group_size=16384)
                total_twins += len(tbl)
                del src_buf, tbl

            print(f"  [{split}] {src:22s}: {len(src_pairs):,} lookalike contrast twins", flush=True)
            del X, item_ids, b_ctx, texts, active_elems, comp_arr, surv_arr, dis_arr, eff_arr, out_arr
            del doms, gkeys, peers, ctrls, src_pairs
            gc.collect()
    finally:
        writer.close()
        con.close()

    os.replace(out_tmp, out_path)
    print(f"=== Saved {out_path.name}: {total_twins:,} twins ({out_path.stat().st_size/1e6:.1f} MB) ===", flush=True)


def main():
    ensure_disk_headroom(12.0, "start 10_build_contrastive_twins")
    splits = [a for a in sys.argv[1:] if a in ("train", "val", "test")] or ["train", "val", "test"]
    for sp in splits:
        build_twins_for_split(sp)
    print("=== STEP 10 CONTRASTIVE TWINS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
