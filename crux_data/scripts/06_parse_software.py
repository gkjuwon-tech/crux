"""
Step 6: Parse Domain 5 (Software & Open Source) from `ibragim-bad/github-repos-metadata-40M`
(40,058,194 repos) + live `api.deps.dev` downstream dependent enrichment.

Protections built in (ZERO LLM):
- Mine 3 (Broken Period Audit): Audits yearly repo counts & mean stars/forks/PRs to ensure no dead period contaminates labels.
- Mine 1 (Graveyard Preservation): Stratified sampling keeps ~700,000 diverse repos at 72% graveyard (0-1 stars, 0 forks, 0 PRs),
  15% mid, 13% breakout across all top programming languages and years.
- Revealed Preference over Vanity Stars: weights `forks_count` + `last_pr_id` + real `deps.dev` downstream dependents
  higher than raw `watchers_count` (stars), and penalizes bloated repos vs lean high-impact tools.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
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

OUT_PATH = STAGING_DIR / "parsed_software.parquet"

_SYSTEM_FOR_LANG = {
    "Python": "pypi",
    "JavaScript": "npm",
    "TypeScript": "npm",
    "Rust": "cargo",
    "Go": "go",
}


async def fetch_pkg_dependents(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    system: str,
    pkg_name: str,
) -> Optional[int]:
    if not pkg_name or len(pkg_name) > 100:
        return None
    async with sem:
        try:
            u1 = f"https://api.deps.dev/v3/systems/{system}/packages/{pkg_name}"
            async with session.get(u1, timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status != 200:
                    return None
                data = await r.json()
            vers = data.get("versions") or []
            if not vers:
                return None
            # Prefer default version or last version
            ver = None
            for v in reversed(vers):
                if v.get("isDefault"):
                    ver = v.get("versionKey", {}).get("version")
                    break
            if not ver:
                ver = vers[-1].get("versionKey", {}).get("version")
            if not ver:
                return None
            u2 = f"https://api.deps.dev/v3alpha/systems/{system}/packages/{pkg_name}/versions/{ver}:dependents"
            async with session.get(u2, timeout=aiohttp.ClientTimeout(total=5)) as r2:
                if r2.status != 200:
                    return None
                d2 = await r2.json()
                return int(d2.get("dependentCount", 0) or 0)
        except Exception:
            return None


async def enrich_deps_dev(candidates: List[Tuple[str, str, str]]) -> Dict[str, int]:
    """candidates: list of (repo_name, system, pkg_name). Returns repo_name -> dependentCount."""
    sem = asyncio.Semaphore(25)
    connector = aiohttp.TCPConnector(limit=30)
    results: Dict[str, int] = {}
    async with aiohttp.ClientSession(connector=connector, headers={"User-Agent": "CRUX-Research/1.0"}) as session:
        tasks = [
            fetch_pkg_dependents(session, sem, sys_name, pkg)
            for (_, sys_name, pkg) in candidates
        ]
        vals = await asyncio.gather(*tasks, return_exceptions=True)
        for (repo_name, _, _), val in zip(candidates, vals):
            if isinstance(val, int):
                results[repo_name] = val
    return results


def main():
    ensure_disk_headroom(18.0, "start 06_parse_software")
    gh_raw_dir = RAW_DIR / "software" / "github_40m"
    gh_raw_dir.mkdir(parents=True, exist_ok=True)

    shard_paths: List[str] = []
    for i in range(6):
        fname = f"data/full-0000{i}-of-00006.parquet"
        print(f"[GitHub 40M] Ensuring {fname} ...", flush=True)
        lp = hf_hub_download(
            repo_id="ibragim-bad/github-repos-metadata-40M",
            filename=fname,
            repo_type="dataset",
            local_dir=str(gh_raw_dir),
        )
        shard_paths.append(lp)

    con = get_duckdb_conn()

    slim_path = STAGING_DIR / "gh_40m_stratified_tmp.parquet"
    if slim_path.exists() and slim_path.stat().st_size > 10_000_000:
        print(f"[GitHub 40M] Reusing cached stratified sample {slim_path} ...", flush=True)
    else:
        # 1. Yearly distribution & Mine 3 broken-period audit across ALL 40M rows
        print("[GitHub 40M] Auditing yearly distributions across full 40M repos...", flush=True)
        audit_rows = con.execute(f"""
            SELECT
                year(try_cast(created_at AS TIMESTAMP)) AS yr,
                count(*) AS n_total,
                count(*) FILTER (WHERE description IS NOT NULL AND length(trim(description)) >= 20) AS n_desc,
                avg(greatest(coalesce(watchers_count, 0), 0)) AS avg_stars,
                avg(greatest(coalesce(forks_count, 0), 0)) AS avg_forks,
                avg(greatest(coalesce(last_pr_id, 0), 0)) AS avg_prs
            FROM read_parquet({shard_paths})
            GROUP BY 1
            HAVING yr BETWEEN 2008 AND 2026
            ORDER BY 1
        """).fetchall()
        valid_years = []
        for yr, nt, nd, astars, aforks, aprs in audit_rows:
            print(f"  Year {yr}: total={nt:,}, with_desc={nd:,}, avg_stars={astars:.2f}, avg_forks={aforks:.2f}, avg_prs={aprs:.2f}", flush=True)
            if nd >= 10000 and yr <= 2025:
                valid_years.append(int(yr))

        # 2. Stratified sampling from 40M preserving 72% graveyard (0-1 stars, 0 forks), 15% mid, 13% breakout!
        # Also prioritize English/clean descriptions >= 25 chars and non-empty code size > 0.
        yr_tuple = tuple(valid_years) if valid_years else tuple(range(2012, 2026))
        print(f"[GitHub 40M] Extracting ~700K stratified repos for years {yr_tuple[0]}..{yr_tuple[-1]} ...", flush=True)
        con.execute(f"""
            COPY (
                WITH base AS (
                    SELECT
                        repo_name,
                        coalesce(nullif(trim(language), ''), 'Unknown') AS lang,
                        year(try_cast(created_at AS TIMESTAMP)) AS yr,
                        epoch(try_cast(created_at AS TIMESTAMP))::BIGINT AS ts_unix,
                        trim(description) AS desc_txt,
                        coalesce(license_key, 'none') AS license_key,
                        greatest(coalesce(forks_count, 0), 0)::DOUBLE AS forks,
                        greatest(coalesce(watchers_count, 0), 0)::DOUBLE AS stars,
                        greatest(coalesce(size, 1.0), 1.0)::DOUBLE AS repo_size,
                        greatest(coalesce(last_pr_id, 0), 0)::DOUBLE AS prs,
                        CASE
                            WHEN coalesce(watchers_count, 0) <= 1 AND coalesce(forks_count, 0) <= 0 AND coalesce(last_pr_id, 0) <= 1 THEN 0
                            WHEN coalesce(watchers_count, 0) >= 35 OR coalesce(forks_count, 0) >= 8 OR coalesce(last_pr_id, 0) >= 25 THEN 2
                            ELSE 1
                        END AS bucket
                    FROM read_parquet({shard_paths})
                    WHERE description IS NOT NULL
                      AND length(trim(description)) BETWEEN 24 AND 1200
                      AND coalesce(size, 0) > 0
                      AND (description_language IS NULL OR description_language = 'en')
                      AND year(try_cast(created_at AS TIMESTAMP)) IN {yr_tuple}
                      AND lower(description) NOT LIKE '%my first%'
                      AND lower(description) NOT LIKE '%homework%'
                      AND lower(description) NOT LIKE '%leetcode%'
                      AND lower(description) NOT LIKE '%dotfiles%'
                      AND lower(description) NOT LIKE '%config files for my github profile%'
                ),
                sampled AS (
                    SELECT *,
                        row_number() OVER (PARTITION BY bucket ORDER BY hash(repo_name || '::crux')) AS rn
                    FROM base
                )
                SELECT * FROM sampled
                WHERE (bucket = 0 AND rn <= 504000)
                   OR (bucket = 1 AND rn <= 105000)
                   OR (bucket = 2 AND rn <= 91000)
            ) TO '{slim_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

    # Read stratified sample to enrich top + mid + fail candidates with real deps.dev dependents
    rows = con.execute(f"SELECT repo_name, lang, yr, ts_unix, desc_txt, license_key, forks, stars, repo_size, prs, bucket FROM read_parquet('{slim_path}')").fetchall()
    print(f"[GitHub 40M] Stratified sample loaded: {len(rows):,} repos.", flush=True)

    # Select up to 3,600 package-ecosystem candidates (PyPI/npm/Cargo/Go) across bucket 2, 1, and 0
    cands_by_bucket: Dict[int, List[Tuple[str, str, str]]] = {0: [], 1: [], 2: []}
    for r in rows:
        repo_name, lang, _, _, _, _, forks, stars, _, prs, bucket = r
        sys_name = _SYSTEM_FOR_LANG.get(lang)
        if not sys_name or "/" not in repo_name:
            continue
        pkg = repo_name.split("/", 1)[1].strip()
        if sys_name == "go":
            pkg = f"github.com%2F{repo_name.replace('/', '%2F')}"
        if len(cands_by_bucket[bucket]) < (1800 if bucket == 2 else 900):
            cands_by_bucket[bucket].append((repo_name, sys_name, pkg))

    all_cands = cands_by_bucket[2] + cands_by_bucket[1] + cands_by_bucket[0]
    print(f"[deps.dev] Querying live downstream dependents for {len(all_cands)} packages (win/mid/fail mix)...", flush=True)
    dep_counts = asyncio.run(enrich_deps_dev(all_cands))
    print(f"[deps.dev] Matched {len(dep_counts):,} real packages ({sum(1 for v in dep_counts.values() if v > 0):,} with >0 downstream dependents).", flush=True)

    buf = {
        "raw_id": [], "source": [], "domain": [], "timestamp_year": [], "timestamp_unix": [],
        "peer_tier": [], "group_key": [], "title": [], "raw_text": [], "cleaned_text": [],
        "elements_json": [], "complexity_raw": [], "hype_density": [],
        "survival_raw": [], "disruption_raw": [], "disruption_is_native_cd": [],
        "efficiency_raw": [], "is_controlled_experiment": [],
        "raw_outcome_label": [], "raw_metrics_json": [],
    }

    for repo_name, lang, yr, ts_unix, desc_txt, license_key, forks, stars, repo_size, prs, bucket in tqdm(rows, desc="Build GH Parquet"):
        proj_slug = repo_name.split("/", 1)[-1].replace("-", " ").replace("_", " ").strip()
        raw_text = f"{proj_slug} ({lang}): {desc_txt}"
        cleaned = clean_proposal_text(raw_text)
        if len(cleaned) < 20:
            continue

        forks = max(0.0, float(forks or 0.0))
        stars = max(0.0, float(stars or 0.0))
        prs = max(0.0, float(prs or 0.0))
        repo_size = max(1.0, float(repo_size or 1.0))

        ext_deps = dep_counts.get(repo_name)
        dep_bonus = 2.0 * math.log1p(max(0.0, float(ext_deps))) if (ext_deps is not None and ext_deps > 0) else 0.0

        # Survival favors real usage (forks + PR velocity + external deps) over bookmark stars
        surv = (
            0.45 * math.log1p(forks)
            + 0.35 * math.log1p(prs)
            + 0.20 * math.log1p(stars)
            + dep_bonus
        )
        # Disruption: downstream dependents + fork-to-star conversion (people actually adapting the code)
        fork_ratio = math.log1p(forks) / max(math.log1p(stars), 0.7) if stars >= 5 else (1.0 if forks >= 2 else 0.0)
        disrupt = dep_bonus + 0.6 * fork_ratio + 0.2 * math.log1p(prs) - (0.3 if stars >= 50 and forks <= 1 and prs <= 1 else 0.0)
        comp = 1.0 + 0.35 * math.log1p(max(repo_size, 1.0)) + 0.1 * len(cleaned.split()) / 20.0
        eff = surv / max(comp, 1.0)

        final_bucket = int(bucket)
        if ext_deps is not None and ext_deps >= 20:
            final_bucket = 2

        kws = extract_core_keywords(f"{proj_slug} {desc_txt}", max_k=12)
        elements = list(dict.fromkeys([f"lang:{lang.lower()}", f"lic:{license_key.lower()}"] + kws))[:18]

        buf["raw_id"].append(repo_name)
        buf["source"].append("github_40m")
        buf["domain"].append("software")
        buf["timestamp_year"].append(int(yr))
        buf["timestamp_unix"].append(int(ts_unix or 0))
        buf["peer_tier"].append(f"gh|{lang.lower()}|{int(yr)}")
        buf["group_key"].append(f"gh|{lang.lower()}|{int(yr)}")
        buf["title"].append(f"{repo_name}: {desc_txt[:140]}")
        buf["raw_text"].append(raw_text[:2000])
        buf["cleaned_text"].append(cleaned)
        buf["elements_json"].append(safe_json_dumps(elements))
        buf["complexity_raw"].append(float(comp))
        buf["hype_density"].append(compute_hype_density(raw_text))
        buf["survival_raw"].append(float(surv))
        buf["disruption_raw"].append(float(disrupt))
        buf["disruption_is_native_cd"].append(False)
        buf["efficiency_raw"].append(float(eff))
        buf["is_controlled_experiment"].append(False)
        buf["raw_outcome_label"].append(final_bucket)
        buf["raw_metrics_json"].append(safe_json_dumps({
            "stars": stars, "forks": forks, "prs": prs, "size_kb": repo_size,
            "deps_dev_dependents": ext_deps, "lang": lang,
        }))

    tbl = pa.table(buf)
    pq.write_table(tbl, OUT_PATH, compression="zstd")
    slim_path.unlink(missing_ok=True)
    # Remove raw 2GB GitHub shards now that staging Parquet is verified
    shutil.rmtree(gh_raw_dir, ignore_errors=True)
    print(f"=== SOFTWARE COMPLETE: {len(tbl):,} repos saved -> {OUT_PATH} | Free disk: {ensure_disk_headroom(15.0):.2f} GB ===", flush=True)


if __name__ == "__main__":
    main()
