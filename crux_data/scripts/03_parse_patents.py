"""
Step 3: Parse Domain 2 (Inventions & Patents) from `trentmkelly/uspto-patent-data` (2.7M filings).

Signals extracted (ZERO LLM):
- Real-money survival: USPTO maintenance fee payments (M1551/M2551/M3551 Year 4, M1552 Year 8, M1553 Year 12),
  expired due to non-payment (EXP), vs abandoned after office actions (CTNF/CTFR + ABN / Abandoned status).
- Examiner pushback vs originality: number of non-final/final obviousness/prior-art rejections (CTNF/CTFR)
  and downstream child continuation/divisional inventions (`childContinuityBag`).
- Peer tier: `(entity_size_tier, filing_year, cpc_section)` so Micro/Small solo inventors are never compared unfairly
  against mega-corporations.
- Strict outcome filter: excludes still-pending applications so recent filings without verdicts never pollute graveyard stats.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_THREADS,
    RAW_DIR,
    STAGING_DIR,
    clean_proposal_text,
    compute_hype_density,
    ensure_disk_headroom,
    extract_core_keywords,
    get_duckdb_conn,
    safe_json_dumps,
)

# Standard CPC 3-character class descriptions (deterministic technical context enrichment)
CPC_CLASS_NAMES: Dict[str, str] = {
    "A01": "agriculture forestry animal husbandry hunting trapping fishing",
    "A21": "baking edible doughs",
    "A23": "foods foodstuffs treatment preservation",
    "A41": "wearing apparel clothing",
    "A43": "footwear",
    "A45": "hand travelling articles",
    "A47": "furniture domestic articles appliances",
    "A61": "medical veterinary science hygiene diagnosis therapy surgery pharma",
    "A62": "life-saving fire-fighting",
    "A63": "sports games amusements",
    "B01": "physical chemical processes laboratory apparatus catalysis separation",
    "B02": "crushing pulverising disintegrating",
    "B05": "spraying atomising applying liquids",
    "B21": "mechanical metal-working without removing material",
    "B22": "casting powder metallurgy",
    "B23": "machine tools metal-working",
    "B24": "grinding polishing",
    "B25": "hand tools portable power tools manipulators robotics",
    "B29": "working of plastics 3d printing molding",
    "B32": "layered products laminates",
    "B41": "printing lining machines typewriters",
    "B60": "vehicles in general automotive electric vehicles",
    "B61": "railways",
    "B62": "land vehicles cycles bicycles",
    "B63": "ships marine vessels",
    "B64": "aircraft aviation spacecraft drones",
    "B65": "conveying packing storing handling materials",
    "B66": "hoisting lifting hauling cranes",
    "C01": "inorganic chemistry",
    "C02": "treatment of water waste water sewage",
    "C03": "glass mineral wool",
    "C04": "cements concrete ceramics",
    "C07": "organic chemistry pharmaceuticals molecular synthesis",
    "C08": "organic macromolecular compounds polymers resins",
    "C09": "dyes paints polishes adhesives",
    "C10": "petroleum gas coke fuels lubricants",
    "C11": "animal vegetable oils fats waxes detergents",
    "C12": "biochemistry beer spirits microbiology genetics enzymes",
    "C21": "metallurgy of iron",
    "C22": "metallurgy alloys",
    "C23": "coating metallic material surface treatment",
    "C25": "electrolytic electrophoretic processes batteries electroplating",
    "D01": "natural artificial threads fibres textiles",
    "D06": "treatment of textiles laundering",
    "E01": "construction of roads railways bridges",
    "E02": "hydraulic engineering foundations soil shifting",
    "E03": "water supply sewerage",
    "E04": "building structures architecture",
    "E05": "locks keys window door fittings",
    "E06": "doors windows shutters ladders",
    "E21": "earth drilling mining oil gas extraction",
    "F01": "machines engines steam",
    "F02": "combustion engines",
    "F03": "machines engines for liquids wind motors",
    "F04": "positive-displacement machines pumps compressors",
    "F15": "fluid-pressure actuators hydraulics pneumatics",
    "F16": "engineering elements mechanical joints gears valves bearings",
    "F17": "storing distributing gases liquids",
    "F21": "lighting",
    "F23": "combustion apparatus burners",
    "F24": "heating ranges ventilating hvac",
    "F25": "refrigeration cooling ice heat pumps",
    "F28": "heat exchange heat exchangers",
    "F41": "weapons defense",
    "F42": "ammunition blasting",
    "G01": "measuring testing sensors metrology radar",
    "G02": "optics lenses displays photonics",
    "G03": "photography cinematography lithography holography",
    "G04": "horology time measurement",
    "G05": "controlling regulating autonomous control",
    "G06": "computing calculating counting machine learning software algorithms",
    "G07": "checking devices vending tickets",
    "G08": "signalling traffic control security alarms",
    "G09": "educating cryptography display advertising",
    "G10": "musical instruments acoustics speech audio processing",
    "G11": "information storage memory disks",
    "G16": "information communication technology bioinformatics healthcare informatics",
    "G21": "nuclear physics nuclear engineering",
    "H01": "electric elements semiconductors batteries antennas capacitors",
    "H02": "generation conversion distribution of electric power motors inverters",
    "H03": "electronic circuitry oscillators amplifiers modulators",
    "H04": "electric communication technique wireless networks video audio transmission",
    "H05": "electric techniques printed circuits lighting plasma",
    "H10": "semiconductor devices solid-state electric devices transistors leds",
    "Y02": "technologies for mitigation or adaptation against climate change",
    "Y10": "technical subjects covered by former uspc",
}

OUT_PATH = STAGING_DIR / "parsed_patents.parquet"


def parse_year_to_unix(date_str: str | None) -> tuple[int, int]:
    if not date_str:
        return 0, 0
    s = str(date_str).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            y = int(s[:4])
            m = int(s[5:7])
            d = int(s[8:10])
            import datetime
            dt = datetime.datetime(max(1970, min(2030, y)), max(1, min(12, m)), max(1, min(28, d)), tzinfo=datetime.timezone.utc)
            return y, int(dt.timestamp())
        except Exception:
            pass
    try:
        y = int(s[:4])
        import datetime
        dt = datetime.datetime(max(1970, min(2030, y)), 6, 15, tzinfo=datetime.timezone.utc)
        return y, int(dt.timestamp())
    except Exception:
        return 0, 0


def main():
    ensure_disk_headroom(20.0, "start 03_parse_patents")
    raw_pat_dir = RAW_DIR / "patents_uspto"
    raw_pat_dir.mkdir(parents=True, exist_ok=True)
    part_dir = STAGING_DIR / "patents_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files("trentmkelly/uspto-patent-data", repo_type="dataset")
    parquet_files = sorted(f for f in repo_files if f.startswith("data/") and f.endswith(".parquet"))
    print(f"Found {len(parquet_files)} USPTO parquet shards across 2021-2026.", flush=True)

    # Group by year so we process cleanly and free disk after each year
    cli_args = set(sys.argv[1:])
    yr_filter = {a for a in cli_args if a.isdigit()}
    do_merge = (not cli_args) or ("merge" in cli_args)

    by_year: Dict[str, List[str]] = {}
    for f in parquet_files:
        yr = f.split("/")[-1].split("-")[0]
        if not yr_filter or yr in yr_filter:
            by_year.setdefault(yr, []).append(f)

    total_written = 0
    con = get_duckdb_conn()

    for yr, files in sorted(by_year.items()):
        year_out = part_dir / f"patents_{yr}.parquet"
        if year_out.exists() and year_out.stat().st_size > 10_000:
            n_exist = pq.read_metadata(year_out).num_rows
            print(f"[SKIP YEAR {yr}] Already parsed {n_exist:,} decided patents -> {year_out.name}")
            total_written += n_exist
            continue

        year_raw_dir = raw_pat_dir / yr
        year_raw_dir.mkdir(parents=True, exist_ok=True)
        local_paths: List[str] = []
        print(f"[USPTO {yr}] Downloading {len(files)} shards...", flush=True)
        for f in tqdm(files, desc=f"DL USPTO {yr}"):
            lp = hf_hub_download(
                repo_id="trentmkelly/uspto-patent-data",
                filename=f,
                repo_type="dataset",
                local_dir=str(year_raw_dir),
            )
            local_paths.append(lp)

        # Extract decided cases (Patented or Abandoned/Expired — exclude Pending!) using DuckDB SQL
        sql = f"""
        SELECT
            applicationNumberText AS app_num,
            applicationMetaData.inventionTitle AS title,
            CAST(applicationMetaData.filingDate AS VARCHAR) AS filing_date,
            CAST(applicationMetaData.grantDate AS VARCHAR) AS grant_date,
            applicationMetaData.patentNumber AS patent_num,
            applicationMetaData.applicationStatusDescriptionText AS status_text,
            applicationMetaData.entityStatusData.businessEntityStatusCategory AS entity_cat,
            applicationMetaData.cpcClassificationBag AS cpc_bag,
            list_transform(eventDataBag, lambda e: e.eventCode) AS event_codes,
            coalesce(len(childContinuityBag), 0) AS n_children,
            coalesce(len(parentContinuityBag), 0) AS n_parents,
            coalesce(len(applicationMetaData.inventorBag), 1) AS n_inventors
        FROM read_parquet({local_paths})
        WHERE applicationMetaData.inventionTitle IS NOT NULL
          AND length(trim(applicationMetaData.inventionTitle)) >= 8
          AND applicationMetaData.applicationStatusDescriptionText IS NOT NULL
          AND (
              applicationMetaData.applicationStatusDescriptionText ILIKE '%Patented%'
              OR applicationMetaData.applicationStatusDescriptionText ILIKE '%Expired%'
              OR applicationMetaData.applicationStatusDescriptionText ILIKE '%Abandoned%'
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'ABN')
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'M1551')
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'M2551')
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'M3551')
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'EXP')
              OR list_contains(list_transform(eventDataBag, lambda e: e.eventCode), 'EXP.')
          )
        """
        cur = con.execute(sql)

        rows_buffer = {
            "raw_id": [], "source": [], "domain": [], "timestamp_year": [], "timestamp_unix": [],
            "peer_tier": [], "group_key": [], "title": [], "raw_text": [], "cleaned_text": [],
            "elements_json": [], "complexity_raw": [], "hype_density": [],
            "survival_raw": [], "disruption_raw": [], "disruption_is_native_cd": [],
            "efficiency_raw": [], "is_controlled_experiment": [],
            "raw_outcome_label": [], "raw_metrics_json": [],
        }
        year_rows = 0

        while True:
            batch = cur.fetchmany(50_000)
            if not batch:
                break
            for (
                app_num, title, filing_date, grant_date, patent_num, status_text,
                entity_cat, cpc_bag, event_codes, n_children, n_parents, n_inventors
            ) in batch:
                title_str = str(title or "").strip()
                if len(title_str) < 8:
                    continue
                status_low = str(status_text or "").lower()
                codes = [str(c) for c in (event_codes or []) if c]
                code_set = set(codes)

                paid_y4 = bool(code_set & {"M1551", "M2551", "M3551", "M170", "M173", "M183", "M273", "M283"})
                paid_y8 = bool(code_set & {"M1552", "M2552", "M3552", "M171", "M174", "M184", "M274", "M284"})
                paid_y12 = bool(code_set & {"M1553", "M2553", "M3553", "M172", "M175", "M185", "M275", "M285"})
                expired_nonpay = ("EXP" in code_set) or ("EXP." in code_set) or ("expired" in status_low)
                is_patented = ("patented" in status_low) or (patent_num is not None)
                is_abandoned = ("abandoned" in status_low) or ("ABN" in code_set) or ("ABND" in code_set)

                # Skip ambiguous pending entries if somehow slipped through
                if not (paid_y4 or paid_y8 or paid_y12 or expired_nonpay or is_patented or is_abandoned):
                    continue

                n_ctnf = sum(1 for c in codes if c == "CTNF")
                n_ctfr = sum(1 for c in codes if c == "CTFR")
                n_rejections = n_ctnf + n_ctfr

                # CPC enrichments (deterministic taxonomy lookup, ZERO LLM)
                cpcs = [str(c).strip() for c in (cpc_bag or []) if c]
                cpc_prefixes = []
                seen_p = set()
                for c in cpcs:
                    p3 = c[:3].upper()
                    if len(p3) == 3 and p3 not in seen_p:
                        seen_p.add(p3)
                        cpc_prefixes.append(p3)
                cpc_section = cpc_prefixes[0][0] if cpc_prefixes else "UNK"
                cpc_class3 = cpc_prefixes[0] if cpc_prefixes else "UNK"
                cpc_desc = " ; ".join(
                    f"{p} {CPC_CLASS_NAMES[p]}" if p in CPC_CLASS_NAMES else p
                    for p in cpc_prefixes[:4]
                )
                raw_text = f"{title_str}. Technical domain: {cpc_desc}. CPC tags: {', '.join(cpcs[:10])}" if cpc_desc else title_str
                cleaned = clean_proposal_text(raw_text)
                if len(cleaned) < 12:
                    continue

                f_year, f_unix = parse_year_to_unix(filing_date)
                if f_year < 1995 or f_year > 2026:
                    try:
                        f_year = int(yr)
                        _, f_unix = parse_year_to_unix(f"{yr}-06-15")
                    except Exception:
                        continue

                ent = str(entity_cat or "Regular Undiscounted").lower()
                if "micro" in ent:
                    ent_tier = "micro"
                elif "small" in ent:
                    ent_tier = "small"
                else:
                    ent_tier = "large"

                peer_tier = f"patent|{ent_tier}|{cpc_section}|{f_year}"
                group_key = f"patent_cpc_{cpc_class3}_{f_year}"

                # Structural elements: CPC subclasses + title core keywords
                subclasses = [c.split()[0] for c in cpcs[:10]]
                kws = extract_core_keywords(title_str, max_k=10)
                elements = list(dict.fromkeys([f"cpc:{s}" for s in subclasses] + kws))[:20]

                n_child = int(n_children or 0)
                n_par = int(n_parents or 0)
                n_inv = max(1, int(n_inventors or 1))

                # Survival raw: maintenance fee payment >>> grant >>> non-payment expiration >>> rejection+abandonment
                if paid_y12:
                    surv = 140.0 + 10.0 * math.log1p(n_child)
                    outcome_label = 2
                elif paid_y8:
                    surv = 120.0 + 10.0 * math.log1p(n_child)
                    outcome_label = 2
                elif paid_y4:
                    surv = 100.0 + 10.0 * math.log1p(n_child)
                    outcome_label = 2
                elif is_patented and not expired_nonpay:
                    surv = 60.0 + 8.0 * math.log1p(n_child) - 3.0 * min(n_rejections, 5)
                    outcome_label = 2 if (n_child >= 1 or n_rejections == 0) else 1
                elif expired_nonpay:
                    surv = 18.0 + 2.0 * math.log1p(n_child)
                    outcome_label = 0
                else:
                    # Abandoned / rejected dead patent
                    surv = max(0.0, 10.0 - 2.0 * min(n_rejections, 5))
                    outcome_label = 0

                # Disruption raw: spawned child patents + first-pass clarity minus obviousness rejections
                disrupt = (
                    2.5 * math.log1p(n_child)
                    + (0.8 if (is_patented and n_rejections == 0) else 0.0)
                    - 0.45 * min(n_rejections, 8)
                    - 0.2 * math.log1p(n_par)
                )
                comp = 1.0 + math.log1p(len(cpcs)) + 0.5 * math.log1p(n_inv) + 0.4 * n_rejections + 0.3 * math.log1p(n_par)
                eff = surv / max(comp, 1.0)

                rows_buffer["raw_id"].append(str(app_num))
                rows_buffer["source"].append("uspto_patents")
                rows_buffer["domain"].append("patent")
                rows_buffer["timestamp_year"].append(int(f_year))
                rows_buffer["timestamp_unix"].append(int(f_unix))
                rows_buffer["peer_tier"].append(peer_tier)
                rows_buffer["group_key"].append(group_key)
                rows_buffer["title"].append(title_str[:300])
                rows_buffer["raw_text"].append(raw_text[:2000])
                rows_buffer["cleaned_text"].append(cleaned)
                rows_buffer["elements_json"].append(safe_json_dumps(elements))
                rows_buffer["complexity_raw"].append(float(comp))
                rows_buffer["hype_density"].append(compute_hype_density(title_str))
                rows_buffer["survival_raw"].append(float(surv))
                rows_buffer["disruption_raw"].append(float(disrupt))
                rows_buffer["disruption_is_native_cd"].append(False)
                rows_buffer["efficiency_raw"].append(float(eff))
                rows_buffer["is_controlled_experiment"].append(False)
                rows_buffer["raw_outcome_label"].append(int(outcome_label))
                rows_buffer["raw_metrics_json"].append(
                    safe_json_dumps({
                        "paid_y4": paid_y4, "paid_y8": paid_y8, "paid_y12": paid_y12,
                        "expired_nonpay": expired_nonpay, "is_patented": is_patented,
                        "is_abandoned": is_abandoned, "n_ctnf": n_ctnf, "n_ctfr": n_ctfr,
                        "n_child": n_child, "n_par": n_par, "n_inv": n_inv,
                        "cpc_count": len(cpcs), "entity": ent_tier,
                    })
                )
                year_rows += 1

        if year_rows > 0:
            tbl = pa.table(rows_buffer)
            year_tmp = part_dir / f"patents_{yr}.tmp.parquet"
            pq.write_table(tbl, year_tmp, compression="zstd")
            year_tmp.replace(year_out)
            total_written += year_rows
            print(f"[USPTO {yr}] Wrote {year_rows:,} decided patents -> {year_out.name}", flush=True)

        # Immediately clean up raw year directory to keep plenty of disk headroom
        shutil.rmtree(year_raw_dir, ignore_errors=True)
        shutil.rmtree(RAW_DIR / "patents_uspto" / yr / ".cache", ignore_errors=True)

    if not do_merge:
        print(f"[USPTO SLICE COMPLETE] Processed years={sorted(by_year.keys())} (merge skipped by CLI).", flush=True)
        return

    # Combine per-year parquet files into single staging/parsed_patents.parquet
    year_parquets = sorted(str(p) for p in part_dir.glob("patents_*.parquet"))
    if not year_parquets:
        raise RuntimeError("No USPTO patent files produced!")

    out_tmp = STAGING_DIR / "parsed_patents.tmp.parquet"
    con.execute(f"""
        COPY (
            SELECT * FROM read_parquet({year_parquets}, union_by_name=true)
        ) TO '{out_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """)
    out_tmp.replace(OUT_PATH)
    stats = con.execute(f"""
        SELECT count(*),
               count(*) FILTER (WHERE raw_outcome_label = 0) AS n_fail,
               count(*) FILTER (WHERE raw_outcome_label = 1) AS n_mid,
               count(*) FILTER (WHERE raw_outcome_label = 2) AS n_win
        FROM read_parquet('{OUT_PATH}')
    """).fetchone()
    if stats[0] > 100_000:
        shutil.rmtree(part_dir, ignore_errors=True)
    print(f"=== PATENTS COMPLETE: total={stats[0]:,}, fail={stats[1]:,}, mid={stats[2]:,}, win={stats[3]:,} -> {OUT_PATH} ===", flush=True)


if __name__ == "__main__":
    main()
