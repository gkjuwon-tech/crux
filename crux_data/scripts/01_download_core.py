"""
Step 1: Resumable high-speed downloader for all verified core/medium datasets
across the 7 target domains (ZERO LLM, HTTP 200 verified endpoints).

Giant streaming datasets (OpenAlex S3 parquet parts, USPTO 275 parquet parts,
MobileRec 4.2GB interactions, HN 2024-2026 2GB, GitHub 40M 2GB, Reddit Arctic Shift)
are fetched & cleaned inline inside scripts 02~07 so disk headroom stays high.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Tuple

import requests
from huggingface_hub import hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR, ensure_disk_headroom, get_free_disk_gb


def download_url(url: str, dest: Path, min_bytes: int = 100, retries: int = 4) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        # Quick remote check if Content-Length is available
        try:
            r = requests.head(url, allow_redirects=True, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            cl = int(r.headers.get("Content-Length", "0") or 0)
            if cl == 0 or dest.stat().st_size >= cl:
                print(f"[SKIP OK] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size / 1e6:.2f} MB)")
                return dest
        except Exception:
            print(f"[SKIP LOCAL] {dest.relative_to(RAW_DIR)} ({dest.stat().st_size / 1e6:.2f} MB)")
            return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            with requests.get(url, stream=True, headers=headers, timeout=60, allow_redirects=True) as r:
                if r.status_code == 416:
                    tmp.replace(dest)
                    return dest
                r.raise_for_status()
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                if mode == "wb":
                    existing = 0
                total = int(r.headers.get("Content-Length", "0") or 0) + existing
                pbar = tqdm(
                    total=total if total > 0 else None,
                    initial=existing,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name[:32],
                )
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                pbar.close()
            if tmp.stat().st_size < min_bytes:
                raise RuntimeError(f"Downloaded file too small: {tmp.stat().st_size} bytes")
            tmp.replace(dest)
            return dest
        except Exception as e:
            print(f"[RETRY {attempt}/{retries}] {url}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(2 * attempt)
    return dest


def download_hf_files(repo_id: str, filenames: List[str], subdir: str) -> List[Path]:
    out_dir = RAW_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for fname in filenames:
        target = out_dir / fname
        if target.exists() and target.stat().st_size > 100:
            print(f"[HF OK] {repo_id}/{fname} ({target.stat().st_size / 1e6:.2f} MB)")
            paths.append(target)
            continue
        print(f"[HF DL] {repo_id}/{fname} ...", flush=True)
        local = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(out_dir),
        )
        paths.append(Path(local))
    return paths


def main():
    print(f"=== CRUX Core Downloader | Free Disk: {get_free_disk_gb():.2f} GB ===", flush=True)
    ensure_disk_headroom(20.0, "start download_core")

    # 1. Domain 1: Research & Science (OpenReview + nhop)
    download_hf_files(
        "ulab-ai/ResearchArcade-openreview-papers",
        ["data/train-00000-of-00001.parquet"],
        "research/openreview_papers",
    )
    download_hf_files(
        "ulab-ai/ResearchArcade-openreview-reviews",
        [f"data/train-0000{i}-of-00006.parquet" for i in range(6)],
        "research/openreview_reviews",
    )
    download_hf_files(
        "nhop/OpenReview",
        [f"data/train-0000{i}-of-00006.parquet" for i in range(6)],
        "research/nhop_openreview",
    )

    # 3. Domain 3: Startups, Products & Apps (Core metadata; giant 4.2GB/2GB streamed in 04)
    download_hf_files(
        "bitmorse/kickstarter_2022-2021",
        ["kickstarter_2022-2021_unique_blurbs.csv"],
        "startups/kickstarter_bitmorse",
    )
    download_hf_files(
        "james-burton/kick_starter_funding_all_text",
        [
            "data/train-00000-of-00001-ef30e64c7bdf5a77.parquet",
            "data/validation-00000-of-00001-92035f6540ac4b59.parquet",
            "data/test-00000-of-00001-4e986634b901c92f.parquet",
        ],
        "startups/kickstarter_burton",
    )
    download_hf_files(
        "julien040/hacker-news-posts",
        ["story.parquet"],
        "startups/hn_posts",
    )
    download_hf_files(
        "lumalik/Product-Hunt-Data",
        ["data/train-00000-of-00001-59a08e4706a68c0d.parquet"],
        "startups/product_hunt",
    )
    download_hf_files(
        "rightaichoice/product-hunt-graveyard-2026",
        ["ph-graveyard-2026.csv", "ai-tools-deadpool-2026.csv"],
        "startups/ph_graveyard",
    )
    download_hf_files(
        "enesboz9/google-playstore",
        ["Google-Playstore.csv"],
        "apps/google_play_full",
    )
    download_hf_files(
        "fliarbi/google-play-apps-2026",
        ["data/train.parquet"],
        "apps/google_play_2026",
    )
    download_hf_files(
        "recmeapp/mobilerec",
        ["app_meta/app_meta.csv"],
        "apps/mobilerec",
    )

    # 4. Domain 4: Games (Steam + Global Game Jam + BoardGameGeek 3-way)
    download_hf_files(
        "FronkonGames/steam-games-dataset",
        ["data/train-00000-of-00001.parquet"],
        "games/steam",
    )
    download_hf_files(
        "FronkonGames/Global-Game-Jam-Dataset",
        ["games.csv"],
        "games/gamejam",
    )
    bgg_urls: List[Tuple[str, str]] = [
        ("https://raw.githubusercontent.com/bundickm/BoardGameGeek/master/games_all.csv", "games/bgg/games_all.csv"),
        ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2022/2022-01-25/details.csv", "games/bgg/details.csv"),
        ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2022/2022-01-25/ratings.csv", "games/bgg/ratings.csv"),
    ]
    for u, rel in bgg_urls:
        download_url(u, RAW_DIR / rel, min_bytes=100_000)

    # 6. Domain 6: Content & Controlled Experiments (Upworthy OSF 4 files + TMDB 1.14M)
    upworthy_urls: List[Tuple[str, str]] = [
        ("https://osf.io/download/3vqmp/", "content/upworthy/exploratory.csv"),
        ("https://osf.io/download/vy8mj/", "content/upworthy/confirmatory.csv"),
        ("https://osf.io/download/ynf3k/", "content/upworthy/holdout.csv"),
        ("https://osf.io/download/jgy7c/", "content/upworthy/undeployed.csv"),
    ]
    for u, rel in upworthy_urls:
        download_url(u, RAW_DIR / rel, min_bytes=1_000_000)

    download_hf_files(
        "ada-datadruids/full_tmdb_movies_dataset",
        ["TMDB_movie_dataset_v11.csv"],
        "content/tmdb",
    )

    # 7. Domain 7: Everyday / Food.com 3-source set
    download_hf_files(
        "Karo8870/food.com-parsed-dataset",
        ["parsed_recipes.csv"],
        "food/foodcom_parsed",
    )
    download_hf_files(
        "AkashPS11/recipes_data_food.com",
        ["recipes.csv"],
        "food/foodcom_akash",
    )
    download_hf_files(
        "KingName1/food.com",
        [f"data/recipes_{i}.parquet" for i in range(11)],
        "food/foodcom_kingname",
    )

    print(f"=== CORE DOWNLOADS COMPLETE | Free Disk: {get_free_disk_gb():.2f} GB ===", flush=True)


if __name__ == "__main__":
    main()
