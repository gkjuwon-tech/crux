"""
Shared configuration and deterministic non-LLM text/metrics utilities for the
`급소 (CRUX)` cross-domain planning dataset pipeline.

STRICT INVARIANTS:
- Zero LLM usage anywhere in ingestion, cleaning, diffing, or scoring.
- Zero domain labels exposed in model training features (audit cols prefixed `_audit_`).
- Heavy failure/graveyard representation (70%~75%).
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

BASE_DIR = Path("/home/antigravity/crux_data")
SCRIPTS_DIR = BASE_DIR / "scripts"
RAW_DIR = BASE_DIR / "raw"
STAGING_DIR = BASE_DIR / "staging"
DUCKDB_TMP_DIR = STAGING_DIR / "duckdb_tmp"
FINAL_DIR = BASE_DIR / "final"
VENV_DIR = BASE_DIR / ".venv"

for _d in (SCRIPTS_DIR, RAW_DIR, STAGING_DIR, DUCKDB_TMP_DIR, FINAL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Resource guards for 2 CPU / 7.8GB RAM / 85GB Disk VM
DUCKDB_MEMORY_LIMIT = "4GB"
DUCKDB_THREADS = 2
MIN_FREE_DISK_GB = 18.0
RANDOM_SEED = 42

# Unified failure/graveyard targets
FAILURE_TARGET_RATIO = 0.725
FAILURE_RATIO_MIN = 0.68
FAILURE_RATIO_MAX = 0.77

# ---------------------------------------------------------------------------
# Spoiler / Post-Hoc Bragging Removal & Hype Density (Deterministic Regex Only)
# ---------------------------------------------------------------------------
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
_MULTI_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-+#/]{1,30}")

# Sentences/clauses matching post-hoc social proof / bragging / ratings spoilers
SPOILER_PATTERNS = [
    re.compile(r"#\s*1\s+(?:best[\s-]*seller|bestselling|new release|grossing|chart|game|app|product)", re.I),
    re.compile(r"\b(?:million|millions\s+of|100k\+?|500k\+?|1m\+?|10m\+?|100m\+?)\s+(?:downloads|users|players|installs|copies\s+sold|customers|subscribers|streams|views|reviews)\b", re.I),
    re.compile(r"\bover\s+\d+[\d,\.]*\s*(?:k|m|million|thousand)?\+?\s+(?:users|players|downloads|installs|reviews|ratings|customers|backers|stars|forks|five[\s-]*star)\b", re.I),
    re.compile(r"\baward[\s-]*winning\b", re.I),
    re.compile(r"\b(?:game|app|product|book|movie|recipe)\s+of\s+the\s+year\b", re.I),
    re.compile(r"\bfeatured\s+(?:on|in|by)\s+(?:apple|google|app\s+store|play\s+store|new\s+york\s+times|nyt|forbes|techcrunch|product\s+hunt|verge|wired|time|cnn|bbc)\b", re.I),
    re.compile(r"\bas\s+seen\s+(?:on|in)\b", re.I),
    re.compile(r"\b(?:new\s+york\s+times|wall\s+street\s+journal|usa\s+today)\s+best[\s-]*sell(?:er|ing)\b", re.I),
    re.compile(r"\bmetacritic\s*(?:score|rating)?\s*[:\-]?\s*\d{2,3}\b", re.I),
    re.compile(r"\b(?:steam|bafta|dice|tga|game|golden\s+joystick|oscar|academy|emmy|golden\s+globe|spiel\s+des\s+jahres|mensa|product\s+hunt)\s+(?:award|awards|winner|nominee|nominated|finalist|golden\s+kitty)\b", re.I),
    re.compile(r"\b(?:critically\s+acclaimed|universally\s+acclaimed|overwhelmingly\s+positive|very\s+positive|editor'?s\s+choice|staff\s+pick)\b", re.I),
    re.compile(r"\bfunded\s+in\s+(?:under\s+)?\d+\s+(?:minutes|hours|seconds|days)\b", re.I),
    re.compile(r"\b(?:thank\s+you\s+for|thanks\s+for)\s+(?:your\s+support|\d+[\d,]*\s*(?:downloads|players|backers|votes|stars))\b", re.I),
    re.compile(r"\b(?:update|patch|changelog|release\s+notes|version\s+\d+\.\d+)\s*[:\-]?", re.I),
    re.compile(r"\b(?:winner|won\s+best|best\s+in\s+show|gold\s+medal)\b", re.I),
]

SPOILER_PHRASE_SUB_RE = re.compile(
    r"(?:"
    r"#\s*1\s+(?:best[\s-]*seller|bestselling|hit|game|app)"
    r"|award[\s-]*winning"
    r"|critically\s+acclaimed"
    r"|universally\s+acclaimed"
    r"|editor'?s\s+choice"
    r"|staff\s+pick"
    r"|overwhelmingly\s+positive"
    r"|featured\s+(?:by|in|on)\s+(?:apple|google|techcrunch|forbes|nyt)"
    r")",
    re.I,
)

HYPE_WORDS = frozenset({
    "revolutionary", "revolutionize", "revolutionizing",
    "next-gen", "next-generation", "nextgen",
    "game-changing", "gamechanger", "game-changer",
    "cutting-edge", "bleeding-edge", "leading-edge",
    "paradigm", "paradigm-shifting", "paradigm-shift",
    "world-class", "best-in-class", "first-in-class",
    "seamless", "seamlessly",
    "innovative", "innovation", "innovate",
    "disruptive", "disrupt", "disrupting",
    "state-of-the-art", "sota",
    "groundbreaking", "trailblazing", "unparalleled", "unmatched",
    "unrivaled", "unprecedented", "ultimate", "supercharge",
    "hyper-personalized", "synergy", "holistic", "turnkey",
    "effortless", "effortlessly", "magical", "magically",
    "reimagine", "reimagined", "reinvent", "reinventing",
    "breakthrough", "transformative", "empower", "empowering",
    "immersive", "hyper", "ultra", "mega", "bespoke", "curated",
    "frictionless", "all-in-one", "end-to-end", "future-proof",
})

STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during", "before",
    "after", "above", "below", "to", "from", "up", "down", "in", "out", "on", "off",
    "over", "under", "again", "further", "once", "here", "there", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "should", "now",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "would", "could", "might", "must", "shall", "this",
    "that", "these", "those", "it", "its", "they", "them", "their", "we", "our", "you",
    "your", "he", "she", "his", "her", "which", "who", "whom", "what", "where", "why",
    "how", "as", "of", "also", "using", "use", "used", "based", "via", "within", "across",
    "while", "where", "among", "one", "two", "three", "new", "well", "many", "make",
    "made", "helps", "help", "allows", "allow", "provides", "provide", "designed",
    "features", "feature", "create", "created", "build", "built", "way", "like", "get",
    "paper", "study", "method", "approach", "system", "model", "framework", "results",
    "show", "propose", "proposed", "present", "presented", "evaluate", "demonstrate",
    "app", "application", "game", "players", "player", "user", "users", "project",
    "recipe", "recipes", "movie", "film", "story", "tool", "platform", "service",
    "invention", "patent", "disclosure", "embodiment", "claim", "comprises", "comprising",
    "thereof", "wherein", "whereby", "nan", "null", "none", "true", "false",
    "quot", "amp", "nbsp", "apos", "rsquo", "lsquo", "rdquo", "ldquo", "ndash", "mdash",
})


def strip_html_urls(text: str) -> str:
    if not text:
        return ""
    s = html.unescape(str(text))
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    return s


def compute_hype_density(text: str) -> float:
    """Fraction of alphanumeric tokens that belong to empty hype buzzwords."""
    if not text:
        return 0.0
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if t in HYPE_WORDS)
    return round(min(1.0, hits / max(len(tokens), 1)), 6)


def clean_proposal_text(text: str, max_chars: int = 2400) -> str:
    """
    Remove post-hoc social-proof/award spoilers and HTML/URL clutter while
    preserving the raw proposal substance intact (ZERO LLM paraphrasing).
    """
    if not text:
        return ""
    s = strip_html_urls(text)
    # Split into sentences/lines and filter out pure spoiler bragging sentences
    parts = _SENTENCE_SPLIT_RE.split(s)
    kept: List[str] = []
    for p in parts:
        p_strip = p.strip()
        if not p_strip:
            continue
        # If the sentence hits a strong spoiler pattern and is short/promotional, drop it;
        # if longer, strip matching spoiler phrases so core mechanics survive.
        matched = any(pat.search(p_strip) for pat in SPOILER_PATTERNS)
        if matched:
            if len(p_strip) < 220:
                continue
            p_strip = SPOILER_PHRASE_SUB_RE.sub("", p_strip).strip()
            if len(p_strip) < 20:
                continue
        else:
            p_strip = SPOILER_PHRASE_SUB_RE.sub("", p_strip).strip()
        if p_strip:
            kept.append(p_strip)
    out = _MULTI_WS_RE.sub(" ", " ".join(kept)).strip()
    if not out:
        # Fallback to plain unspoiled cleaned raw if all sentences were bragging
        out = _MULTI_WS_RE.sub(" ", SPOILER_PHRASE_SUB_RE.sub("", s)).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0].strip()
    return out


def extract_core_keywords(text: str, max_k: int = 15) -> List[str]:
    """Deterministic frequency-weighted non-stopword token/bigram extractor."""
    if not text:
        return []
    tokens = [
        t.lower()
        for t in _WORD_RE.findall(text)
        if len(t) >= 3 and t.lower() not in STOPWORDS and not t.isdigit()
    ]
    if not tokens:
        return []
    counts: dict[str, float] = {}
    for idx, tok in enumerate(tokens):
        # Slight boost for earlier tokens (title / lead sentence)
        pos_w = 1.5 if idx < 12 else 1.0
        counts[tok] = counts.get(tok, 0.0) + pos_w
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:max_k]]


def make_item_id(source: str, raw_id: str) -> str:
    """Opaque 16-hex SHA-256 ID with zero domain/source leakage."""
    h = hashlib.sha256(f"{source}::{raw_id}".encode("utf-8", errors="ignore")).hexdigest()
    return h[:16]


def safe_json_dumps(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def get_free_disk_gb(path: Path = BASE_DIR) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


def ensure_disk_headroom(min_gb: float = MIN_FREE_DISK_GB, label: str = "") -> float:
    free_gb = get_free_disk_gb()
    if free_gb < min_gb:
        raise RuntimeError(
            f"[DISK GUARD] Free space dropped to {free_gb:.2f} GB (< {min_gb:.1f} GB) at {label}. "
            "Clean raw files or check disk usage before proceeding."
        )
    return free_gb


def get_duckdb_conn(db_path: Optional[str] = None):
    import duckdb

    conn = duckdb.connect(database=db_path or ":memory:")
    conn.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}';")
    conn.execute(f"SET threads TO {DUCKDB_THREADS};")
    conn.execute(f"SET temp_directory='{DUCKDB_TMP_DIR}';")
    conn.execute("SET preserve_insertion_order=false;")
    return conn


def wilson_lower_bound(pos: float, total: float, z: float = 1.645) -> float:
    if total <= 0:
        return 0.0
    p = max(0.0, min(1.0, pos / total))
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, (center - rad) / denom)


# Common intermediate schema across 02~07 staged parsers
PARSED_COLUMNS = [
    "raw_id",
    "source",
    "domain",
    "timestamp_year",
    "timestamp_unix",
    "peer_tier",
    "group_key",
    "title",
    "raw_text",
    "cleaned_text",
    "elements_json",              # JSON list[str]
    "complexity_raw",             # float64
    "hype_density",               # float64
    "survival_raw",               # float64
    "disruption_raw",             # float64 (OpenAlex true CD-index scaled *100 or raw disruption metric)
    "disruption_is_native_cd",    # bool (True only when computed from real CD-index [-100,100])
    "efficiency_raw",             # float64
    "is_controlled_experiment",   # bool
    "raw_outcome_label",          # int8: 0=graveyard/fail, 1=mid, 2=breakthrough/win
    "raw_metrics_json",           # JSON dict with domain stats for audit only
]
