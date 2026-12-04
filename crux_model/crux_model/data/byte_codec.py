"""
Non-LLM UTF-8 Byte Codec, Safe Multibyte Span Decoder, Blake2b Structural Hashing,
and Deterministic Adversarial Hype-Vaccination Injector.

Zero LLM/tokenizer dependencies. Works identically across English, Korean, Japanese,
code snippets, mathematical expressions, and mixed technical prose.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PAD_BYTE = 256
BOS_BYTE = 257
EOS_BYTE = 258
SEP_BYTE = 259
BYTE_VOCAB_SIZE = 260
DEFAULT_STRUCT_DIM = 512

# Matches /home/antigravity/crux_data/config.py hype vocabulary + pitch-deck fluff phrases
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

_HYPE_PHRASES_EN = [
    "This revolutionary, next-gen, game-changing paradigm-shifting platform delivers",
    "cutting-edge, world-class, best-in-class seamless holistic synergy and",
    "effortless, hyper-personalized, turnkey, future-proof end-to-end transformation",
    "designed to supercharge and empower disruptive breakthrough innovation",
    "with unparalleled, unmatched, state-of-the-art, frictionless all-in-one execution",
    "that magically reimagines and reinvents the ultimate immersive experience.",
    "Unprecedented ultra-scalable proprietary moat with massive exponential upside.",
    "Backed by a visionary transformative ecosystem for seamless market dominance.",
]

_HYPE_PHRASES_KO = [
    "혁신적이고 차세대 패러다임을 바꾸는 올인원 초격차 플랫폼으로서",
    "심리스한 엔드투엔드 시너지와 압도적 몰입 경험을 선사하며",
    "초개인화된 턴키 솔루션으로 시장을 완전히 파괴적으로 재정의합니다.",
    "세계 최고 수준의 마법 같은 자동화로 폭발적 성장을 견인합니다.",
]

_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")


def _truncate_valid_utf8(raw_bytes: bytes, max_payload_bytes: int) -> bytes:
    """Truncate raw UTF-8 bytes without splitting inside a multibyte codepoint."""
    if len(raw_bytes) <= max_payload_bytes:
        return raw_bytes
    cut = max_payload_bytes
    # UTF-8 continuation bytes have top two bits 10xxxxxx (0x80..0xBF)
    while cut > 0 and (raw_bytes[cut] & 0xC0) == 0x80:
        cut -= 1
    return raw_bytes[:cut]


def encode_utf8_bytes(text: Optional[str], max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode arbitrary UTF-8 string into `[BOS, utf8_bytes..., EOS, PAD...]`.

    guarantees:
    - `ids.shape == (max_len,)`, `mask.shape == (max_len,)`
    - Positions `1 .. 1 + k - 1` correspond 1:1 with `utf8_bytes[0 .. k - 1]`
    - At least 2 positions (`BOS`, `EOS`) are unmasked even for empty input (zero NaN attention risk).
    """
    if max_len < 4:
        raise ValueError(f"max_len must be >= 4, got {max_len}")

    raw = (text or "").encode("utf-8", errors="ignore")
    payload = _truncate_valid_utf8(raw, max_len - 2)

    ids = np.full(max_len, PAD_BYTE, dtype=np.int64)
    mask = np.zeros(max_len, dtype=np.bool_)

    ids[0] = BOS_BYTE
    n = len(payload)
    if n > 0:
        ids[1 : 1 + n] = np.frombuffer(payload, dtype=np.uint8).astype(np.int64)
    ids[1 + n] = EOS_BYTE
    mask[: 2 + n] = True
    return ids, mask


def _snap_utf8_start(raw: bytes, idx: int) -> int:
    idx = max(0, min(idx, len(raw)))
    while 0 < idx < len(raw) and (raw[idx] & 0xC0) == 0x80:
        idx -= 1
    return idx


def _snap_utf8_end(raw: bytes, idx: int) -> int:
    idx = max(0, min(idx, len(raw)))
    while idx < len(raw) and (raw[idx] & 0xC0) == 0x80:
        idx += 1
    return idx


def _expand_to_word_boundaries(raw: bytes, start: int, end: int, max_expand: int = 16) -> Tuple[int, int]:
    """Expand span bounds outward to clean whitespace/punctuation without breaking UTF-8."""
    n = len(raw)
    s = _snap_utf8_start(raw, start)
    e = _snap_utf8_end(raw, end)

    steps = 0
    while s > 0 and steps < max_expand and raw[s - 1] not in (32, 10, 9, 44, 46, 59, 58, 124):
        s -= 1
        steps += 1
    s = _snap_utf8_start(raw, s)

    steps = 0
    while e < n and steps < max_expand and raw[e] not in (32, 10, 9, 44, 46, 59, 58, 124):
        e += 1
        steps += 1
    e = _snap_utf8_end(raw, e)
    return s, e


def decode_byte_spans(
    raw_text: str,
    token_scores: Sequence[float] | np.ndarray,
    max_len: int,
    top_k: int = 4,
    window_bytes: int = 42,
    min_score: float = 1e-4,
) -> List[Dict[str, object]]:
    """
    Map model per-position sparsemax attribution weights back to non-overlapping,
    UTF-8-valid human-readable spans in `raw_text`.

    Remember encoding layout: index 0 is BOS, indices `1..n` map to `payload[0..n-1]`.
    """
    raw_full = (raw_text or "").encode("utf-8", errors="ignore")
    payload = _truncate_valid_utf8(raw_full, max_len - 2)
    n = len(payload)
    if n == 0:
        return []

    scores_arr = np.asarray(token_scores, dtype=np.float64)
    if scores_arr.shape[0] < 1 + n:
        # Pad defensively if caller trimmed sequence
        padded = np.zeros(1 + n, dtype=np.float64)
        padded[: scores_arr.shape[0]] = scores_arr
        scores_arr = padded

    byte_weights = scores_arr[1 : 1 + n].copy()
    byte_weights = np.maximum(byte_weights, 0.0)
    if float(byte_weights.max()) <= min_score:
        # Still provide highest peak span if tiny non-zero weights exist
        if float(byte_weights.max()) <= 0.0:
            return []

    win = max(8, min(window_bytes, n))
    prefix = np.concatenate([[0.0], np.cumsum(byte_weights)])
    used = np.zeros(n, dtype=np.bool_)
    spans: List[Dict[str, object]] = []

    for _ in range(top_k):
        best_score = -1.0
        best_s, best_e = 0, 0
        # Slide window over unused payload bytes
        step = max(1, win // 4)
        for s in range(0, max(1, n - win + 1), step):
            e = min(n, s + win)
            if used[s:e].any():
                continue
            sc = float(prefix[e] - prefix[s])
            if sc > best_score:
                best_score = sc
                best_s, best_e = s, e

        if best_score <= 0.0:
            # Fine-grained search on peak unused byte
            masked = np.where(used, -1.0, byte_weights)
            peak = int(np.argmax(masked))
            if masked[peak] <= 0.0:
                break
            best_s = max(0, peak - win // 2)
            best_e = min(n, peak + win // 2)
            best_score = float(byte_weights[best_s:best_e].sum())

        if best_score <= 0.0:
            break

        exp_s, exp_e = _expand_to_word_boundaries(payload, best_s, best_e)
        if exp_e <= exp_s:
            continue
        used[exp_s:exp_e] = True
        snippet = payload[exp_s:exp_e].decode("utf-8", errors="ignore").strip()
        if not snippet:
            continue
        spans.append({
            "text": snippet,
            "byte_start": int(exp_s),
            "byte_end": int(exp_e),
            "weight": round(float(best_score), 5),
        })

    return spans


def parse_json_str_list(s: Optional[str]) -> List[str]:
    if not s:
        return []
    try:
        v = json.loads(s)
        return [str(x) for x in v if x] if isinstance(v, list) else []
    except Exception:
        return []


def signed_hash_bag(tokens: Sequence[str], dim: int = DEFAULT_STRUCT_DIM) -> np.ndarray:
    """Identical deterministic Blake2b signed feature-hash vector as dataset pipeline."""
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokens:
        h = hashlib.blake2b(str(tok).encode("utf-8", errors="ignore"), digest_size=8).digest()
        val = int.from_bytes(h, "little", signed=False)
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def encode_structural_channels(
    baseline_common_json: Optional[str],
    removed_json: Optional[str],
    added_json: Optional[str],
    dim: int = DEFAULT_STRUCT_DIM,
) -> np.ndarray:
    """Returns `[3, dim]` float32 tensor: channel 0=baseline common, 1=removed, 2=added."""
    c0 = signed_hash_bag(parse_json_str_list(baseline_common_json), dim=dim)
    c1 = signed_hash_bag(parse_json_str_list(removed_json), dim=dim)
    c2 = signed_hash_bag(parse_json_str_list(added_json), dim=dim)
    return np.stack([c0, c1, c2], axis=0)


def inject_adversarial_hype(
    text: str,
    rng: Optional[np.random.Generator] = None,
    num_phrases: int = 4,
) -> str:
    """
    Inject empty pitch-deck buzzwords WITHOUT altering underlying mechanics or value,
    so CRUX can train and audit hype immunity directly in continuous latent space.
    """
    base = (text or "").strip()
    if rng is None:
        rng = np.random.default_rng()

    is_ko = bool(_HANGUL_RE.search(base))
    pool = _HYPE_PHRASES_KO if is_ko else _HYPE_PHRASES_EN
    k = min(max(1, num_phrases), len(pool))
    chosen_idx = rng.choice(len(pool), size=k, replace=False)
    chosen = [pool[int(i)] for i in chosen_idx]

    prefix = " ".join(chosen[: k // 2 + 1])
    suffix = " ".join(chosen[k // 2 + 1 :])
    if not base:
        return f"{prefix} {suffix}".strip()
    if rng.random() < 0.5:
        return f"{prefix} — {base} {suffix}".strip()
    return f"{base} ({prefix} {suffix})".strip()
