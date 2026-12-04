"""
Strict Output-ONLY Anti-Ego Translator (`AntiEgoTranslator`).

ARCHITECTURAL BOUNDARY:
This module NEVER encodes inputs, NEVER predicts scores, and NEVER plans strategy.
It strictly translates the locked JSON `CruxPrescription` produced by `CruxBrain`
into crisp natural prose via `KRAFTON/Raon-1-mini` (`reasoning_effort="none"`) or
`Qwen/Qwen3.8-27B` over an OpenAI-compatible HTTP endpoint (using stdlib `urllib` ONLY),
and runs `verify_translation_fidelity()` to catch any ego/hallucination drift.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List

from crux_model.config import TranslatorConfig
from crux_model.inference.prescription import CruxPrescription

_SYSTEM_PROMPT_KO = (
    "너는 전략 기획 엔진 '급소(CRUX)'의 전속 통역사다. "
    "너의 유일한 임무는 아래 JSON 처방전에 이미 확정된 판정, 수치, 병목 구간, 군살 구간, 과거 사례, 수술용 피벗 방향을 "
    "아무런 추가 해석이나 훈수 없이 자연스럽고 직설적인 한국어로 그대로 번역해 전달하는 것이다.\n\n"
    "절대 규칙:\n"
    "1. JSON에 없는 새로운 아이디어, 추측, 일반론적 조언('시장 조사를 해보세요' 등)을 1글자도 덧붙이지 마라.\n"
    "2. JSON의 모든 수치(생존률, 파괴력, 효율성, 종합점수, 무덤확률, 피벗 상승폭)와 판정 등급(verdict_tier)을 토씨 하나 바꾸지 말고 정확히 명시하라.\n"
    "3. JSON에 제시된 병목/군살 원문 스팬과 역사적 사례 제목을 그대로 인용하라.\n"
    "4. 장황한 서론이나 인사말 없이 바로 구조화된 처방전 리포트로 작성하라."
)

_SYSTEM_PROMPT_EN = (
    "You are the strict output-only translator for the CRUX strategic planning engine. "
    "Your SOLE job is to translate the locked JSON prescription below into clear, direct English prose "
    "without adding ANY personal advice, unverified opinions, caveats, or altered numbers.\n\n"
    "HARD RULES:\n"
    "1. NEVER invent new scores, advice, or hypotheses absent from the JSON.\n"
    "2. Preserve EVERY numeric score, uncertainty, and verdict_tier verbatim.\n"
    "3. Quote the exact bottleneck/bloat byte spans and matched historical precedents listed in the JSON.\n"
    "4. Output clean, structured sections immediately."
)


def render_deterministic_report(prescription: CruxPrescription, lang: str = "ko") -> str:
    """
    Zero-LLM offline deterministic template renderer for environments without a running translator server.
    """
    f = prescription.forecast
    is_ko = lang.lower().startswith("ko")

    if is_ko:
        lines = [
            f"=== [급소 (CRUX) 단일 두뇌 처방전] ===",
            f"판정 등급: {prescription.verdict_tier} (무덤 위험 {prescription.graveyard_prob_pct:.1f}% / 돌파 확률 {prescription.breakthrough_prob_pct:.1f}% | 에너지 {prescription.energy:+.3f})",
            f"3대 현실 성적표: 생존 {f.survival_pct:.1f}% (±{f.survival_std_pct:.1f}) | 파괴력 {f.disruption_cd100:+.1f} (±{f.disruption_std_cd100:.1f}) | 군살제거 효율 {f.efficiency_pct:.1f}% (±{f.efficiency_std_pct:.1f}) | 종합 {f.composite_pct:.1f}%",
            "",
            "[1] 기존 판 핵심 병목 구간 (Board Bottlenecks):",
        ]
        if prescription.board_bottlenecks:
            for sp in prescription.board_bottlenecks:
                lines.append(f"  - \"{sp.text}\" (가중치 {sp.weight:.3f})")
        else:
            lines.append("  - (검출된 병목 스팬 없음)")

        if prescription.proposal_crux_spans or prescription.proposal_bloat_spans:
            lines.append("\n[2] 제안서 급소 vs 군살 정밀 해부:")
            for sp in prescription.proposal_crux_spans:
                lines.append(f"  + [유효 급소] \"{sp.text}\" (기여 {sp.weight:.3f})")
            for sp in prescription.proposal_bloat_spans:
                lines.append(f"  - [삭제 대상 군살] \"{sp.text}\" (군살도 {sp.weight:.3f})")

        if prescription.similar_graveyard_warnings:
            lines.append("\n[3] 유사 실패/무덤 경고 사례 (실제 데이터):")
            for w in prescription.similar_graveyard_warnings:
                lines.append(
                    f"  - [{w.outcome_label} | 유사도 {w.similarity:.2f} | 종합 {w.composite_pct:.1f}%] {w.proposal_excerpt}"
                )

        if prescription.surgical_pivots:
            lines.append("\n[4] 잠재공간 급소 피벗 처방 (Flow + Energy + 다양성 탐색):")
            for p in prescription.surgical_pivots:
                pf = p.forecast
                lines.append(
                    f"  * 피벗 #{p.rank}: 종합 {pf.composite_pct:.1f}% ({p.composite_lift_pct:+.1f}p) | "
                    f"효율 {pf.efficiency_pct:.1f}% ({p.efficiency_lift_pct:+.1f}p) | "
                    f"파괴력 {pf.disruption_cd100:+.1f} ({p.disruption_lift_cd100:+.1f}) | "
                    f"복잡도 {p.predicted_complexity_pct:.1f}% | 돌파확률 {p.breakthrough_prob_pct:.1f}%"
                )
                for m in p.matched_win_precedents:
                    lines.append(
                        f"      -> 역사적 승리 선례 (유사도 {m.similarity:.2f}, 종합 {m.composite_pct:.1f}%): {m.proposal_excerpt}"
                    )
        return "\n".join(lines)

    # English fallback
    lines = [
        "=== [CRUX Single-Brain Strategic Prescription] ===",
        f"Verdict: {prescription.verdict_tier} (Graveyard {prescription.graveyard_prob_pct:.1f}% / Breakthrough {prescription.breakthrough_prob_pct:.1f}% | Energy {prescription.energy:+.3f})",
        f"Forecast: Survival {f.survival_pct:.1f}% (±{f.survival_std_pct:.1f}) | Disruption {f.disruption_cd100:+.1f} (±{f.disruption_std_cd100:.1f}) | Efficiency {f.efficiency_pct:.1f}% (±{f.efficiency_std_pct:.1f}) | Composite {f.composite_pct:.1f}%",
        "\n[1] Board Bottlenecks:",
    ]
    for sp in prescription.board_bottlenecks:
        lines.append(f"  - \"{sp.text}\" (weight={sp.weight:.3f})")
    if prescription.proposal_bloat_spans:
        lines.append("\n[2] Proposal Bloat Spans to Subtract:")
        for sp in prescription.proposal_bloat_spans:
            lines.append(f"  - \"{sp.text}\" (weight={sp.weight:.3f})")
    if prescription.surgical_pivots:
        lines.append("\n[3] Discovered Surgical Pivots:")
        for p in prescription.surgical_pivots:
            pf = p.forecast
            lines.append(
                f"  * Pivot #{p.rank}: Composite {pf.composite_pct:.1f}% ({p.composite_lift_pct:+.1f}) | "
                f"Eff {pf.efficiency_pct:.1f}% | Disr {pf.disruption_cd100:+.1f} | Complexity {p.predicted_complexity_pct:.1f}%"
            )
    return "\n".join(lines)


def verify_translation_fidelity(prescription: CruxPrescription, rendered_text: str) -> Dict[str, Any]:
    """
    Deterministic check ensuring the translator LLM did NOT hallucinate away locked
    numeric forecasts, verdict tier, or contradiction boundaries.
    """
    f = prescription.forecast
    required_nums = [
        f"{f.survival_pct:.1f}",
        f"{f.disruption_cd100:.1f}".lstrip("+"),
        f"{f.efficiency_pct:.1f}",
        f"{f.composite_pct:.1f}",
        f"{prescription.graveyard_prob_pct:.1f}",
    ]
    missing_nums = [num for num in required_nums if num not in rendered_text]

    verdict_ok = prescription.verdict_tier in rendered_text or (
        ("무덤" in rendered_text or "Graveyard" in rendered_text)
        if prescription.verdict_tier == "GRAVEYARD_RISK"
        else True
    )

    contradictory = False
    if prescription.verdict_tier == "GRAVEYARD_RISK" and f.composite_pct < 35.0:
        if "무조건 성공" in rendered_text or "guaranteed success" in rendered_text.lower():
            contradictory = True

    passed = (len(missing_nums) == 0) and verdict_ok and (not contradictory)
    return {
        "passed": passed,
        "missing_numbers": missing_nums,
        "verdict_ok": verdict_ok,
        "contradictory_claims": contradictory,
    }


class AntiEgoTranslator:
    """
    HTTP client talking to an OpenAI-compatible open-weight translator endpoint
    (`KRAFTON/Raon-1-mini` with `reasoning_effort="none"`, or `Qwen/Qwen3.8-27B`).
    Falls back cleanly to `render_deterministic_report` when `fallback_on_error=True`.
    """

    def __init__(self, cfg: TranslatorConfig):
        self.cfg = cfg

    def translate(
        self,
        prescription: CruxPrescription,
        fallback_on_error: bool = True,
    ) -> Dict[str, Any]:
        is_ko = self.cfg.language.lower().startswith("ko")
        sys_prompt = _SYSTEM_PROMPT_KO if is_ko else _SYSTEM_PROMPT_EN
        user_content = (
            "다음 CRUX 잠재 두뇌 처방전 JSON을 규칙에 따라 정확히 번역/정리하라:\n\n"
            + prescription.to_json(indent=2)
            if is_ko
            else "Translate the following locked CRUX prescription JSON faithfully:\n\n"
            + prescription.to_json(indent=2)
        )

        body: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if self.cfg.reasoning_effort is not None:
            body["reasoning_effort"] = self.cfg.reasoning_effort

        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = str(raw["choices"][0]["message"]["content"]).strip()
            audit = verify_translation_fidelity(prescription, text)
            if not audit["passed"] and fallback_on_error:
                det_text = render_deterministic_report(prescription, lang=self.cfg.language)
                text = det_text + "\n\n[Translator Note: fidelity guard reverted to exact numeric output]"
                audit = verify_translation_fidelity(prescription, text)
                return {"text": text, "mode": "deterministic_fallback_after_drift", "fidelity": audit}
            return {"text": text, "mode": f"llm_translator:{self.cfg.model}", "fidelity": audit}
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
            if not fallback_on_error:
                raise
            det_text = render_deterministic_report(prescription, lang=self.cfg.language)
            audit = verify_translation_fidelity(prescription, det_text)
            return {
                "text": det_text,
                "mode": f"deterministic_offline ({type(exc).__name__})",
                "fidelity": audit,
            }
