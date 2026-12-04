"""
End-to-End Inference + Output-ONLY Anti-Ego Translator Demo CLI for `급소 (CRUX)`.
Works purely offline via deterministic rendering OR live against a KRAFTON/Raon-1-mini endpoint.
"""

from __future__ import annotations

import argparse

from crux_model.config import TranslatorConfig, load_config
from crux_model.inference.planner import CruxPlanner
from crux_model.translator.raon_translator import AntiEgoTranslator

_DEFAULT_EXAMPLES = [
    {
        "title": "Korean B2B AI SaaS vs Vertical Painpoint Subtraction",
        "baseline": (
            "기존 SaaS 시장에는 온갖 챗봇 wrapper, 대시보드 툴, 회의록 자동요약, CRM 알림 앱이 "
            "월 29달러 구독으로 수천 개씩 복제되어 있으며 고객들은 툴 피로와 높은 도입 비용을 겪고 있다."
        ),
        "proposal": (
            "혁신적인 올인원 차세대 AI 엔드투엔드 슈퍼앱으로 채팅, 캘린더, 노션 복제, 음성 비서, "
            "커뮤니티, 마켓플레이스를 전부 14개 화면에 넣어 모든 직장인에게 제공."
        ),
    },
    {
        "title": "Indie Roguelike Deckbuilder Subtraction Twist",
        "baseline": (
            "Steam roguelike deckbuilders saturated with 300+ relic synergies, long 45-minute tutorials, "
            "meta-currency grind, and copy-paste Slay the Spire energy loops."
        ),
        "proposal": (
            "Remove the deck upgrade bloat and cut runs to 12 minutes by fusing dice-slot exhaustion "
            "with single-lane board positioning where every discarded card permanently reshapes the dungeon floor."
        ),
    },
]


def main():
    parser = argparse.ArgumentParser(description="Run CRUX single-brain strategic inference demo")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--index-dir", type=str, default=None)
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--proposal", type=str, default=None)
    parser.add_argument("--lang", type=str, default="ko", choices=["ko", "en"])
    parser.add_argument("--translator-url", type=str, default=None)
    parser.add_argument("--translator-model", type=str, default="KRAFTON/Raon-1-mini")
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    t_cfg = TranslatorConfig(
        base_url=args.translator_url or cfg.translator.base_url,
        model=args.translator_model,
        language=args.lang,
    )
    planner = CruxPlanner.from_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        index_dir=args.index_dir,
        use_ema=cfg.inference.use_ema,
    )
    translator = AntiEgoTranslator(t_cfg)

    cases = (
        [{"title": "Custom Query", "baseline": args.baseline, "proposal": args.proposal}]
        if args.baseline
        else _DEFAULT_EXAMPLES
    )

    for case in cases:
        print("=" * 80)
        print(f"CASE: {case['title']}")
        rx = planner.diagnose_and_plan(case["baseline"], case["proposal"])
        if args.print_json:
            print(rx.to_json())
        # Only call remote HTTP if --translator-url was explicitly passed; otherwise fast deterministic render
        if args.translator_url:
            rendered = translator.translate(rx, fallback_on_error=True)
        else:
            from crux_model.translator.raon_translator import render_deterministic_report, verify_translation_fidelity
            txt = render_deterministic_report(rx, lang=args.lang)
            rendered = {
                "text": txt,
                "mode": "deterministic_offline",
                "fidelity": verify_translation_fidelity(rx, txt),
            }
        print(f"[Translator Mode: {rendered['mode']} | Fidelity Passed: {rendered['fidelity']['passed']}]")
        print(rendered["text"])


if __name__ == "__main__":
    main()
