"""Comprehensive 7-pillar evaluation suite for `급소 (CRUX)`."""


def __getattr__(name: str):
    if name in ("CruxEvaluator", "format_eval_markdown"):
        from crux_model.eval import evaluator
        return getattr(evaluator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["CruxEvaluator", "format_eval_markdown"]
