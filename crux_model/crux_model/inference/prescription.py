"""
Locked Typed Prescription Schema (`CruxPrescription`) emitted by the non-LLM `CruxBrain`.
Zero free-form hallucinated numbers: every figure comes strictly from `CruxBrain` inference.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class AxisForecast:
    survival_pct: float        # 0 .. 100
    survival_std_pct: float
    disruption_cd100: float    # -100 .. +100
    disruption_std_cd100: float
    efficiency_pct: float      # 0 .. 100
    efficiency_std_pct: float
    composite_pct: float       # 0 .. 100
    composite_std_pct: float


@dataclass
class BottleneckSpan:
    text: str
    byte_start: int
    byte_end: int
    weight: float
    role: str  # "board_bottleneck", "proposal_crux", or "proposal_bloat"


@dataclass
class HistoricalPrecedent:
    item_id: str
    similarity: float
    outcome_label: str  # "GRAVEYARD", "MID", "BREAKTHROUGH"
    survival_pct: float
    disruption_cd100: float
    efficiency_pct: float
    composite_pct: float
    proposal_excerpt: str
    baseline_excerpt: str


@dataclass
class PivotCandidate:
    rank: int
    energy: float
    predicted_complexity_pct: float
    breakthrough_prob_pct: float
    forecast: AxisForecast
    composite_lift_pct: float
    efficiency_lift_pct: float
    disruption_lift_cd100: float
    novelty_vs_proposal: float
    matched_win_precedents: List[HistoricalPrecedent] = field(default_factory=list)


@dataclass
class CruxPrescription:
    baseline_text: str
    proposal_text: str
    verdict_tier: str  # "GRAVEYARD_RISK", "BORDERLINE_ME_TOO", "HIGH_LEVERAGE_CRUX"
    energy: float
    graveyard_prob_pct: float
    mid_prob_pct: float
    breakthrough_prob_pct: float
    equilibrium_ponder_steps: float
    forecast: AxisForecast
    board_bottlenecks: List[BottleneckSpan] = field(default_factory=list)
    proposal_crux_spans: List[BottleneckSpan] = field(default_factory=list)
    proposal_bloat_spans: List[BottleneckSpan] = field(default_factory=list)
    similar_graveyard_warnings: List[HistoricalPrecedent] = field(default_factory=list)
    similar_breakthroughs: List[HistoricalPrecedent] = field(default_factory=list)
    surgical_pivots: List[PivotCandidate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
