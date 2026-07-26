from __future__ import annotations

import json

from novelforge.agents.critic import CriticAgent


def test_unified_review_rejects_defaulted_or_incomplete_scores() -> None:
    assert CriticAgent._parse_generation_payload('{"continuity_passed": true}') is None


def test_unified_review_accepts_all_five_explicit_scores() -> None:
    raw = json.dumps(
        {
            "scores": {
                "logic_consistency": 8,
                "character_fidelity": 8,
                "foreshadowing_handling": 8,
                "pacing": 8,
                "style_uniformity": 8,
            },
            "continuity_passed": True,
            "continuity_risk_score": 1,
            "contract_evidence": [],
        }
    )

    payload = CriticAgent._parse_generation_payload(raw)

    assert payload is not None
    assert payload.scores.pacing == 8
