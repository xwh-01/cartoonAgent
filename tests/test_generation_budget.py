from __future__ import annotations

import pytest

from novelforge.core.generation_budget import (
    BudgetReservation,
    GenerationBudget,
    GenerationBudgetExceeded,
)
from novelforge.llm.base import LLMResponse


def test_actual_provider_usage_cannot_silently_overshoot_generation_budget() -> None:
    budget = GenerationBudget(max_tokens=100)
    budget.tokens_used = 60
    reservation = BudgetReservation(estimated_tokens=60)

    with pytest.raises(GenerationBudgetExceeded, match="120>100"):
        budget.record(
            reservation,
            LLMResponse(
                content="result",
                total_tokens=120,
                operation="unified_generation_review",
            ),
        )

    assert budget.tokens_used == 120
    assert budget.exhausted_reason == "max_tokens"
    assert budget.operations == ["unified_generation_review"]
