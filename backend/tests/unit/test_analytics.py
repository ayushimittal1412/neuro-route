"""Tests for analytics handling of zero-valued inference metrics."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.benchmarks.runner import _check_quality
from app.api.routes.analytics import get_overview, get_timeseries


class _ScalarResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return self

    def all(self):
        return self._rows


def test_benchmark_expected_calculator_result_matches_arithmetic():
    assert _check_quality(
        "4587 * 923 = 4233801",
        ["4233801"],
    ) == 1.0


@pytest.mark.asyncio
async def test_analytics_includes_zero_cost_latency_and_confidence():
    request = SimpleNamespace(
        status="success",
        total_latency_ms=0,
        estimated_cost=0.0,
        confidence_score=0.0,
        escalation_count=0,
        complexity="LOW",
        selected_strategy="DIRECT_LOCAL",
        selected_model="local-model",
        created_at=datetime.now(timezone.utc),
    )
    db = MagicMock()
    db.execute = AsyncMock(return_value=_ScalarResult([request]))

    overview = await get_overview(db=db, current_user={})
    cost_series = await get_timeseries(
        metric="cost",
        days=7,
        db=db,
        current_user={},
    )

    assert overview["data"]["average_latency_ms"] == 0.0
    assert overview["data"]["average_cost"] == 0.0
    assert overview["data"]["average_confidence"] == 0.0
    assert cost_series["data"] == [
        {"timestamp": request.created_at.strftime("%Y-%m-%d"), "value": 0.0}
    ]
