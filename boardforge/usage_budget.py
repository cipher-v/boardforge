"""Shared scope and limits for persistent provider spending admissions."""

import math
import os
from datetime import datetime, timedelta

MONTHLY_LIMIT_ENV = "BOARDFORGE_PROVIDER_MONTHLY_LIMIT_USD"


def spending_window(
    now: datetime, legacy_limit: float
) -> tuple[datetime | None, float, str, int]:
    """Return the optional UTC cutoff, limit, denial reason and retry hint."""
    configured = os.getenv(MONTHLY_LIMIT_ENV)
    if configured is None:
        return None, legacy_limit, "cumulative_cost_limit", 86400
    limit = float(configured)
    if not math.isfinite(limit) or limit < 0:
        raise ValueError(f"{MONTHLY_LIMIT_ENV} must be a finite nonnegative amount")
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = (start + timedelta(days=32)).replace(day=1)
    return start, limit, "monthly_cost_limit", max(1, math.ceil((end - now).total_seconds()))
