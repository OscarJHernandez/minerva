"""Entry point of the `pde` operation: dispatch on `action`, bound the time, turn refusals into results."""

from __future__ import annotations

import time

import mpmath

from ..clock import TimeUp
from ..errors import MinervaMathError, diagnostic_of
from ..integral_transform import _Budget, _OutOfTime
from ..models import Limits, Status
from .characteristics import characteristics
from .common import Refusal
from .green import green, require_green
from .models import PdeInput, PdeResult
from .separation import separate

TIME_SHARE = 0.85
PROPOSAL_SHARE = 0.4
DPS = 30


def pde(data: PdeInput, limits: Limits) -> PdeResult:
    started = time.monotonic()
    budget = _Budget(started + TIME_SHARE * limits.timeout_seconds)
    deadline = started + PROPOSAL_SHARE * limits.timeout_seconds
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    for name in ("x", "y", "z", "t"):
        assumptions.setdefault(name, ["real"])
    try:
        with mpmath.workdps(DPS):
            if data.action == "green":
                params = require_green(data, assumptions, limits)
                result = green(data, params, limits, budget)
            elif data.action == "separate":
                result = separate(data, assumptions, limits, budget, deadline)
            else:
                result = characteristics(data, assumptions, limits, budget, deadline)
    except Refusal as exc:
        result = PdeResult(status=exc.status, reason=exc.reason, message=exc.message)
    except (_OutOfTime, TimeUp):
        result = PdeResult(
            status=Status.RESOURCE_LIMIT,
            reason="resource_limit",
            message="The computation or its numerical check ran out of time, so nothing is shown.",
        )
    except MinervaMathError as exc:
        result = PdeResult(
            status=Status.PARSE_ERROR,
            reason="coefficient_unreadable",
            message=str(exc),
            diagnostic=diagnostic_of(exc, data.format),
        )
    result.action = data.action
    result.duration_ms = int((time.monotonic() - started) * 1000)
    return result
