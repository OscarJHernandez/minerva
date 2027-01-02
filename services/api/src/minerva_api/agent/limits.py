"""The limits and switches one answer runs with, built from the server's settings in one place.

The chat route, the tutoring QA and the evaluation take them from here, so a run that is meant to measure the
server cannot quietly use older values."""

from __future__ import annotations

from ..settings import Settings
from .loop import AgentLimits


def server_limits(
    settings: Settings | None = None, *, think: bool, own_host: bool = True
) -> AgentLimits:
    """What the chat uses. `own_host`: the operator's model host; the switches that cost extra calls stay off elsewhere.
    Without `settings`, the defaults of the code, whatever the environment says."""
    s = settings if settings is not None else Settings.model_construct()
    extra = think and own_host
    return AgentLimits(
        max_steps=s.agent_max_steps,
        max_seconds=s.agent_max_seconds_thinking if think else s.agent_max_seconds,
        max_tool_calls=s.agent_max_tool_calls,
        max_thinking_seconds=s.agent_max_thinking_seconds,
        retry_thinking_seconds=s.agent_retry_thinking_seconds,
        keep_reasoning=s.agent_keep_reasoning,
        setup_check=s.agent_setup_check,
        answer_conditionally=s.agent_answer_conditionally,
        answer_twice=s.agent_answer_twice and extra,
        use_time_left=s.agent_use_time_left and extra,
        full_ending=s.agent_full_ending and extra,
        second_look=s.agent_second_look and extra,
    )
