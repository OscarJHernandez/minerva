"""`certified_enclosure` as an evidence kind: scoped to a point, never `symbolic_zero`, never inferred from a verdict."""

from __future__ import annotations

from typing import Any

import pytest
from minerva_api.agent.evidence import evidence_for


def card(certified: dict[str, Any] | None, verdict: str = "not_identity") -> dict[str, Any]:
    return {
        "verdict": verdict,
        "counterexample": {"substitution": {"x": "2"}, "certified": certified},
    }


CERTIFIED = {"evidence_class": "certified_enclosure", "scope": "point", "status": "certified"}


def test_a_certified_witness_has_its_own_evidence_kind() -> None:
    for tool in ("check_identity", "check_inequality"):
        evidence = evidence_for(tool, "ok", card(CERTIFIED))
        assert evidence.check == "certified_enclosure" and evidence.accepted
        assert evidence.symbolic_zero is None  # never a symbolic zero, never "proved"


@pytest.mark.parametrize(
    "status", ["inconclusive", "unsupported", "not_verified", "resource_limit"]
)
def test_anything_short_of_certified_stays_numeric(status: str) -> None:
    evidence = evidence_for("check_identity", "ok", card({**CERTIFIED, "status": status}))
    assert evidence.check == "numeric"


def test_a_scope_other_than_point_is_not_accepted_as_certified() -> None:
    assert (
        evidence_for("check_identity", "ok", card({**CERTIFIED, "scope": "box"})).check == "numeric"
    )


def test_no_certificate_no_change_and_other_tools_are_untouched() -> None:
    assert evidence_for("check_identity", "ok", card(None)).check == "numeric"
    assert evidence_for("simplify", "ok", card(CERTIFIED)).check == "numeric"
    assert evidence_for("check_identity", "not_verified", card(CERTIFIED)).check == "numeric"


def test_a_symbolic_zero_verdict_is_never_downgraded_to_the_certified_kind() -> None:
    data = {"verification": {"symbolic_zero": True}, **card(CERTIFIED, "proved_equal")}
    assert evidence_for("check_identity", "ok", data).check == "symbolic_zero"
