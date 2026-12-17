"""Mechanics instructions preserve the requested operation and its scope."""

from minerva_api.agent.prompts import assemble


def test_mechanics_distinguishes_explicit_search_bounds() -> None:
    prompt = assemble(["mechanics"])
    assert "find_conserved_quantities" in prompt
    assert "search_invariants" in prompt
    assert "Preserve the user's explicit bounds and assumptions" in prompt


def test_curve_and_routh_keep_user_coordinates() -> None:
    curves = assemble(["curves"])
    assert "original bounds" in curves
    assert "Stop at formulation for `time_integral`" in curves
    reduction = assemble(["reduction"])
    assert "coordinates explicitly" in reduction
    assert "format=text" in reduction
