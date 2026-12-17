"""Output agreement is distinct from argument fidelity and prose correctness.

Compare a complete set of result rows or formulas with one reference call. Use explicit
payloads for tools returning diagrams, verdicts or conditional statements. In particular,
for tensor contractions compare the canonicalized input too, since both placements can vanish.
"""

from dataclasses import replace

from minerva_api.agent.evaluation.cli import _context
from minerva_api.agent.tools import execute

FIELDS = {
    "tensor_canonicalize": ("input_text", "result_text"),
    "routh_reduce": (
        "lagrangian_latex",
        "coordinates",
        "cyclic",
        "time",
        "result_latex",
        "held_fixed",
        "reconstruction",
        "restrictions_latex",
        "restrictions_complete",
    ),
    "check_identity": ("verdict", "condition"),
    "electromagnetism": ("evidence", "em"),
    "plot": ("curves",),
    "galois_group": ("polynomial_latex", "group_name", "order", "discriminant"),
    "group_theory": ("group", "subgroup"),
    "evaluate_numeric": ("values", "digits"),
    "classic_problem": ("problem", "action", "statement"),
    "complex_plane": ("expression_latex", "grid"),
    "curve_motion": ("representation_latex", "conditions"),
}


def signature(tool, card, formulas):
    data = card["data"]
    if tool in FIELDS:
        result = data.get("result", data)
        fields = FIELDS[tool]
        if not isinstance(result, dict) or not all(k in result for k in fields):
            return None
        values = {k: result[k] for k in fields}
        if not values[fields[0]]:
            return None
        return values
    if data.get("rows"):
        return {"rows": data["rows"], "conditions": data.get("conditions")}
    return {"formulas": sorted(formulas)} if formulas else None


def references(cases):
    ctx = _context()
    expected = {}
    for case in cases:
        out = execute(
            case.expected_tool,
            case.reference.arguments,
            replace(ctx, user_messages=[case.prompt]),
        )
        key = signature(case.expected_tool, out.card.model_dump(mode="json"), out.known_latex)
        if out.status != "ok" or key is None:
            raise ValueError(f"no comparison output for {case.id}")
        expected[case.id] = key
    return expected


def output_matches(case, expected, observation):
    """Use the last successful call of the intended tool in the completed turn."""
    final = observation.get("final") or {}
    if final.get("stop_reason") != "completed" or not final.get("text", "").strip():
        return False
    for step in reversed(final.get("trace", [])):
        if step["name"] != case.expected_tool or step["status"] != "ok":
            continue
        card = observation["cards"].get(step["id"])
        if not card or card.get("tool") != case.expected_tool:
            return False
        actual = signature(case.expected_tool, card, step.get("verified_latex"))
        return actual is not None and actual == expected
    return False
