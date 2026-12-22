"""Generate the capability record from docs/capabilities.yaml by running every example for real.

Writes docs/capabilities.md (for the repository) and apps/site/src/data/capabilities.json (for the site's
landing page and /docs page). Nothing in the output is typed by hand except the YAML's prose: results,
statuses and verification summaries come from the engine and the handbook. Timings are left out so the output
is stable.

Usage:
  uv run python scripts/capabilities.py            # regenerate both files
  uv run python scripts/capabilities.py --check    # fail if the files on disk differ (CI runs this)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import yaml
from minerva_engine import (
    ApproximationInput,
    ComplexPlaneInput,
    DistributionInput,
    Engine,
    ExpectationInput,
    GeometryInput,
    LimitInput,
    Limits,
    MvnInput,
    NumericInput,
    PlotInput,
    StatMechInput,
    StatModelInput,
    SumsInput,
    TelescopingInput,
    VariationInput,
    VectorInput,
)
from minerva_engine.differentiate import DiffVariable
from minerva_engine.discovery import Pins
from minerva_engine.effective_potential import EffectivePotentialInput
from minerva_engine.inequality_check import DomainInterval
from minerva_engine.matrix import MatrixCalculusInput
from minerva_engine.models import ExpressionInput, TensorInput
from minerva_engine.ode import OdeAnalyzeInput, OdeNumericInput, OdeSolveInput
from minerva_engine.recurrence import RecurrenceInput
from minerva_knowledge import KnowledgeBase
from minerva_knowledge.identities import (
    find_identities,
    simplify_expression,
    vector_identity_rules,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "capabilities.yaml"
MARKDOWN = ROOT / "docs" / "capabilities.md"
JSON_OUT = ROOT / "apps" / "site" / "src" / "data" / "capabilities.json"

WHERE = {
    "workbench": "workbench",
    "reference": "handbook pages",
    "chat": "chat",
    "api": "HTTP API",
}
NUMBER = re.compile(r"-?\d+\.\d+")


def _assumptions_text(assumptions: dict[str, list[str]]) -> str | None:
    if not assumptions:
        return None
    return "; ".join(f"{name} {', '.join(items)}" for name, items in assumptions.items())


def _short_numbers(text: str, digits: int = 6) -> str:
    return NUMBER.sub(lambda m: f"{float(m.group()):.{digits}f}", text)


def _sample_check(v: Any) -> str:
    zero = "symbolic zero test passed" if v.symbolic_zero else "symbolic zero test not established"
    return f"{zero}; numeric check agreed at {v.numeric_points_agreed} of {v.numeric_points_checked} points"


def _example(
    spec: dict[str, Any],
    status: str,
    inputs: list[dict[str, str]],
    outputs: list[dict[str, str]],
    checks: list[str],
    notes: list[str],
) -> dict[str, Any]:
    if spec.get("note"):
        notes = [*notes, " ".join(str(spec["note"]).split())]
    return {
        "id": spec["id"],
        "title": spec["title"],
        "op": spec["op"],
        "status": status,
        "input": inputs,
        "assumptions": _assumptions_text(spec.get("assumptions") or {}),
        "outputs": outputs,
        "checks": checks,
        "notes": notes,
    }


def _syntax(spec: dict[str, Any]) -> str:
    return "text" if spec.get("format") == "text" else "latex"


def _expr(spec: dict[str, Any], assumptions: dict[str, list[str]] | None = None) -> ExpressionInput:
    """The example's input in the syntax it names (`format: text`; LaTeX by default)."""
    return ExpressionInput(
        input=spec["input"],
        format=_syntax(spec),  # type: ignore[arg-type]
        assumptions=spec.get("assumptions") or {} if assumptions is None else assumptions,
    )


def _source_line(
    spec: dict[str, Any],
    label: str,
    engine: Engine | None = None,
    reading: str | None = None,
    source: str | None = None,
) -> dict[str, str]:
    """An input line: what was typed, its syntax, and (for plain text) how the engine read it.

    The reading comes from the engine, never from typesetting the typed string here.
    """
    line = {"label": label, "source": source if source is not None else spec["input"]}
    line["syntax"] = _syntax(spec)
    if _syntax(spec) == "text":
        if reading is None and engine is not None:
            status, _, _, latex = engine.features(_expr(spec))
            reading = latex if status.value == "ok" else None
        if reading:
            line["latex"] = reading
    return line


def run_simplify(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = simplify_expression(
        kb,
        engine,
        _expr(spec),
        spec.get("goal", "simplify"),
        spec.get("target") or [],
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Result", "latex": r.result_latex})
        for i, step in enumerate(r.steps, start=1):
            entry = r.entries.get(step.name)
            how = f"{entry.title} ({step.name})" if entry else step.name
            if step.direction == "reverse":
                how += ", read right to left"
            outputs.append(
                {"label": f"Step {i}: {how}", "latex": f"{step.before_latex} = {step.after_latex}"}
            )
            checks.append(f"step {i}: " + _sample_check(step.verification))
        if r.verification:
            checks.append("end to end: " + _sample_check(r.verification))
    elif r.status.value in {"unchanged", "conditions_not_satisfied"} and r.input_latex:
        # Nothing better was found; under declared assumptions the input may still be read differently.
        outputs.append({"label": "Read as", "latex": r.input_latex})
    for blocked in r.blocked:
        entry = r.entries.get(blocked.rule_id)
        needs = ", ".join(f"{c.variable} {c.assumption}" for c in blocked.unmet_conditions)
        outputs.append(
            {
                "label": f"Not applied: {entry.title if entry else blocked.rule_id}",
                "text": f"{blocked.rule_id} matches but needs {needs}",
            }
        )
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Input", engine, r.input_latex)],
        outputs,
        checks,
        [r.message] if r.message and r.status.value != "ok" else [],
    )


def run_differentiate(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.differentiate(
        _expr(spec),
        [DiffVariable(**v) for v in spec["variables"]],
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok" and r.result_latex and r.notation_latex:
        outputs.append({"label": "Derivative", "latex": f"{r.notation_latex} = {r.result_latex}"})
        if r.verification:
            v = r.verification
            checks.append(
                f"{v.steps_checked} step(s) checked against a numerical derivative; "
                f"agreed at {v.points_agreed} of {v.points_checked} points"
            )
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Input", engine)],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_identity(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.check_identity(
        spec["input"],
        spec.get("assumptions") or {},
        finite_domains=spec.get("finite_domains"),
        along=spec.get("along"),
        sample_means=spec.get("sample_means"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.along is not None:
        a = r.along
        outputs.append(
            {"label": "Chain rule with the ODE substituted", "latex": a.derivative_latex or ""}
        )
        checks.append(
            f"symbolic leg: {'zero' if a.symbolic.zero else 'no zero'}; numeric leg: "
            + (
                f"{a.numeric.points_used} trajectories, "
                + ("within tolerance" if a.numeric.agreed else "above tolerance")
                if a.numeric.ran
                else "not run"
            )
        )
    if r.lhs_latex and r.rhs_latex:
        outputs.append({"label": "Equation as read", "latex": f"{r.lhs_latex} = {r.rhs_latex}"})
    if r.enumeration is not None:
        checks.append(r.enumeration.statement)
    if r.verdict:
        checks.append(f"verdict: {r.verdict.replace('_', ' ')}")
    if r.verification:
        v = r.verification
        checks.append(
            f"sampled points {v.numeric_points_agreed}/{v.numeric_points_checked}"
            + ("; symbolic zero found" if v.symbolic_zero else "")
        )
    cx = r.counterexample
    if cx is not None:
        point = ", \\; ".join(f"{k} = {v}" for k, v in cx.substitution.items())
        outputs.append({"label": "A point where the sides differ", "latex": point})
        outputs.append({"label": "Left side there", "latex": cx.lhs_value})
        outputs.append({"label": "Right side there", "latex": cx.rhs_value})
    if r.condition:
        checks.append(r.condition)
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Equation", engine)],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_inequality(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.check_inequality(
        spec["input"],
        [DomainInterval(**d) for d in spec.get("domain", [])],
        spec.get("assumptions") or {},
        finite_domains=spec.get("finite_domains"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.enumeration is not None:
        checks.append(r.enumeration.statement)
    if r.lhs_latex and r.rhs_latex and r.relation:
        outputs.append(
            {"label": "Inequality as read", "latex": f"{r.lhs_latex} {r.relation} {r.rhs_latex}"}
        )
    for d in r.domain:
        outputs.append(
            {"label": f"Domain of {d.variable}", "latex": f"{d.variable} \\in {d.interval_latex}"}
        )
    if r.verdict:
        checks.append(f"verdict: {r.verdict.replace('_', ' ')}")
    if r.method and r.method_text:
        checks.append(f"method, {r.method.replace('_', ' ')}: {r.method_text}")
    cx = r.counterexample
    if cx is not None:
        point = ", \\; ".join(f"{k} = {v}" for k, v in cx.substitution.items())
        outputs.append({"label": "A point where it fails", "latex": point})
        outputs.append({"label": "Left side there", "latex": cx.lhs_value})
        outputs.append({"label": "Right side there", "latex": cx.rhs_value})
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Inequality", engine)],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_equation_step(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    domain = spec.get("domain")
    interval = spec.get("interval")
    r = engine.check_equation_step(
        spec["before"],
        spec["after"],
        spec["variable"],
        domain,
        DomainInterval(**interval) if interval else None,
        spec.get("parameters") or {},
        bool(spec.get("multiplicity", False)),
        bool(spec.get("show_witness", False)),
    )
    inputs = [
        {"label": "First equation", "source": spec["before"], "syntax": _syntax(spec)},
        {"label": "Second equation", "source": spec["after"], "syntax": _syntax(spec)},
    ]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.domain is not None:
        shown = r.domain.interval_latex if r.domain.kind == "interval" else r.domain.kind
        checks.append(f"domain (yours): {shown}")
    if r.verdict:
        checks.append(f"verdict: {r.verdict.replace('_', ' ')}")
    if r.reason:
        checks.append(f"reason: {r.reason.replace('_', ' ')}")
    for case in r.parameter_cases:
        outputs.append({"label": case.verdict.replace("_", " "), "latex": case.condition_latex})
    if r.witness is not None and r.witness.lost:
        outputs.append(
            {"label": "A solution of the first, not of the second", "latex": r.witness.lost}
        )
    if r.witness is not None and r.witness.introduced:
        outputs.append(
            {"label": "A solution of the second, not of the first", "latex": r.witness.introduced}
        )
    return _example(spec, r.status.value, inputs, outputs, checks, [r.message] if r.message else [])


def run_time_derivative(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.time_derivative(
        _expr(spec),
        spec["coordinates"],
        spec.get("time", "t"),
        spec.get("lagrangian"),
        spec.get("definitions"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok" and r.result_latex and r.notation_latex:
        for definition in r.definitions_used:
            outputs.append({"label": "Constant of motion, as found earlier", "latex": definition})
        if len(r.result_latex) <= 800:  # a long unsimplified derivative is not worth showing
            outputs.append(
                {
                    "label": "Total time derivative",
                    "latex": f"{r.notation_latex} = {r.result_latex}",
                }
            )
        if r.on_motion_latex is not None:
            zero = r.zero_on_motion is True
            outputs.append(
                {
                    "label": "On the equations of motion" + (" (zero)" if zero else ""),
                    "latex": r.on_motion_latex,
                }
            )
        if r.verification:
            v = r.verification
            checks.append(
                f"central difference of the input along random motions agreed at "
                f"{v.points_agreed} of {v.points_checked} points"
            )
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Input", engine, r.input_latex)],
        outputs,
        checks,
        [r.message, *r.notes] if r.message else list(r.notes),
    )


def run_expand_motion(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.expand_motion(
        spec["input"],
        spec["coordinates"],
        spec.get("time", "t"),
        spec.get("assumptions") or {},
        spec["equilibrium"],
        int(spec.get("order", 1)),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok":
        for eq in r.equations:
            outputs.append(
                {"label": f"Linearised equation ({eq.coordinate})", "latex": eq.full_latex}
            )
            if eq.verification:
                checks.append(
                    f"{eq.coordinate}: coefficients agree with a Cauchy-integral estimate and the "
                    "remainder shrinks at the next order"
                )
        if r.stiffness_latex:
            outputs.append({"label": "Matrix A in the linear part", "latex": r.stiffness_latex})
        for mode in r.modes:
            outputs.append({"label": "Normal mode", "latex": mode.omega_squared_latex})
            if mode.verified and mode.verification:
                v = mode.verification
                checks.append(
                    f"det(A + omega^2 I) vanishes at this omega^2 ({v.numeric_points_agreed} of "
                    f"{v.numeric_points_checked} points)"
                )
    return _example(
        spec,
        r.status.value,
        [
            _source_line(spec, "Lagrangian", reading=r.lagrangian_latex),
            {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
            {
                "label": "Equilibrium",
                "text": ", ".join(f"{k} = {v}" for k, v in spec["equilibrium"].items()),
            },
        ],
        outputs,
        checks,
        [r.message, *r.notes] if r.message else list(r.notes),
    )


def run_series(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.series(
        _expr(spec),
        spec.get("variable", "x"),
        str(spec.get("point", "0")),
        int(spec["order"]),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok" and r.result_latex and r.remainder_latex:
        outputs.append({"label": "Series", "latex": f"{r.result_latex} + {r.remainder_latex}"})
        if r.verification:
            v = r.verification
            checks.append(
                "coefficients agree with a Cauchy-integral estimate and the remainder shrinks at "
                f"order {r.order + 1} ({v.parameter_sets_checked} parameter set(s))"
            )
    return _example(
        spec,
        r.status.value,
        [_source_line(spec, "Input", engine)],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_approximation(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    fields = set(ApproximationInput.model_fields) - {"input", "format", "assumptions"}
    r = engine.approximation(
        ApproximationInput(
            input=spec["input"],
            format=_syntax(spec),  # type: ignore[arg-type]
            assumptions=spec.get("assumptions") or {},
            **{k: v for k, v in spec.items() if k in fields},
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value in ("ok", "unchanged"):
        if r.result_latex:
            shown = (
                f"{r.result_latex} + {r.remainder_latex}" if r.remainder_latex else r.result_latex
            )
            outputs.append({"label": "Result", "latex": shown})
        if r.statement_latex:
            outputs.append({"label": "Statement", "latex": r.statement_latex})
        outputs.extend({"label": e.label, "latex": e.latex} for e in r.extras)
        for c in r.checks:
            word = "passed" if c.passed else "FAILED" if c.passed is False else "undecided"
            checks.append(f"{c.name}: {word}")
        if r.error and r.error.max_abs:
            notes.append(
                f"Largest error on {r.error.samples} sampled points: {r.error.max_abs} "
                "(a measurement, not a bound)."
            )
        if r.tolerance_met is not None:
            notes.append(
                "The tolerance is "
                + ("met" if r.tolerance_met else "NOT met")
                + " on the sampled points."
            )
        notes.extend(f"Warning: {w.replace('_', ' ')}." for w in r.warnings)
    notes.extend(f"Question: {q}" for q in r.questions)
    if r.message:
        notes.insert(0, r.message)
    return _example(
        spec, r.status.value, [_source_line(spec, "Input", engine)], outputs, checks, notes
    )


def run_identities(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = find_identities(
        kb,
        engine,
        _expr(spec),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    status = r.status.value
    wanted = list(spec["show"])
    by_rule = {m.application.rule_id: m for m in r.matches}
    for rule_id in wanted:
        m = by_rule.get(rule_id)
        if m is None:
            raise SystemExit(f"{spec['id']}: rule {rule_id} was not among the matches")
        app = m.application
        status = app.applicability.value
        if app.applicability.value == "applicable" and app.rewritten_latex:
            outputs.append({"label": m.entry.title, "latex": app.rewritten_latex})
            if app.verification:
                checks.append(_sample_check(app.verification))
        else:
            needs = ", ".join(f"{c.variable} {c.assumption}" for c in app.unmet_conditions)
            outputs.append(
                {
                    "label": m.entry.title,
                    "text": f"not applied; not provable from the declared assumptions: {needs} (the pattern's variables)"
                    if needs
                    else app.message,
                }
            )
    return _example(spec, status, [_source_line(spec, "Input", engine)], outputs, checks, notes)


def run_tensor(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.tensor_canonicalize(
        TensorInput(
            input=spec["input"], tensors=spec["tensors"], dimension=spec.get("dimension", 4)
        )
    )
    outputs: list[dict[str, str]] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Canonical form", "latex": r.result_latex})
    declared = "; ".join(
        f"{name}: rank {t['rank']}, {t.get('symmetry', 'no symmetry')}"
        for name, t in spec["tensors"].items()
    )
    checks: list[
        str
    ] = []  # the engine's message already says whether it was independently verified
    return _example(
        spec,
        r.status.value,
        [
            {"label": "Input", "source": spec["input"]},
            {"label": "Declared", "text": declared},
        ],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_solve(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.solve(spec["equation"], spec.get("variable"))
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok":
        factors = r" \cdot ".join(
            f"\\left({f.factor_latex}\\right)"
            + (f"^{{{f.multiplicity}}}" if f.multiplicity > 1 else "")
            for f in r.factors
        )
        outputs.append({"label": "Factorization", "latex": factors})
        exact = [x for f in r.factors if f.radicals == "yes" for x in f.exact_roots_latex]
        if exact:
            outputs.append({"label": "Roots in radicals", "latex": ",\\ ".join(exact)})
        for f in r.factors:
            if f.radicals == "no":
                outputs.append(
                    {"label": "Formula in radicals", "text": f"none: {f.radicals_reason}"}
                )
        if any(root.exact_latex is None for root in r.roots):
            outputs.append(
                {
                    "label": "Numerical roots",
                    "text": "; ".join(_short_numbers(root.numeric) for root in r.roots),
                }
            )
        if r.verification:
            v = r.verification
            parts = []
            if v.roots_substituted_back:
                parts.append(f"roots substituted back (largest residual {v.max_residual})")
            if v.count_matches_degree:
                parts.append("root count equals the degree")
            if v.vieta_holds:
                parts.append("Vieta's relations hold")
            checks.append("; ".join(parts))
    return _example(
        spec,
        r.status.value,
        [{"label": "Equation", "source": spec["equation"]}],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_units(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    from minerva_engine.pi_groups import QuantitySpec

    quantities = [QuantitySpec(**q) for q in spec["quantities"]]
    r = engine.check_units(spec["equation"], quantities, spec.get("unknown", []))
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    for d in r.derived:
        outputs.append(
            {
                "label": f"Dimension of {d.name}",
                "latex": d.dimension_latex,
                "text": "given these inputs",
            }
        )
    if r.undetermined:
        outputs.append({"label": "Not determined", "text": ", ".join(r.undetermined)})
    if r.consistent is not None:
        checks.append(
            "dimensionally consistent" if r.consistent else "not dimensionally consistent"
        )
    read = "; ".join(f"{q.name}: {q.given}" for q in r.quantities if q.origin == "given") + (
        "; "
        + ", ".join(
            f"{q.name} read from its coordinate" for q in r.quantities if q.origin != "given"
        )
        if any(q.origin != "given" for q in r.quantities)
        else ""
    )
    return _example(
        spec,
        r.status.value,
        [
            {"label": "Equation", "source": spec["equation"]},
            {"label": "Given", "text": read},
            {"label": "Unknown", "text": ", ".join(spec.get("unknown", [])) or "none"},
        ],
        outputs,
        checks,
        [r.message] if r.message else [],
    )


def run_lagrangian(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.analyze_lagrangian(spec["input"], spec["coordinates"], format=_syntax(spec))  # type: ignore[arg-type]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for eq in r.equations:
            outputs.append({"label": f"Equation of motion ({eq.coordinate})", "latex": eq.latex})
        for c in r.conserved:
            outputs.append(
                {"label": f"Conserved: {c.kind}", "latex": c.expression_latex, "text": c.reason}
            )
            if c.verified and c.verification:
                v = c.verification
                checks.append(
                    f"{c.kind}: time derivative is zero on the equations of motion "
                    f"({'symbolic zero' if v.symbolic_zero else 'numeric only'}; "
                    f"{v.numeric_points_agreed} of {v.numeric_points_checked} points)"
                )
        notes.extend(r.tested)
        notes.extend(r.notes)
    elif r.message:
        notes.append(r.message)
    return _example(
        spec,
        r.status.value,
        [
            _source_line(spec, "Lagrangian", reading=r.lagrangian_latex),
            {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
        ],
        outputs,
        checks,
        notes,
    )


def run_routh(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.routh_reduce(
        spec["input"],
        spec["coordinates"],
        spec["cyclic"],
        spec.get("time", "t"),
        spec.get("assumptions") or {},
        format=_syntax(spec),  # type: ignore[arg-type]
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Routhian", "latex": f"R = {r.result_latex}"})
        for held in r.held_fixed:
            outputs.append({"label": "Held fixed", "latex": held.latex, "text": held.reason})
        for rebuilt in r.reconstruction:
            outputs.append({"label": "Velocity of the removed coordinate", "latex": rebuilt.latex})
        if r.restrictions_latex:
            outputs.append({"label": "Valid where", "latex": r", \\; ".join(r.restrictions_latex)})
        checks.append(
            "Euler-Lagrange residual of R on motions of L: "
            + ", ".join(
                f"{v.numeric_points_agreed} of {v.numeric_points_checked} points"
                for v in r.checks.euler_lagrange
            )
        )
        checks.append(
            "velocities rebuilt from -dR/dp and from the formula: "
            + ", ".join(
                f"{v.numeric_points_agreed} of {v.numeric_points_checked} points"
                for v in r.checks.reconstruction
            )
        )
        if r.checks.definition:
            v = r.checks.definition
            checks.append(
                f"R equals L - sum p c_dot at the samples: {v.numeric_points_agreed} of "
                f"{v.numeric_points_checked} points"
            )
        checks.append(f"symbolic leg (reported, never decides): {r.checks.symbolic_note}")
        notes.append(r.convention)
    if r.message:
        notes.append(r.message)
    return _example(
        spec,
        r.status.value,
        [
            _source_line(spec, "Lagrangian", reading=r.lagrangian_latex),
            {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
            {"label": "Removed", "text": ", ".join(spec["cyclic"])},
        ],
        outputs,
        checks,
        notes,
    )


def run_effective_potential(
    spec: dict[str, Any], engine: Engine, kb: KnowledgeBase
) -> dict[str, Any]:
    r = engine.effective_potential(
        EffectivePotentialInput(
            coordinates=spec["coordinates"],
            metric=spec["metric"],
            format=_syntax(spec),
            assumptions=spec.get("assumptions") or {},
            cyclic=spec["cyclic"],
            radial=spec["radial"],
            fixed=spec.get("fixed") or {},
            normalisation=str(spec["normalisation"]),
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Radial equation", "latex": r.result_latex})
        if r.veff_latex:
            outputs.append({"label": "Effective potential", "latex": r.veff_latex})
        for held in r.held_fixed:
            outputs.append({"label": "Held fixed", "latex": held.latex, "text": held.reason})
        if r.restrictions_latex:
            outputs.append({"label": "Valid where", "latex": r", \\; ".join(r.restrictions_latex)})
        for c in r.consistency:
            if c.numeric is not None:
                checks.append(
                    f"{c.coordinate} stays at its value (acceleration there is "
                    f"{'exactly zero' if c.symbolic else 'not shown to be exactly zero'}): "
                    f"{c.numeric.numeric_points_agreed} of {c.numeric.numeric_points_checked} points"
                )
        for label, v in (
            (
                "r_dot^2 + V_eff - alpha p^2 on g(v, v) = kappa at points of the whole system",
                r.checks.normalisation,
            ),
            (
                "radial acceleration of the full geodesic equations = -V_eff'/2",
                r.checks.radial_acceleration,
            ),
        ):
            if v is not None:
                checks.append(
                    f"{label}: {v.numeric_points_agreed} of {v.numeric_points_checked} points"
                )
        checks.append(f"symbolic leg (reported, never decides): {r.checks.symbolic_note}")
        notes.append(r.convention)
    if r.message:
        notes.append(r.message)
    return _example(
        spec,
        r.status.value,
        [
            {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
            *(
                {"label": f"Metric row {i}", "source": ",  ".join(row), "syntax": _syntax(spec)}
                for i, row in enumerate(spec["metric"], start=1)
            ),
            {"label": "Held momenta of", "text": ", ".join(spec["cyclic"])},
            {"label": "Normalisation (the user's)", "text": f"g(v, v) = {spec['normalisation']}"},
        ],
        outputs,
        checks,
        notes,
    )


def run_recurrence(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.solve_recurrence(
        RecurrenceInput(
            equation=spec["equation"],
            sequence=spec["sequence"],
            index=spec["index"],
            conditions=spec.get("conditions") or [],
            given=spec.get("given") or [],
            assumptions=spec.get("assumptions") or {},
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        label = "General solution (a family)" if r.kind == "family" else "Solution"
        outputs.append({"label": label, "latex": r.result_latex})
        if r.restrictions_latex:
            outputs.append({"label": "Valid where", "latex": r", \; ".join(r.restrictions_latex)})
        for case in r.special_cases:
            if case.status.value == "ok" and case.result_latex:
                outputs.append(
                    {
                        "label": "Special case",
                        "latex": case.result_latex,
                        "text": f"where {case.relation_latex}, solved and checked separately",
                    }
                )
        if r.roots_latex:
            outputs.append({"label": "Characteristic roots", "latex": r", \; ".join(r.roots_latex)})
        v = r.verification
        if v is not None:
            checks.append(
                f"recurrence iterated at {r.checks.samples} parameter sample(s): "
                f"{v.numeric_points_agreed} of {v.numeric_points_checked} values agree"
            )
        if r.checks.independent_constants is not None:
            checks.append(f"constants independent: {r.checks.independent_constants}")
        checks.append(
            "substituted back (reported, never decides): "
            + ("simplifies to 0" if v is not None and v.symbolic_zero else "not shown to be 0")
        )
    if r.reason:
        notes.append(f"reason: {r.reason}")
    if r.message:
        notes.append(r.message)
    inputs: list[dict[str, str]] = [
        {"label": "Recurrence", "source": spec["equation"], "syntax": "latex"},
        {"label": "Sequence, index", "text": f"{spec['sequence']}, {spec['index']}"},
    ]
    for condition in spec.get("conditions") or []:
        inputs.append({"label": "Condition (the user's)", "source": condition, "syntax": "latex"})
    for relation in spec.get("given") or []:
        inputs.append({"label": "Relation (the user's)", "source": relation, "syntax": "latex"})
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_variation(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    request = VariationInput(
        action=spec.get("action", "first"),
        integrand=spec["input"],
        format=_syntax(spec),  # type: ignore[arg-type]
        variable=spec.get("variable", "t"),
        functions=spec["functions"],
        given_functions=spec.get("given_functions", []),
        lower=spec.get("lower"),
        upper=spec.get("upper"),
        lower_term=spec.get("lower_term"),
        upper_term=spec.get("upper_term"),
        conditions=spec.get("conditions", []),
        assumptions=spec.get("assumptions") or {},
        values=spec.get("values", {}),
        definitions=spec.get("definitions", {}),
        paths=spec.get("paths", []),
        with_second=bool(spec.get("with_second", False)),
    )
    r = engine.variation(request)
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    functional = r.analysis.functional_latex if r.analysis else None
    if r.status.value == "ok":
        if r.first is not None:
            f = r.first
            outputs.append({"label": "First variation", "latex": f.first_variation_latex})
            for eq in f.equations:
                outputs.append(
                    {"label": f"Euler-Lagrange ({eq.function})", "latex": eq.equation_latex}
                )
            outputs.append({"label": "Boundary form", "latex": f.boundary_form_latex})
            for b in f.boundary:
                if b.effect == "natural_condition" and b.natural_condition_latex:
                    outputs.append(
                        {
                            "label": f"Natural condition ({b.end} end, {b.function}, order {b.order})",
                            "latex": b.natural_condition_latex,
                        }
                    )
            checks.append(f.checks.statement)
            notes.extend(f.notes)
        if r.second is not None:
            outputs.append({"label": "Second variation", "latex": r.second.quadratic_form_latex})
            checks.append(r.second.checks.statement)
        if r.along:
            for i in r.first_integrals or []:
                outputs.append({"label": "First integral", "latex": f"{i.name_latex} = {i.latex}"})
            for p in r.along:
                outputs.append({"label": p.label, "text": p.verdict.replace("_", " ")})
            notes.extend(r.notes)
        if r.evaluation is not None:
            for t in r.evaluation.trials:
                outputs.append({"label": f"Action of {t.label}", "text": t.action})
            notes.append(r.evaluation.statement)
        if r.solution is not None:
            for p in r.solution.paths:
                outputs.append({"label": f"Stationary path action ({p.method})", "text": p.action})
            if r.solution.second is not None:
                outputs.append({"label": "Facts", "text": ", ".join(r.solution.second.facts)})
                notes.extend(r.solution.second.not_established)
            notes.append(r.solution.statement)
    elif r.message:
        notes.append(r.message)
    return _example(
        spec,
        r.status.value,
        [
            _source_line(spec, "Integrand", reading=functional),
            {"label": "Unknown functions", "text": ", ".join(spec["functions"])},
            *[
                {
                    "label": f"Path {n}: {name}({request.variable})",
                    "source": source,
                    "syntax": request.format,
                }
                for n, path in enumerate(request.paths, start=1)
                for name, source in path.analytic.items()
            ],
        ],
        outputs,
        checks,
        notes,
    )


def run_invariants(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.search_invariants(
        spec["input"],
        spec["coordinates"],
        spec.get("angles", []),
        spec.get("degree", 2),
        spec.get("power_bound", 3),
        spec.get("harmonics", 1),
        format=_syntax(spec),  # type: ignore[arg-type]
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for c in r.found:
            outputs.append({"label": c.name, "latex": c.expression_latex})
            if c.verification:
                v = c.verification
                checks.append(
                    "time derivative is zero on the equations of motion "
                    f"({'symbolic zero' if v.symbolic_zero else 'numeric only'}; "
                    f"{v.numeric_points_agreed} of {v.numeric_points_checked} points)"
                )
        if not r.found:
            outputs.append({"label": "Result", "text": "no new constant in the searched family"})
        notes.append(r.ansatz)
        if r.known:
            notes.append("Already known and left out of the count: " + "; ".join(r.known) + ".")
        notes.extend(r.notes)
    elif r.message:
        notes.append(r.message)
    inputs = [
        _source_line(spec, "Lagrangian", reading=r.lagrangian_latex),
        {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
    ]
    if spec.get("angles"):
        inputs.append({"label": "Angles", "text": ", ".join(spec["angles"])})
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


class TimeCutError(RuntimeError):
    """An example's search was ended by the clock, so its report would depend on how busy the machine is."""


DISCOVERY_ATTEMPTS = 5
# Seconds to wait before attempt k (k = 1, 2, ...): a cut search means the machine was several times slower than
# usual (1.6 s of a 6.8 s deadline on a quiet one), usually a burst of other jobs on a shared CI runner. Waiting
# lets the burst pass; it never changes what a search that finishes reports.
DISCOVERY_RETRY_PAUSE = 15.0


def _time_cut(r: Any) -> bool:
    return (
        r.stop_reason == "time_budget"
        or any(t.outcome == "deadline" for t in r.tiers)
        or (r.independence is not None and r.independence.relation_search_timed_out)
    )


def run_discovery(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    system = spec.get("system", "lagrangian")
    # The ladder stops at a wall-clock deadline of its own (`discovery.DEADLINE_FRACTION` of the budget), which
    # the engine's timeout does not move. A search it cut short lists fewer families than the same search on a
    # quiet machine, so the page would differ from run to run: try again, and if it is still cut, refuse to
    # produce output rather than print a shorter report. Load may turn an answer into a failure here, never
    # into a different generated page.
    for attempt in range(DISCOVERY_ATTEMPTS):
        if attempt:
            time.sleep(DISCOVERY_RETRY_PAUSE * attempt)
        r = engine.discover_invariants(
            spec["input"],
            spec["coordinates"],
            system,
            spec.get("momenta"),
            spec.get("angles", []),
            spec.get("budget", "standard"),
            # A pinned family keeps a long search off the clock, so the page never depends on runner speed.
            pins=Pins(**spec["pins"]) if "pins" in spec else None,
            time=spec.get("time", "t"),
            assumptions=spec.get("assumptions"),
        )
        if not _time_cut(r):
            break
    else:
        raise TimeCutError(
            f"example {spec.get('id')!r}: the discovery search was cut by its time budget in "
            f"{DISCOVERY_ATTEMPTS} attempts (machine too busy); nothing was generated. Run it again on a "
            "quieter machine; do not commit a shorter report."
        )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        if r.reduction is not None:
            outputs.append(
                {
                    "label": "Searched after reducing " + ", ".join(r.reduction.cyclic),
                    "latex": f"R = {r.reduction.routhian_latex}",
                }
            )
            notes.append(
                "The families searched are families of the reduced system; every constant was mapped back "
                "and verified on the whole system."
            )
        for c in r.constants:
            outputs.append(
                {
                    "label": f"{c.id}, " + ("newly found" if c.kind == "new" else c.name.lower()),
                    "latex": c.expression_latex,
                }
            )
            if c.kind == "new" and c.verification:
                v = c.verification
                checks.append(
                    "time derivative is zero on the equations of motion "
                    f"({'symbolic zero' if v.symbolic_zero else 'numeric only'}; "
                    f"{v.numeric_points_agreed} of {v.numeric_points_checked} points)"
                )
        if not r.new_constants:
            outputs.append(
                {"label": "Result", "text": "no additional constant within the explored families"}
            )
        ind = r.independence
        if ind is not None and ind.constants:
            notes.append(
                f"Functionally independent: {ind.rank_lower}"
                + (
                    " (proved)."
                    if ind.rank_proved
                    else f" to {ind.rank_upper} (lower bound proved)."
                )
            )
            for rel in ind.relations:
                outputs.append({"label": "Exact relation", "latex": rel.latex})
        searched = [t for t in r.tiers if t.outcome == "searched"]
        if searched:
            notes.append(
                f"{len(searched)} families searched, from {searched[0].code} to {searched[-1].code} "
                "(d: degree in the velocities or momenta, p: power bound, h: harmonics, t: powers of t, "
                "c: powers of a cyclic coordinate)."
            )
        if r.unexplored:
            notes.append("Not searched: " + r.unexplored[0])
    elif r.message:
        notes.append(r.message)
    inputs = [
        {
            "label": "Hamiltonian" if system == "hamiltonian" else "Lagrangian",
            "source": spec["input"],
        },
        {"label": "Coordinates", "text": ", ".join(spec["coordinates"])},
    ]
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_entry(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    entry = kb.get(spec["entry"])
    if entry is None:
        raise SystemExit(f"{spec['id']}: no handbook entry {spec['entry']}")
    level = getattr(entry.verification, "value", entry.verification)
    notes = [f"Validity: {entry.validity}"] if entry.validity else []
    if entry.reference:
        ref = entry.reference
        notes.append(f"Source: {ref.source} {ref.locator or ''}".strip())
    return _example(
        spec,
        "stated" if level == "stated" else "verified",
        [{"label": "Entry", "text": f"{entry.id}: {entry.title}"}],
        [{"label": "Statement", "latex": kb.statement_latex(entry)}],
        [f"verification level: {level}"],
        notes,
    )


def run_read_formulas(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    formulas = [str(f) for f in spec["formulas"]]
    readings = engine.read_formulas(formulas)
    inputs = [{"label": "Transcribed", "source": f} for f in formulas]
    outputs: list[dict[str, str]] = []
    for reading in readings:
        if reading.status.value == "ok" and reading.read_as:
            outputs.append({"label": "Read as", "latex": reading.read_as})
        else:
            outputs.append({"label": "Not read", "text": reading.message or reading.status.value})
    status = next((r.status.value for r in readings if r.status.value != "ok"), "ok")
    return _example(
        spec,
        status,
        inputs,
        outputs,
        ["strict parser: the formula is parsed, never simplified or evaluated"],
        [],
    )


def _matrix_text(m: dict[str, Any]) -> str:
    if m.get("entries"):
        return f"{m['name']} = [" + "; ".join(", ".join(row) for row in m["entries"]) + "]"
    rows = m["rows"]
    suffix = f", {m['structure']}" if m.get("structure") else ""
    return f"{m['name']}: {rows} by {m.get('cols') or rows}{suffix}, entries not given"


def run_matrix(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    request = MatrixCalculusInput(
        expression=_expr(spec),
        matrices=spec["matrices"],
        commuting=[tuple(p) for p in spec.get("commuting", [])],
        invertible=spec.get("invertible", []),
        self_commuting=spec.get("self_commuting", []),
        action=spec["action"],
        variable=spec.get("variable"),
        lower=spec.get("lower"),
        upper=spec.get("upper"),
        definitions=spec.get("definitions", {}),
    )
    r = engine.matrix_calculus(request)
    inputs = [_source_line(spec, "Expression")]
    inputs += [{"label": "Matrix", "source": _matrix_text(m)} for m in spec["matrices"]]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        heading = {
            "explicit": "Result",
            "expression": "Result",
            "equation": "Equation (not an evaluated integral)",
            "representation": "Exact representation (not evaluated)",
            "numeric": "Numerical approximation (not a closed form)",
            "gradient": "Gradient",
            "jacobian": "Jacobian",
            "hessian": "Hessian",
            "identity": "Equation checked",
        }[r.result_kind or "expression"]
        if r.result_latex:
            outputs.append({"label": heading, "latex": r.result_latex})
        if r.equation_latex:
            outputs.append({"label": "Verified equation", "latex": r.equation_latex})
        if r.derivative is not None:
            d = r.derivative
            shown = (
                "gradient within the symmetric matrices (Frobenius inner product)"
                if d.convention == "symmetric_frobenius"
                else "unconstrained derivative (every entry free)"
            )
            notes.append(
                f"Convention: {shown}; real field, a transpose and not a conjugate transpose."
            )
            for alt in d.alternatives:
                outputs.append(
                    {"label": "Entrywise form (independent entries, i <= j)", "latex": alt.latex}
                )
        if r.method:
            notes.append(f"Method: {r.method_title} ({r.method}).")
        notes += [f"Assumes: {a}." for a in r.assumptions_used if not a.startswith("scalar")]
        if r.verification:
            v = r.verification
            checks.append(
                f"numeric check agreed at {v.points_agreed} of {v.points_checked} random samples"
            )
            if v.symbolic_zero is not None:
                checks.append(
                    "exact check through degree 4: " + ("passed" if v.symbolic_zero else "failed")
                )
    for b in r.blocked:
        notes.append(f"Not applied: {b.title} needs {b.needs}.")
    if r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


_GEOMETRY_ENGINE: Engine | None = None


def run_geometry(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    # Schwarzschild takes a few seconds: use a roomy budget so the generated page never depends on speed.
    global _GEOMETRY_ENGINE
    if _GEOMETRY_ENGINE is None:
        _GEOMETRY_ENGINE = Engine(Limits(timeout_seconds=120, max_concurrency=1))
    request = GeometryInput(
        coordinates=spec["coordinates"],
        metric=spec["metric"],
        format=spec.get("format", "latex"),
        assumptions=spec.get("assumptions") or {},
        functions=spec.get("functions") or [],
        quantities=spec["quantities"],
        tensor=spec.get("tensor"),
        tensor_index=spec.get("tensor_index", 0),
    )
    r = _GEOMETRY_ENGINE.geometry(request)
    inputs = [
        {
            "label": "Coordinates",
            "source": ", ".join(spec["coordinates"]),
            "syntax": _syntax(spec),
        },
        *(
            {"label": f"Metric row {i}", "source": ",  ".join(row), "syntax": _syntax(spec)}
            for i, row in enumerate(spec["metric"], start=1)
        ),
    ]
    if spec.get("functions"):
        decls = ", ".join(f"{f['name']}({', '.join(f['args'])})" for f in spec["functions"])
        inputs.append({"label": "Functions", "source": decls})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    for q in r.quantities:
        if q.status.value != "ok":
            notes.append(f"{q.kind}: {q.status.value}. {q.message}")
            continue
        if q.scalar_latex is not None:
            outputs.append({"label": q.title, "latex": q.scalar_latex})
        elif q.all_zero and q.kind != "geodesics":
            outputs.append({"label": q.title, "latex": "0 \\text{ (every component)}"})
        for c in q.components:
            text = c.latex if q.kind == "geodesics" else f"{c.label_latex} = {c.latex}"
            outputs.append({"label": q.title.split(" (")[0], "latex": text})
        v = q.verification
        if v is not None:
            numeric = [c for c in v.checks if c.kind == "numeric"]
            proof = {True: "proved", False: "not proved", None: "not attempted"}[v.symbolic_zero]
            checks.append(
                f"{q.kind}: {len(numeric)} independent numeric checks passed; symbolic proof {proof}"
            )
    if r.signature:
        notes.append(f"Signature {r.signature}, decided from the declared assumptions.")
    elif r.dimension and r.status.value == "ok":
        notes.append("Signature not determined: " + r.signature_note)
    if r.restrictions_latex:
        notes.append(
            "Valid only where "
            + ", ".join(f"${x}$" for x in r.restrictions_latex)
            + " (the coordinates "
            "break down there; this is not a statement about curvature singularities)."
        )
    notes += [f"Assumes: {a}." for a in r.assumptions_used[:-1]]
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_vector(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    action = spec.get("action", "evaluate")
    rules = (
        vector_identity_rules(kb) if action in ("identities", "apply_identity", "derive") else []
    )
    r = engine.vector_calculus(
        VectorInput(
            expression=spec.get("input", ""),
            format=spec.get("format", "latex"),
            coordinates=spec.get("coordinates", "cartesian"),
            fields=spec.get("fields") or [],
            constants=spec.get("constants") or [],
            assumptions=spec.get("assumptions") or {},
            action=action,
            to=spec.get("to"),
            rules=rules,
            rule_id=spec.get("rule_id"),
            path=spec.get("path"),
            reverse=spec.get("reverse", False),
            premises=[{"equation": p} for p in spec.get("premises") or []],
            premise=spec.get("premise"),
            operator=spec.get("operator"),
            target=spec.get("target"),
            integral=spec.get("integral"),
            curve=spec.get("curve"),
            surface=spec.get("surface"),
            region=spec.get("region"),
        )
    )
    inputs = [{"label": "Coordinates", "source": spec.get("coordinates", "cartesian")}]
    if spec.get("integral"):
        inputs.append({"label": "Integral", "source": spec["integral"].replace("_", " ")})
    for key in ("curve", "surface", "region"):
        if spec.get(key):
            inputs.append({"label": key.capitalize(), "source": _geometry_text(spec[key])})
    if spec.get("input"):
        inputs.append({"label": "Expression", "source": spec["input"], "syntax": _syntax(spec)})
    for i, p in enumerate(spec.get("premises") or []):
        inputs.append(
            {"label": f"Premise {i} (given by the user)", "source": p, "syntax": _syntax(spec)}
        )
    if spec.get("target"):
        inputs.append({"label": "Target", "source": spec["target"], "syntax": _syntax(spec)})
    for f in spec.get("fields") or []:
        what = f["kind"] + (
            " field, components " + ", ".join(f["components"])
            if f.get("components")
            else " field" + (f", {f['smoothness']}" if f.get("smoothness") else "")
        )
        inputs.append({"label": f"Field {f['name']}", "source": what})
    return _vector_example(spec, r, inputs)


def _geometry_text(geometry: dict[str, Any]) -> str:
    parts = []
    if "q" in geometry:
        parts.append("coordinates (" + ", ".join(geometry["q"]) + ")")
    for key in ("parameter", "u", "v"):
        if key in geometry:
            p = geometry[key]
            parts.append(f"{p['name']} from {p['lower']} to {p['upper']}")
    if "bounds" in geometry:
        parts.append("bounds " + "; ".join(f"[{lo}, {hi}]" for lo, hi in geometry["bounds"]))
    return ", ".join(parts)


def _vector_example(spec: dict[str, Any], r: Any, inputs: list[dict[str, str]]) -> dict[str, Any]:
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        if r.result_kind == "vector" and r.basis_latex and r.components_latex:
            outputs += [
                {"label": f"Component along {b}", "latex": c}
                for b, c in zip(r.basis_latex, r.components_latex, strict=True)
            ]
        elif (
            r.result_kind in ("scalar", "vector")
            and r.result_latex
            and r.integral is None
            and r.singular is None
        ):
            outputs.append({"label": "Result", "latex": r.result_latex})
        if r.singular is not None:
            sg = r.singular
            outputs.append(
                {
                    "label": "Classical result (pointwise, away from the source)",
                    "latex": rf"{r.input_latex} = {sg.classical_latex}",
                }
            )
            outputs.append(
                {
                    "label": "Distributional result (as a distribution on R^3)",
                    "latex": sg.distributional_latex,
                }
            )
            agreed = sum(w.passed for w in sg.weak_checks)
            checks.append(
                f"{sg.proof_status}: the hypotheses of the shrinking-sphere argument are exact "
                f"({', '.join(d.title.lower() for d in sg.derivation[:3])}); {agreed} of "
                f"{len(sg.weak_checks)} independent pairings with test functions and "
                f"{sum(f.passed for f in sg.flux_checks)} of {len(sg.flux_checks)} sphere fluxes agree. "
                "Derived is not proved; the pairings are supporting evidence"
            )
            if sg.regularisation:
                checks.append(
                    "regularised field r/(r^2 + eps^2)^(3/2): the pairing error falls as eps shrinks "
                    "(reported, never deciding)"
                )
            notes.append(sg.scope)
            if sg.claim is not None:
                notes.append(
                    f"Statement checked: ${sg.claim.latex}$ "
                    + ("holds" if sg.claim.holds else f"does not hold ({sg.claim.reason})")
                    + "."
                )
        elif r.result_kind == "matrix" and r.result_latex and r.determinant_latex:
            outputs.append({"label": "Jacobian", "latex": r.result_latex})
            outputs.append({"label": "Determinant", "latex": r.determinant_latex})
        for i, step in enumerate(r.steps, start=1):
            kind = (
                "conditional on " + "; ".join(step.given)
                if step.evidence == "conditional"
                else "identity"
            )
            outputs.append({"label": f"Step {i} ({kind}): {step.title}", "latex": step.after_latex})
        if r.integral is not None:
            for iv in r.integral.values:
                shown = iv.latex if iv.latex is not None else (iv.numeric or "")
                kind = "exact" if iv.exact else "numerical approximation"
                outputs.append({"label": f"Integral ({kind})", "latex": f"{iv.label} = {shown}"})
            notes.append("Orientation: " + r.integral.orientation + ".")
            for h in r.integral.hypotheses:
                notes.append(f"Hypothesis ({h.status}): {h.text}. {h.note}.")
            if r.integral.theorem:
                checks.append(
                    f"{r.integral.theorem}: both sides computed separately, each an exact value checked "
                    "against an independent quadrature of the input read in Cartesian coordinates"
                    if r.integral.method == "symbolic"
                    else f"{r.integral.theorem}: both sides computed separately and agree numerically"
                )
            else:
                checks.append(
                    "exact value checked against an independent quadrature"
                    if r.integral.method == "symbolic"
                    else "two quadrature rules agree; a numerical approximation, not an exact value"
                )
        if r.em is not None:
            for item in r.em.items:
                shown = item.latex if item.latex is not None else (item.numeric or "")
                outputs.append({"label": item.label, "latex": shown})
                if item.note:
                    notes.append(f"{item.label}: {item.note}.")
            checks.extend(r.em.checks)
            if r.em.approximate:
                notes.append("A numerical approximation agreeing with an independent method.")
        for eq in r.equations_latex:
            outputs.append({"label": "Derived equation", "latex": eq})
        if r.model_check is not None and r.model_check.status == "passed":
            checks.append(r.model_check.note)
        for a in r.applicable[:6]:
            outputs.append(
                {
                    "label": f"Match: {a.rule_id}" + (" (blocked)" if a.blocked else ""),
                    "latex": rf"{a.part_latex} \to {a.result_latex}",
                }
            )
        v = r.verification
        if v is not None and not r.steps and r.singular is None:
            checks.append(
                f"{v.points_agreed} of {v.points_checked} sample points agree with an independent "
                "Cartesian finite-difference evaluation; no symbolic proof is claimed"
            )
        if r.evidence == "identity":
            checks.append(
                "each identity step: the whole expressions before and after differ by an exactly zero "
                "component residual, and an independent Cartesian evaluation agrees"
            )
        if r.evidence == "conditional":
            notes.append(
                "Holds only given: "
                + "; ".join(r.given)
                + ". Supplied by the user and not checked: "
                "not an identity."
            )
        if r.restrictions_latex and r.singular is None:
            notes.append(
                "Valid only where "
                + ", ".join(f"${x}$" for x in r.restrictions_latex)
                + " (the coordinates break down there)."
            )
    for b in r.blocked:
        notes.append(f"Not shown: needs {b.needs} smoothness of {', '.join(b.fields)}. {b.note}.")
    if r.needs_premises:
        notes.append("Needs these premises (the user adopts them): " + "; ".join(r.needs_premises))
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_electromagnetism(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    from minerva_engine.vector import FieldDecl, Premise
    from minerva_engine.vector.em import TEMPLATES
    from minerva_knowledge.identities import resolve_premise_ids

    if "problem" in spec:
        from minerva_engine.vector.models import EMProblem
        from pydantic import TypeAdapter

        problem = TypeAdapter(EMProblem).validate_python(spec["problem"])
        r = engine.vector_calculus(
            VectorInput(
                expression="",
                format="text",
                action="em_compute",
                em=problem,
                constants=spec.get("constants") or [],
            )
        )
        return _vector_example(
            spec,
            r,
            [{"label": "Problem", "source": json.dumps(spec["problem"]), "syntax": "text"}],
        )
    template = TEMPLATES[spec["derivation"]]
    chosen = resolve_premise_ids(kb, spec.get("premise_ids") or [])
    premises = [Premise(equation=o.equation, label=o.title) for o in chosen]
    premises += [Premise(equation=p) for p in spec.get("premises") or []]
    smoothness = spec.get("smoothness")
    r = engine.vector_calculus(
        VectorInput(
            expression="",
            format="text",
            fields=[
                FieldDecl(
                    name=n,
                    kind=k,
                    depends_on=["x", "y", "z", "t"],
                    smoothness=smoothness if n in template.smooth else None,
                )
                for n, k in template.fields
            ],
            constants=list(template.constants),
            premises=premises,
            action="em_derive",
            template=template.id,
            rules=vector_identity_rules(kb),
        )
    )
    inputs = [{"label": "Derivation", "source": template.title}]
    inputs += [
        {
            "label": f"Premise (adopted by the user): {o.title}",
            "source": o.equation,
            "syntax": "text",
        }
        for o in chosen
    ]
    if smoothness:
        inputs.append({"label": "Smoothness (declared by the user)", "source": smoothness})
    return _vector_example(spec, r, inputs)


_READING_WORDS = {
    "dirac_delta": "a Dirac delta",
    "heaviside": "a step function",
    "symbol": "an ordinary symbol",
}


def run_field_tool(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    from minerva_engine.field_quantization import FieldQuantizationInput
    from minerva_engine.formula_check import FormulaCheckInput
    from minerva_engine.four_vectors import FourVectorsInput
    from minerva_engine.free_field_kernel import FreeFieldKernelInput
    from minerva_engine.gaussian_functional import GaussianFunctionalInput
    from minerva_engine.hamiltonian import HamiltonianInput
    from minerva_engine.hypothesis.common import HypothesisInput
    from minerva_engine.qft.dirac_algebra import DiracAlgebraInput
    from minerva_engine.quantum.operators import QuantumOperatorsInput
    from minerva_engine.quantum.perturbation import QuantumPerturbationInput
    from minerva_engine.quantum.wkb import WkbInput
    from minerva_engine.spacetime import SpacetimeInput
    from minerva_engine.stats.linear_gaussian_models import LinearGaussianInput
    from minerva_engine.stats.logistic_regression_models import LogisticRegressionInput
    from minerva_engine.stats.markov import MarkovInput
    from minerva_engine.stats.transform import TransformInput
    from minerva_engine.stochastic_process import StochasticProcessInput
    from minerva_engine.unit_conversion import ConvertUnitsInput

    request = spec["request"]
    if spec["op"] == "field_quantization":
        report = engine.field_quantization(FieldQuantizationInput(**request))
    elif spec["op"] == "spacetime_kinematics":
        report = engine.spacetime_kinematics(SpacetimeInput(**request))
    elif spec["op"] == "hamiltonian_mechanics":
        report = engine.hamiltonian_mechanics(HamiltonianInput(**request))
    elif spec["op"] == "quantum_perturbation":
        report = engine.quantum_perturbation(QuantumPerturbationInput(**request))
    elif spec["op"] == "wkb":
        report = engine.wkb(WkbInput(**request))
    elif spec["op"] == "dirac_algebra":
        report = engine.dirac_algebra(DiracAlgebraInput(**request))
    elif spec["op"] == "quantum_operators":
        report = engine.quantum_operators(QuantumOperatorsInput(**request))
    elif spec["op"] == "convert_units":
        report = engine.convert_units(ConvertUnitsInput(**request))
    elif spec["op"] == "check_formula":
        report = engine.check_formula(FormulaCheckInput(**request))
    elif spec["op"] == "four_vectors":
        report = engine.four_vectors(FourVectorsInput(**request))
    elif spec["op"] == "free_field_kernel":
        report = engine.free_field_kernel(FreeFieldKernelInput(**request))
    elif spec["op"] == "feynman_diagrams":
        from minerva_engine.qft.diagrams import FeynmanDiagramsInput

        report = engine.feynman_diagrams(FeynmanDiagramsInput(**request))
    elif spec["op"] == "nuclear_forces":
        from minerva_engine.qft.nuclear import NuclearForcesInput

        report = engine.nuclear_forces(NuclearForcesInput(**request))
    elif spec["op"] == "gaussian_functional":
        report = engine.gaussian_functional(GaussianFunctionalInput(**request))
    elif spec["op"] == "linear_gaussian":
        report = engine.linear_gaussian(LinearGaussianInput(**request))
    elif spec["op"] == "hypothesis_test":
        report = engine.hypothesis_test(HypothesisInput(**request))
    elif spec["op"] == "markov_chain":
        report = engine.markov_chain(MarkovInput(**request))
    elif spec["op"] == "logistic_regression":
        report = engine.logistic_regression(LogisticRegressionInput(**request))
    elif spec["op"] == "random_variable_transform":
        report = engine.random_variable_transform(TransformInput(**request))
    elif spec["op"] == "green_function":
        from minerva_engine import GreenFunctionInput

        report = engine.green_function(GreenFunctionInput(**request))
    elif spec["op"] == "pde":
        from minerva_engine import PdeInput

        report = engine.pde(PdeInput(**request))
    elif spec["op"] == "perturbation_series":
        from minerva_engine.perturbation_series import PerturbationSeriesInput

        report = engine.perturbation_series(PerturbationSeriesInput(**request))
    elif spec["op"] == "check_trajectory":
        from minerva_engine.trajectory import TrajectoryInput

        report = engine.check_trajectory(TrajectoryInput(**request))
    else:
        report = engine.stochastic_process(StochasticProcessInput(**request))
    if report.status.value != "ok":
        raise ValueError(f"{spec['id']}: {report.status.value}, {report.message}")
    inputs = [{"label": "Tool arguments", "source": json.dumps(request, sort_keys=True)}]
    outputs = [
        {
            "label": row.label if not row.condition else f"{row.label} ({row.condition})",
            "latex": row.latex,
        }
        for row in report.rows
    ]
    checks = [
        check if isinstance(check, str) else check.name
        for check in report.checks
        if isinstance(check, str) or check.passed
    ]
    return _example(spec, report.status.value, inputs, outputs, checks, report.conditions)


ML_TOOLS = {
    "linear_algebra": ("linear_algebra", "LinearAlgebraInput"),
    "optimisation": ("optimisation", "OptimisationInput"),
    "information_theory": ("information", "InformationInput"),
    "bayesian_computation": ("bayes_computation", "BayesianComputationInput"),
    "time_series": ("time_series", "TimeSeriesInput"),
    "causal_inference": ("causal", "CausalInferenceInput"),
    "ranking": ("ranking", "RankingInput"),
    "classifier": ("classifiers", "ClassifierInput"),
    "tree_ensemble": ("trees", "TreeEnsembleInput"),
    "neural_network": ("neural", "NeuralNetworkInput"),
    "transformer": ("transformer", "TransformerInput"),
}


def run_ml_tool(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    """The machine-learning mathematics tools: one generic runner over the shared report shape."""
    del kb
    import importlib

    module_name, input_name = ML_TOOLS[spec["op"]]
    module = importlib.import_module(f"minerva_engine.mlmath.{module_name}")
    request = spec["request"]
    report = getattr(engine, spec["op"])(getattr(module, input_name)(**request))
    if report.status.value != "ok":
        raise ValueError(f"{spec['id']}: {report.status.value}, {report.message}")
    inputs = [{"label": "Tool arguments", "source": json.dumps(request, sort_keys=True)}]
    outputs = [
        {
            "label": row.label if not row.condition else f"{row.label} ({row.condition})",
            "latex": row.latex,
        }
        for row in report.rows
    ]
    checks = [check.name for check in report.checks if check.passed]
    return _example(spec, report.status.value, inputs, outputs, checks, report.conditions)


def run_statmech(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    request = StatMechInput(**spec["request"])
    r = engine.statmech(request)
    if request.action == "scale_entropy" and (
        r.status.value != "ok"
        or not r.level_probabilities
        or any(row.fixed_temperature_zero_scale_latex is None for row in r.level_probabilities)
    ):
        raise ValueError(f"{spec['id']}: missing checked entropy paths: {r.status.value}")
    system = request.system
    descriptions = {
        "levels": lambda s: f"{len(s.levels)} levels",
        "level_family": lambda s: (
            f"E({s.index}) = {s.energy}, {s.index} from {s.lower} to {s.upper}"
        ),
        "density_of_states": lambda s: (
            f"rho({s.variable}) = {s.density}, from {s.lower} to {s.upper}"
        ),
        "classical": lambda s: f"H = {s.hamiltonian}",
        "quantum": lambda s: (
            f"a {len(s.hamiltonian)}x{len(s.hamiltonian)} Hermitian matrix H"
            + (f" and operators {', '.join(s.observables)}" if s.observables else "")
        ),
        "occupation": lambda s: (
            f"{s.statistics} particles in {len(s.levels)} levels, chemical potential {s.mu}"
        ),
        "chain": lambda s: f"periodic chain of N = {s.length} sites, bond {s.bond}, site {s.site}",
    }
    inputs = [{"label": "System", "source": descriptions[system.kind](system), "syntax": "text"}]
    if request.energy_scale:
        inputs.append({"label": "Energy scale", "source": request.energy_scale, "syntax": "text"})
    if request.ensemble != "canonical":
        inputs.append({"label": "Ensemble", "source": request.ensemble.replace("_", " ")})
    if request.total_energy is not None:
        inputs.append({"label": "Fixed total energy", "source": request.total_energy})
    if request.copies is not None:
        inputs.append(
            {
                "label": "Copies",
                "source": f"{request.copies.count}, "
                + (
                    "indistinguishable (you chose)"
                    if request.copies.identical
                    else "distinguishable"
                ),
            }
        )
    if request.method is not None:
        inputs.append({"label": "Method", "source": request.method.replace("_", " ")})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for q in r.quantities:
            outputs.append({"label": q.title, "latex": q.latex})
            names = sorted({c.name.replace("_", " ") for c in q.checks if c.passed})
            if names:
                checks.append(f"{q.name}: {', '.join(names)} agreed")
        if request.action in ("partition", "scale_entropy"):
            for row in r.level_probabilities:
                outputs.append(
                    {
                        "label": f"Level {row.level} probability",
                        "latex": (
                            rf"E_{{{row.level}}} = {row.energy_latex},\quad "
                            rf"g_{{{row.level}}} = {row.degeneracy_latex},\quad "
                            rf"P_{{{row.level}}} = {row.probability_latex}"
                        ),
                    }
                )
                if row.fixed_temperature_zero_scale_latex is not None:
                    outputs.append(
                        {
                            "label": f"Level {row.level} zero-scale limit at fixed positive temperature",
                            "latex": row.fixed_temperature_zero_scale_latex,
                        }
                    )
        if r.verification.passed:
            checks.append(
                f"{r.verification.points_agreed} of {r.verification.points_checked} sample points "
                "agree with an independent evaluation (evidence, not a proof)"
            )
        if r.approximation is not None:
            a = r.approximation
            notes.append(
                f"An approximation, not an identity. Expansion parameter: {a.parameter}. "
                f"Expected accuracy: {a.order}. Valid: {a.validity}."
            )
            notes.append("Assumes: " + "; ".join(a.assumptions) + ".")
            if a.error_table:
                notes.append(
                    f"Measured error against the independent evaluation ({len(a.error_table)} points; "
                    "a measurement, not a bound)."
                )
        notes += r.notes
    else:
        notes.append(f"Refused ({r.reason}).")
        notes += r.questions
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_distribution(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    variable = spec["variable"]
    assumptions = dict(spec.get("assumptions") or {})
    assumptions[variable] = sorted({*assumptions.get(variable, []), "real"})
    r = engine.distribution(
        DistributionInput(
            expression=_expr(spec, assumptions),
            action=spec["action"],
            variable=variable,
            lower=spec.get("lower"),
            upper=spec.get("upper"),
            endpoint=spec.get("endpoint"),
            notation=spec.get("notation") or {},
        )
    )
    inputs = [_source_line(spec, "Expression", reading=r.input_latex)]
    if spec.get("notation"):
        inputs.append(
            {
                "label": "You confirmed",
                "text": "; ".join(
                    f"{name}(…) is {_READING_WORDS[reading]}"
                    for name, reading in spec["notation"].items()
                ),
            }
        )
    if spec["action"] == "integrate":
        inputs.append({"label": "Limits", "source": f"{spec.get('lower')} to {spec.get('upper')}"})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        label = "Value" if r.equality == "value" else "Result (as distributions)"
        outputs.append({"label": label, "latex": r.result_latex})
        notes += [f"Step: {s.title} ({s.entry_id})." for s in r.steps]
        if r.verification:
            v = r.verification
            checks.append(
                "conditions established exactly: " + ("yes" if v.conditions_established else "no")
            )
            checks.append(
                f"{v.pairings_agreed} of {v.pairings_checked} test-function pairings agree "
                "(supporting evidence, not a proof)"
            )
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def _given(r: Any) -> list[dict[str, str]]:
    return [
        {"label": "Given (your relation, not checked by Minerva)", "latex": premise.latex}
        for premise in r.given
    ]


def run_substitute(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.substitute(
        ExpressionInput(input=spec["input"], assumptions=spec.get("assumptions") or {}),
        spec["relations"],
        order=spec.get("order"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        for i, step in enumerate(r.steps, start=1):
            shown = f"{step.before_latex} \\to "
            shown += f"{step.display_latex} \\to " if step.display_latex else ""
            outputs.append({"label": f"Step {i}: substitute", "latex": shown + step.after_latex})
        outputs.append({"label": "Result", "latex": r.result_latex})
        if r.evidence == "conditional":
            outputs += _given(r)
            notes.append(
                "Conditional: the result holds given the relations, which Minerva did not check."
            )
        else:
            notes.append("The result also holds without the relation.")
        if r.restrictions_latex:
            outputs.append({"label": "Valid only where", "latex": ", ".join(r.restrictions_latex)})
        if r.verification:
            checks.append(_sample_check(r.verification))
    elif r.message:
        notes.append(r.message)
    inputs = [{"label": "Expression", "source": spec["input"]}] + [
        {"label": f"Relation {i}", "source": text}
        for i, text in enumerate(spec["relations"], start=1)
    ]
    if spec.get("order"):
        inputs.append({"label": "Order", "source": spec["order"]})
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_rewrite(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    rule = None
    if spec.get("rule"):
        entry = kb.get(spec["rule"])
        rule = entry.rule if entry is not None else None
    r = engine.rewrite_at(
        ExpressionInput(
            input=spec["input"],
            format=_syntax(spec),  # type: ignore[arg-type]
            assumptions=spec.get("assumptions") or {},
        ),
        spec["action"],
        part=spec.get("part"),
        occurrence=spec.get("occurrence"),
        rule=rule,
        by=spec.get("by") or [],
        target=spec.get("target"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        for step in r.steps:
            outputs.append(
                {
                    "label": f"Applied {step.name} to the part",
                    "latex": f"{step.matched_latex}" if step.matched_latex else step.name,
                }
            )
        outputs.append({"label": "Result", "latex": r.result_latex})
        if r.restrictions_latex:
            outputs.append({"label": "Valid only where", "latex": ", ".join(r.restrictions_latex)})
        if r.verification:
            checks.append("whole expression: " + _sample_check(r.verification))
    for cond in r.unmet_conditions:
        outputs.append(
            {
                "label": "Not applied",
                "text": f"the identity needs its variable {cond.variable} to be {cond.assumption}",
            }
        )
    inputs = [{"label": "Expression", "source": spec["input"]}]
    if spec.get("part"):
        inputs.append({"label": "Part", "source": spec["part"]})
    inputs.append({"label": "Move", "source": spec.get("rule") or spec["action"]})
    notes = [r.message] if r.message and r.status.value != "ok" else []
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_isolate(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.isolate(
        ExpressionInput(input=spec["input"], assumptions=spec.get("assumptions") or {}),
        spec["variable"],
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for i, sol in enumerate(r.solutions, start=1):
            outputs.append({"label": f"Solution {i}", "latex": sol.latex})
            if sol.conditions_latex:
                outputs.append(
                    {"label": f"Solution {i} needs", "latex": ", ".join(sol.conditions_latex)}
                )
            if sol.branch:
                notes.append(f"Solution {i} is a family: {sol.branch}.")
        if not r.solutions:
            outputs.append({"label": "Result", "text": "no solution"})
        if r.conditions_latex:
            outputs.append({"label": "All solutions need", "latex": ", ".join(r.conditions_latex)})
        if r.excluded_latex:
            outputs.append({"label": "The equation excludes", "latex": ", ".join(r.excluded_latex)})
        if r.exceptional:
            outputs.append({"label": "Not covered if", "latex": ", ".join(r.exceptional)})
        if r.verification and r.solutions:
            checks.append(
                f"each solution substituted back into the equation: {r.verification.numeric_points_agreed} "
                f"of {r.verification.numeric_points_checked} sampled points agree"
            )
        if r.completeness_note:
            checks.append(f"nothing dropped: {r.completeness_note}")
        if r.assumption_note:
            notes.append(r.assumption_note)
    elif r.message:
        notes.append(r.message)
    inputs = [
        {"label": "Equation", "source": spec["input"]},
        {"label": "Unknown", "source": spec["variable"]},
    ]
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def _ode_inputs(spec: dict[str, Any]) -> list[dict[str, str]]:
    syntax = _syntax(spec)
    lines = [{"label": "Equation", "source": e, "syntax": syntax} for e in spec["equations"]]
    lines += [
        {"label": "Condition", "source": c, "syntax": syntax} for c in spec.get("conditions", [])
    ]
    lines += [
        {"label": "Parameter", "source": f"{k} = {v:g}", "syntax": "text"}
        for k, v in (spec.get("parameters") or {}).items()
    ]
    for key, label in (("independent", "Independent variable"), ("t_end", "End of the interval")):
        if spec.get(key) is not None:
            lines.append({"label": label, "source": str(spec[key]), "syntax": "text"})
    return lines


def run_ode_analyze(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.ode_analyze(
        OdeAnalyzeInput(
            equations=spec["equations"],
            format=_syntax(spec),  # type: ignore[arg-type]
            independent=spec.get("independent"),
            conditions=spec.get("conditions", []),
            assumptions=spec.get("assumptions") or {},
            detail=spec.get("detail", "structure"),
            parameters=spec.get("parameters") or {},
            window=spec.get("window"),
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.structure and r.interpretation:
        s = r.structure
        outputs += [
            {"label": "As Minerva read it", "latex": e} for e in r.interpretation.equations_latex
        ]
        notes.append(
            f"{'System' if s.kind == 'system' else 'Equation'} of order {s.order}, "
            f"{'linear' if s.linear else 'nonlinear'}, {'autonomous' if s.autonomous else 'not autonomous'}; "
            f"{s.state_dimension} first-order states."
        )
        if r.classes:
            notes.append(
                "Classes (SymPy's classification, each solver verifies its own result): "
                + ", ".join(r.classes)
                + "."
            )
        outputs += [
            {"label": "Solved for the highest derivative", "latex": e} for e in r.solved_latex
        ]
        ranked = sorted((m for m in r.methods if m.rank), key=lambda m: m.rank or 0)
        notes += [f"{m.rank}. {m.title}: {m.reason}." for m in ranked]
        notes += [f"Not applicable: {m.title}: {m.reason}." for m in r.methods if not m.applicable]
        q = r.qualitative
        if q is not None and q.status.value == "ok":
            for e in q.equilibria:
                outputs.append(
                    {
                        "label": f"Equilibrium: {e.classification.replace('_', ' ')}",
                        "latex": ", ".join(e.point_latex),
                    }
                )
                if e.eigenvalues_latex:
                    outputs.append(
                        {"label": "Eigenvalues", "latex": ", ".join(e.eigenvalues_latex)}
                    )
                elif e.eigenvalues_numeric:
                    outputs.append(
                        {"label": "Eigenvalues", "text": ", ".join(e.eigenvalues_numeric)}
                    )
            checks.append("Jacobian agrees with numerical differences of the field")
            checks.append(
                "every equilibrium substituted back into the field"
                + (
                    "; the list is complete (polynomial field)"
                    if q.complete
                    else "; the list may be incomplete"
                )
            )
            notes.append(q.local_note)
            notes += q.notes
            if q.direction_field is not None:
                notes.append("A direction field was computed on the window given.")
        elif q is not None:
            notes.append(q.message)
    else:
        notes.append(r.message)
    notes += [n for n in r.notes[1:3]]
    return _example(spec, r.status.value, _ode_inputs(spec), outputs, checks, notes)


def run_ode_solve(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.ode_solve_symbolic(
        OdeSolveInput(
            equations=spec["equations"],
            format=_syntax(spec),  # type: ignore[arg-type]
            independent=spec.get("independent"),
            conditions=spec.get("conditions", []),
            assumptions=spec.get("assumptions") or {},
            method=spec.get("method", "closed_form"),
            order=spec.get("order", 6),
            small_parameter=spec.get("small_parameter"),
            equilibrium=spec.get("equilibrium"),
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    label = {"closed_form": "Solution", "series": "Series", "perturbation": "Expansion"}[
        r.method or "closed_form"
    ]
    for item in r.solutions:
        for equation in item.equations_latex:
            outputs.append({"label": label, "latex": equation})
        v = item.verification
        if item.expansion:
            checks.append(
                f"the truncated result put into the equation as written: its residual falls at the claimed order "
                f"({v.points_agreed} of {v.points_checked} confirmations)"
            )
            notes.append(item.expansion.validity)
            if item.expansion.secular_orders:
                notes.append(
                    "Terms that grow with the variable appear at order "
                    + ", ".join(map(str, item.expansion.secular_orders))
                    + ": valid only on a bounded interval."
                )
        else:
            checks.append(
                f"substituted into the equation as written, derivatives taken numerically: {v.points_agreed} of "
                f"{v.points_checked} points agree; "
                + (
                    "also proved by a symbolic zero test"
                    if v.symbolic_zero
                    else "no symbolic proof (numerically checked)"
                )
            )
            notes.append(
                {
                    "general": "The general solution (independent constants as many as the order).",
                    "particular": "A particular solution: every constant is fixed by the conditions.",
                    "partial": "A family with fewer independent constants than the order.",
                }[item.family]
            )
        for c in item.conditions:
            checks.append(f"condition {'holds' if c.satisfied else 'FAILS'}: {c.latex}")
        if item.restrictions_latex:
            outputs.append(
                {"label": "Valid only where", "latex": ", ".join(item.restrictions_latex)}
            )
    if r.status.value != "ok":
        notes.append(r.message)
    elif r.dropped:
        notes.append(f"{r.dropped} candidate(s) failed their checks and are not shown.")
    return _example(spec, r.status.value, _ode_inputs(spec), outputs, checks, notes)


def run_ode_numeric(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.ode_solve_numerical(
        OdeNumericInput(
            equations=spec["equations"],
            format=_syntax(spec),  # type: ignore[arg-type]
            independent=spec.get("independent"),
            conditions=spec.get("conditions", []),
            assumptions=spec.get("assumptions") or {},
            parameters=spec.get("parameters") or {},
            t_end=spec.get("t_end"),
            kind=spec.get("kind", "ivp"),
            method=spec.get("method", "auto"),
            rtol=spec.get("rtol", 1e-8),
            atol=spec.get("atol", 1e-10),
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.t:
        end = r.t_end
        for series in r.series:
            outputs.append(
                {
                    "label": f"{series.label_latex} at the end of the interval",
                    "text": f"{series.label_latex.replace(chr(92), '')}({end:g}) = {series.values[-1]:.6g}",
                }
            )
        notes.append(f"{r.method_used}: {r.method_reason}; {r.steps} steps.")
        if r.verification:
            for c in r.verification.checks:
                value = (
                    f" ({c.value:.1e} against {c.tolerance:.0e})"
                    if c.value is not None and c.tolerance
                    else ""
                )
                checks.append(f"{c.name.replace('_', ' ')}: {c.status}{value}")
        notes += [
            "A numerical approximation on the interval given: not exact, not valid beyond it; the checks are measurements, not a bound on the error."
        ]
        notes += [f"Warning: {w.replace('_', ' ')}." for w in r.warnings]
    else:
        notes.append(r.message)
    return _example(spec, r.status.value, _ode_inputs(spec), outputs, checks, notes)


def run_sums(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    r = engine.sums(
        SumsInput(
            expression=_expr(spec),
            action=spec.get("action", "expand"),
            variable=spec.get("variable"),
            candidate=spec.get("candidate"),
            sample_means=spec.get("sample_means") or [],
        )
    )
    inputs = [_source_line(spec, "Expression", reading=r.input_latex)]
    if spec.get("candidate"):
        inputs.append({"label": "Answer to check", "source": spec["candidate"]["result"]})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Result", "latex": r.result_latex})
        if r.verification:
            v = r.verification
            what = f"{v.instances_agreed} of {v.instances_checked}"
            checks.append(
                f"{what} explicit instances agree; " + v.describe()
                if not v.method.startswith("partial sums")
                else f"{what} points agree with {v.method}"
            )
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_expectation(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    r = engine.expectation(
        ExpectationInput(
            expression=_expr(spec),
            random=spec["random"],
            independent=spec.get("independent") or [],
            constants=spec.get("constants") or [],
            action=spec.get("action", "expand"),
            candidate=spec.get("candidate"),
        )
    )
    inputs = [
        _source_line(spec, "Expression", reading=r.input_latex),
        {"label": "Random variables", "source": ", ".join(spec["random"])},
    ]
    if spec.get("constants"):
        inputs.append({"label": "Constants", "source": ", ".join(spec["constants"])})
    if spec.get("independent"):
        inputs.append(
            {
                "label": "Independence you stated",
                "source": "; ".join(" and ".join(g) for g in spec["independent"]),
            }
        )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.result_latex:
        outputs.append({"label": "Result", "latex": r.result_latex})
        if r.given:
            notes.append(
                "Holds given: "
                + "; ".join(r.given)
                + " (Minerva does not check that this is true)."
            )
        else:
            notes.append("No independence was used.")
        if r.verification:
            checks.append(r.verification.describe())
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def _matrix_latex(rows: list[list[str]]) -> str:
    return "\\begin{pmatrix}" + " \\\\ ".join(" & ".join(row) for row in rows) + "\\end{pmatrix}"


_GREEK_TEX = {
    "alpha": "\\alpha",
    "beta": "\\beta",
    "mu": "\\mu",
    "sigma": "\\sigma",
    "theta": "\\theta",
    "lam": "\\lambda",
}


def run_poisson_counts(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    from minerva_engine.stats.poisson_counts import PoissonCountsInput

    request = PoissonCountsInput(**spec["request"])
    report = engine.poisson_counts(request)
    inputs = [
        {"label": f"Count {i}", "source": f"weight {term.weight}, mean {term.rate}"}
        for i, term in enumerate(request.terms, 1)
    ]
    inputs.append({"label": "Dependence", "source": request.dependence.replace("_", " ")})
    outputs = [
        {"label": label, "latex": value} for label, value in report.expressions_latex.items()
    ]
    checks = [check.method for check in report.checks if check.passed]
    notes = [
        *report.premises,
        *dict.fromkeys(condition.how for condition in report.conditions),
        report.message,
    ]
    if spec.get("expected_status", "ok") != report.status.value:
        raise ValueError(f"{spec['id']}: {report.status.value}, {report.message}")
    return _example(spec, report.status.value, inputs, outputs, checks, notes)


def run_lda(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    from minerva_engine.stats.lda import LdaInput

    request = LdaInput(**spec["request"])
    result = engine.lda_collapsed(request)
    if result.status.value != "ok":
        raise ValueError(f"{spec['id']}: {result.status.value}, {result.message}")
    inputs = [{"label": "Assigned corpus and priors", "source": json.dumps(spec["request"])}]
    outputs = [
        {
            "label": "Document-topic Dirichlet parameters",
            "latex": _matrix_latex(result.document_topic_parameters),
        },
        {
            "label": "Topic-word Dirichlet parameters",
            "latex": _matrix_latex(result.topic_word_parameters),
        },
        {
            "label": "Mean topic probabilities by document",
            "latex": _matrix_latex(result.document_topic_means),
        },
        {
            "label": "Mean word probabilities by topic",
            "latex": _matrix_latex(result.topic_word_means),
        },
    ]
    if result.next_word_probabilities:
        outputs.append(
            {
                "label": "Next-word probabilities in vocabulary order",
                "latex": _matrix_latex([result.next_word_probabilities]),
            }
        )
    if result.held_out_topic_probabilities:
        outputs.append(
            {
                "label": "Unnormalized topic weights",
                "latex": _matrix_latex([result.held_out_topic_weights]),
            }
        )
        outputs.append(
            {
                "label": "Topic probabilities for the held-out token",
                "latex": _matrix_latex([result.held_out_topic_probabilities]),
            }
        )
    return _example(
        spec, result.status.value, inputs, outputs, result.verification, [result.message]
    )


def run_statistics(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    request = StatModelInput(
        family=spec["family"],
        parametrization=spec.get("parametrization"),
        parameters=spec.get("parameters") or {},
        observation=spec.get("observation"),
        sample_size=spec.get("sample_size"),
        iid=spec.get("iid"),
        estimate=spec.get("estimate") or [],
        action=spec["action"],
        prior=spec.get("prior"),
        data=spec.get("data"),
        candidate=spec.get("candidate"),
        function=spec.get("function"),
        assumptions=spec.get("assumptions") or {},
    )
    r = engine.statistical_model(request)
    inputs = [{"label": "Model", "source": f"{spec['family']}, action {spec['action']}"}]
    if spec.get("parameters"):
        inputs.append(
            {
                "label": "Known parameters",
                "source": ", ".join(f"{k} = {v}" for k, v in spec["parameters"].items()),
            }
        )
    if spec.get("sample_size"):
        said = (
            "stated: independent and identically distributed" if spec.get("iid") else "NOT stated"
        )
        inputs.append(
            {
                "label": "Observations",
                "source": f"{spec['sample_size']} observations of {spec.get('observation', 'x')} ({said})",
            }
        )
    if spec.get("data"):
        inputs.append({"label": "Data", "source": ", ".join(spec["data"])})
    if spec.get("prior"):
        pr = spec["prior"]
        on_variance = pr["family"] == "inverse_gamma" and pr.get("parametrization") == "sqrt"
        inputs.append(
            {
                "label": "Prior on the variance (yours)" if on_variance else "Prior (yours)",
                "source": f"{pr['family']}({', '.join(f'{k} = {v}' for k, v in pr['parameters'].items())})",
            }
        )
    if spec.get("estimate"):
        inputs.append({"label": "Parameters", "source": ", ".join(spec["estimate"])})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        outputs += [
            {"label": name.capitalize(), "latex": latex} for name, latex in r.moments_latex.items()
        ]
        outputs += [{"label": name, "latex": latex} for name, latex in r.expressions_latex.items()]
        for e in r.estimates:
            outputs.append({"label": f"Estimator of {e.parameter}", "latex": e.latex})
            if e.optimum:
                notes.append(
                    f"{e.parameter}: {e.optimum} maximum ({e.optimum_evidence}); "
                    + (
                        " ".join(f"valid only if ${c.latex}$." for c in e.admissible_if)
                        or "no condition on the data."
                    )
                )
        if r.matrix_latex:
            outputs.append({"label": "Fisher information", "latex": _matrix_latex(r.matrix_latex)})
        if r.posterior:
            outputs.append(
                {
                    "label": f"Posterior ({r.posterior.family})",
                    "latex": ",\\; ".join(
                        f"{_GREEK_TEX.get(k, k)} = {v}"
                        for k, v in r.posterior.parameters_latex.items()
                    ),
                }
            )
            if r.posterior.density_latex and r.posterior.support_latex:
                outputs.append(
                    {
                        "label": "Normalized posterior density",
                        "latex": rf"{r.posterior.density_latex},\quad {r.posterior.support_latex}",
                    }
                )
            for marginal in r.posterior.marginals:
                outputs.append(
                    {
                        "label": f"Marginal density of {marginal.parameter}",
                        "latex": rf"{marginal.density_latex},\quad {marginal.support_latex}",
                    }
                )
        checks += [f"{c.method}: {c.points_agreed} of {c.points_checked}" for c in r.checks]
        if r.premises:
            notes.append("Holds given: " + "; ".join(r.premises) + ".")
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_telescoping(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.creative_telescoping(
        TelescopingInput(
            input=spec["input"],
            format=_syntax(spec),  # type: ignore[arg-type]
            assumptions=spec.get("assumptions") or {},
            variable=spec["variable"],
            parameter=spec["parameter"],
            lower=spec.get("lower"),
            upper=spec.get("upper"),
        )
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.operator:
        outputs.append({"label": f"Operator (order {r.operator.order})", "latex": r.operator.latex})
    if r.certificate:
        outputs.append({"label": "Certificate G", "latex": r.certificate.latex})
    if r.certificate_check:
        c = r.certificate_check
        checks.append(
            f"{'proved exactly' if c.symbolic_zero else 'not proved'}: {c.note}; numerical legs "
            f"{c.numeric_points_agreed}/{c.numeric_points_checked} and "
            f"{c.derivative_points_agreed}/{c.derivative_points_checked}"
        )
    for cond in r.conditions:
        checks.append(f"{'established' if cond.established else 'NOT established'}: {cond.how}")
    if r.boundary:
        outputs.append({"label": "Boundary contribution", "latex": r.boundary.contribution_latex})
    if r.equation:
        outputs.append({"label": "Differential equation", "latex": r.equation.latex})
    if r.result_latex:
        outputs.append({"label": "Value", "latex": f"I = {r.result_latex}"})
    if r.value_verification:
        checks.append(r.value_verification.note)
    notes.extend(r.unresolved)
    notes.append(f"{r.outcome}: {r.message}")
    inputs = [_source_line(spec, "Integrand", engine)]
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_integrate(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    r = engine.integrate(
        _expr(spec),
        spec.get("variable", "x"),
        spec.get("lower"),
        spec.get("upper"),
        spec.get("strategy"),
        spec.get("parameter"),
        kind=spec.get("kind"),
        target=spec.get("target"),
        bound_order=spec.get("bound_order"),
    )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.given:
        notes.append(
            "Holds given " + ", ".join(f"${g.latex}$" for g in r.given) + " (your stated order)."
        )
    if r.improper is not None:
        notes.append(
            f"Convergence verdict: {r.improper.verdict.replace('_', ' ')}"
            + (
                f" (ordinary integral: {r.improper.ordinary_verdict.replace('_', ' ')})"
                if r.improper.ordinary_verdict and r.improper.ordinary_verdict != r.improper.verdict
                else ""
            )
            + "."
        )
    if r.claim_verdict:
        notes.append(f"Claimed value: {r.claim_verdict.replace('_', ' ')}.")
    if r.integral_kind == "principal_value" and r.result_latex:
        outputs.append(
            {
                "label": "Cauchy principal value (not the value of the integral)",
                "latex": r.result_latex,
            }
        )
    elif r.notation_latex and r.parameter is not None:
        outputs.append({"label": "Taken", "latex": r.notation_latex})
    if r.result_latex and r.integral_kind != "principal_value":
        label = "Derivative" if r.parameter else "Value" if r.definite else "Antiderivative"
        outputs.append({"label": label, "latex": r.result_latex})
    if r.representation_latex:
        outputs.append(
            {"label": "Representation (not a closed form)", "latex": r.representation_latex}
        )
    for c in r.conditions_latex:
        outputs.append({"label": "Needs", "latex": c})
    lz = r.leibniz
    if lz is not None and r.status.value == "ok":
        outputs.append({"label": "Boundary term f(b) b'", "latex": lz.upper_term_latex})
        outputs.append({"label": "Boundary term f(a) a'", "latex": lz.lower_term_latex})
        if lz.verification.passed:
            checks.append(
                "finite difference of quadrature of the original integral at "
                f"{lz.verification.points_agreed}/{lz.verification.points_checked} parameter values"
            )
    if r.result_kind == "numeric" and r.numeric:
        notes.append(
            f"Numerical estimate {r.numeric} (estimated error {r.numeric_error}); not a formula."
        )
    s = r.strategy
    if s is not None:
        if s.technique and s.technique != "direct":
            notes.append(
                f"Technique: {s.technique.replace('_', ' ')} ({s.why}); verification: {s.verification}."
            )
            outputs += [
                {"label": step.what.capitalize(), "latex": step.latex} for step in s.steps[:-1]
            ]
        for a in s.attempts:
            if a.outcome in ("blocked", "failed_verification"):
                notes.append(
                    f"{a.technique.replace('_', ' ')}: {a.outcome}"
                    + (f" ({a.detail})" if a.detail else "")
                )
    if r.quadrature and r.quadrature.passed:
        checks.append(
            f"quadrature at {r.quadrature.points_agreed}/{r.quadrature.points_checked} parameter points"
        )
    if r.verification and r.verification.passed:
        checks.append(
            f"numerical derivative at {r.verification.points_agreed}/{r.verification.points_checked} points"
            + ("; symbolic derivative equals the integrand" if r.verification.symbolic_zero else "")
        )
    notes.append(r.message)
    return _example(
        spec, r.status.value, [_source_line(spec, "Integrand", engine)], outputs, checks, notes
    )


def run_mvn(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    r = engine.multivariate_normal(
        MvnInput(
            mean=spec["mean"],
            covariance=spec["covariance"],
            variables=spec.get("variables"),
            action=spec["action"],
            iid=spec.get("iid"),
            sample_size=spec.get("sample_size"),
            keep=spec.get("keep"),
            given=spec.get("given"),
            matrix=spec.get("matrix"),
            offset=spec.get("offset"),
            assumptions=spec.get("assumptions") or {},
        )
    )
    inputs = [
        {"label": "Mean", "source": ", ".join(spec["mean"])},
        {"label": "Covariance", "source": "; ".join(", ".join(row) for row in spec["covariance"])},
        {"label": "Action", "source": spec["action"]},
    ]
    if spec.get("iid"):
        inputs.append(
            {
                "label": "Sample",
                "source": f"{spec['sample_size']} independent pairs sharing the given model",
            }
        )
    if spec.get("keep"):
        inputs.append({"label": "Component kept", "source": spec["keep"]})
    if spec.get("given"):
        inputs.append(
            {"label": "Given", "source": ", ".join(f"{k} = {v}" for k, v in spec["given"].items())}
        )
    if spec.get("matrix"):
        inputs.append(
            {
                "label": "Map A X + b",
                "source": "A = "
                + "; ".join(", ".join(row) for row in spec["matrix"])
                + ", b = "
                + ", ".join(spec["offset"]),
            }
        )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        outputs.append({"label": "Mean", "latex": _matrix_latex([[e] for e in r.mean_latex])})
        outputs.append({"label": "Covariance", "latex": _matrix_latex(r.covariance_latex)})
        if r.density_latex:
            outputs.append({"label": "Density", "latex": r.density_latex})
        if r.likelihood_latex:
            outputs.extend(
                [
                    {"label": "Likelihood", "latex": r.likelihood_latex},
                    {"label": "Log likelihood", "latex": r.log_likelihood_latex},
                ]
            )
        if r.correlation_latex:
            outputs.append({"label": "Correlation", "latex": r.correlation_latex})
        checks += [f"{c.method}: {c.points_agreed} of {c.points_checked}" for c in r.checks]
        if r.premises:
            notes.append("Holds given: " + "; ".join(r.premises) + ".")
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_numeric(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    fields = (
        "action",
        "expression",
        "format",
        "values",
        "assumptions",
        "digits",
        "data",
        "variance",
        "points",
        "centers",
        "counts",
        "columns",
        "response",
        "predictors",
        "intercept",
        "show",
        "variable",
        "lower",
        "upper",
    )
    r = engine.numeric(NumericInput.model_validate({k: spec[k] for k in fields if k in spec}))
    inputs: list[dict[str, str]] = [{"label": "Action", "source": spec["action"]}]
    if spec.get("expression"):
        inputs.append({"label": "Expression", "source": spec["expression"]})
    if spec.get("values"):
        inputs.append(
            {
                "label": "Values",
                "source": ", ".join(f"{k} = {v}" for k, v in spec["values"].items()),
            }
        )
    if spec.get("data"):
        inputs.append({"label": "Data", "source": ", ".join(spec["data"])})
    for key, label in (("points", "Points"), ("centers", "Centers")):
        if spec.get(key):
            inputs.append(
                {"label": label, "source": "; ".join(f"({', '.join(p)})" for p in spec[key])}
            )
    if spec.get("counts"):
        inputs.append(
            {
                "label": "Counts",
                "source": ", ".join(f"{k} = {v}" for k, v in spec["counts"].items()),
            }
        )
    for name, column in spec.get("columns", {}).items():
        inputs.append({"label": f"Column {name}", "source": ", ".join(column)})
    if spec.get("response"):
        inputs.append(
            {
                "label": "Model",
                "source": f"{spec['response']} ~ {' + '.join(spec.get('predictors', []))}"
                + ("" if spec.get("intercept", True) else " (no intercept)"),
            }
        )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for v in r.values:
            if v.undefined:
                notes.append(f"{v.label}: {v.undefined}.")
            elif v.exact_latex is None and v.decimal is not None:
                outputs.append({"label": v.label, "latex": v.decimal})
            else:
                outputs.append(
                    {"label": v.label, "latex": f"{v.exact_latex} \\approx {v.decimal}"}
                    if v.decimal != v.exact_latex
                    else {"label": v.label, "latex": v.exact_latex or ""}
                )
        for formula in r.derivation_latex:
            outputs.append({"label": "Kinematic relation", "latex": formula})
        for row in r.values:
            if row.key in r.directions:
                notes.append(f"{row.label}: {r.directions[row.key]} along the lab axis.")
        for a in r.assignments:
            notes.append(
                f"Nearest center of p{a.point}: {', '.join(f'c{k}' for k in a.nearest)}"
                + (" (tie)." if len(a.nearest) > 1 else ".")
            )
        if r.check is not None:
            checks.append(f"{r.check.route}: {r.check.agreed} of {r.check.compared} agree")
        notes += r.notes
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def _run_contour(spec: dict[str, Any], engine: Engine) -> dict[str, Any]:
    c = spec["contour"]
    r = engine.plot(PlotInput.model_validate({"contour": c}))
    inputs = [
        {"label": "Mean", "source": f"({', '.join(c['mean'])})"},
        {"label": "Covariance", "source": str(c["covariance"]).replace("'", "")},
        {"label": "Probabilities", "source": ", ".join(c["probabilities"])},
    ]
    outputs: list[dict[str, str]] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for k in r.contours:
            major, minor = k.axes
            outputs.append(
                {
                    "label": f"contour enclosing {k.probability_text}",
                    "latex": (
                        f"Q = {k.c:.6g},\\ f = {k.level:.6g},\\ "
                        f"\\text{{half-lengths }} {major.half_length:.6g},\\ {minor.half_length:.6g}"
                    ),
                }
            )
        view = r.contour_view
        if view is not None:
            notes.append(
                "checks passed: "
                + ", ".join(k.kind.replace("_", " ") for k in view.checks if k.passed)
            )
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, [], notes)


def run_plot(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    if spec.get("contour"):
        return _run_contour(spec, engine)
    r = engine.plot(
        PlotInput.model_validate({"curves": spec["curves"], "window": spec.get("window")})
    )
    inputs = [
        {
            "label": "Curve",
            "source": c.get("expression")
            or f"{c['family']}({', '.join(f'{k} = {v}' for k, v in c.get('parameters', {}).items())})",
        }
        for c in spec["curves"]
    ]
    if spec.get("window"):
        inputs.append(
            {"label": "Window", "source": f"[{spec['window']['lower']}, {spec['window']['upper']}]"}
        )
    outputs: list[dict[str, str]] = []
    notes: list[str] = []
    if r.status.value == "ok":
        for c in r.curves:
            outputs.append(
                {"label": f"{c.kind} on [{c.lower:.6g}, {c.upper:.6g}]", "latex": c.latex}
            )
            gaps = ", ".join(f"{e.reason} at {e.x:.6g}" for e in c.excluded)
            notes.append(
                f"{c.points} samples, {len(c.segments)} segment(s)"
                + (f", {len(c.mass)} mass points" if c.mass else "")
                + (f"; gaps: {gaps}" if gaps else "")
                + (
                    f"; probability outside the chosen window {c.tail_mass:.2g}"
                    if c.tail_mass is not None
                    else ""
                )
            )
    elif r.reason:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, [], notes)


def run_galois(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    r = engine.galois(
        spec["input"], spec.get("variable"), spec.get("permutation"), spec.get("view", "group")
    )
    inputs = [{"label": "Polynomial", "source": spec["input"], "syntax": "latex"}]
    if spec.get("permutation"):
        inputs.append({"label": "Permutation", "source": spec["permutation"], "syntax": "text"})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.group_name_latex:
        outputs.append({"label": "Galois group", "latex": r.group_name_latex})
        notes.append(f"order {r.order}; solvable {r.solvable}; abelian {r.abelian}")
        if r.roots:
            notes.append("roots: " + "; ".join(f"{x.label} = {x.value[:12]}" for x in r.roots))
        if r.composition_series:
            outputs.append(
                {
                    "label": "Composition series",
                    "latex": " \\triangleright ".join(s.name_latex for s in r.composition_series),
                }
            )
        if r.permutation_check is not None:
            pc = r.permutation_check
            notes.append(f"permutation {pc.permutation}: in the group {pc.in_group}; {pc.message}")
        if r.check is not None:
            checks.append(
                f"roots and resolvents at {r.check.precisions} digits; discriminant criterion "
                f"{r.check.discriminant_criterion}; second algorithm {r.check.second_algorithm.replace('_', ' ')}"
            )
    if r.correspondence is not None:
        for row in r.correspondence.rows:
            if row.minimal_polynomial_latex:
                outputs.append(
                    {
                        "label": f"Fixed field of {row.subgroup.name} (index {row.index}), minimal polynomial",
                        "latex": row.minimal_polynomial_latex,
                    }
                )
        notes.append(f"{r.correspondence.total_subgroups} subgroups")
    if r.frobenius is not None:
        f = r.frobenius
        notes.append(
            f"{f.primes_used} primes up to {f.last_prime}; "
            + "; ".join(
                f"{s.shape}: observed {s.observed_fraction:.3f}, group {s.group_fraction:.3f}"
                for s in f.shapes
            )
        )
        checks.append(f"every factorisation pattern is a cycle shape of the group ({f.status})")
    if r.radicals is not None:
        for fm in r.radicals.formulas:
            outputs.append({"label": f"Root {fm.label}", "latex": fm.latex})
        checks.append("each formula equals its numbered root at 60 and 120 digits")
    notes.extend([r.message, *r.notes])
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_groups(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    """One example of the finite-group tool: the request is the spec without its bookkeeping keys."""
    del kb
    request = {k: v for k, v in spec.items() if k not in ("id", "title", "op", "note")}
    r = engine.groups(**request)
    shown = ", ".join(f"{k} = {v}" for k, v in request.items() if k != "action")
    inputs = [{"label": f"Action: {request['action']}", "source": shown, "syntax": "text"}]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        outputs.append({"label": "Result", "text": r.message})
        if r.group is not None:
            notes.append(f"{r.group.name}: order {r.group.order}. {r.group.convention}")
        if r.describe is not None and r.describe.subgroup_total is not None:
            notes.append(
                f"{r.describe.subgroup_total} subgroups in {r.describe.subgroup_class_total} conjugacy classes"
            )
        if r.action_section is not None and r.action_section.burnside is not None:
            b = r.action_section.burnside
            outputs.append({"label": f"Burnside count, {b.colours} colours", "text": str(b.count)})
            if b.brute_force is not None:
                checks.append(
                    f"every colouring listed and its orbits counted directly: {b.brute_force}"
                )
        if r.hom is not None and r.hom.isomorphic is False:
            outputs.append(
                {"label": "Differing invariant", "text": r.hom.differing_invariant or ""}
            )
        if r.hom is not None and r.hom.well_defined is False:
            outputs.append({"label": "Refused", "text": r.hom.failing_detail})
        checks.append(
            f"{len(r.checks)} checks, each recomputed by a second route; exhaustive, not a proof"
        )
    else:
        notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_lie_algebra(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    """One example of the Lie algebra tool: the request is the spec without its bookkeeping keys."""
    del kb
    from minerva_engine.lie import LieAlgebraInput

    request = LieAlgebraInput(
        **{k: v for k, v in spec.items() if k not in ("id", "title", "op", "note")}
    )
    r = engine.lie_algebra(request)
    inputs = [
        {
            "label": f"{request.action} in {request.algebra}",
            "source": ", ".join(request.irreps),
            "syntax": "text",
        }
    ]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        outputs.append({"label": "Result", "text": r.message})
        outputs += [
            {
                "label": row.label,
                "text": f"{row.latex}" + (f" ({row.condition})" if row.condition else ""),
            }
            for row in r.rows[:3]
        ]
        checks += [c if isinstance(c, str) else c.name for c in r.checks]
        notes += r.conditions
    else:
        notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_small_tool(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    """spin_multiplets, finite_probability and solve_conditions: the request is the spec without its
    bookkeeping keys."""
    del kb
    from minerva_engine.finite_probability import FiniteProbabilityInput
    from minerva_engine.solve_conditions import SolveConditionsInput
    from minerva_engine.spin_multiplets import SpinMultipletsInput

    op = spec["op"]
    model, run = {
        "spin_multiplets": (SpinMultipletsInput, engine.spin_multiplets),
        "finite_probability": (FiniteProbabilityInput, engine.finite_probability),
        "solve_conditions": (SolveConditionsInput, engine.solve_conditions),
    }[op]
    fields = {k: v for k, v in spec.items() if k not in ("id", "title", "op", "note")}
    r = run(model(**fields))
    inputs = [
        {"label": op, "source": "; ".join(f"{k}={v}" for k, v in fields.items()), "syntax": "text"}
    ]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        outputs.append({"label": "Result", "text": r.message})
        outputs += [
            {
                "label": row.label,
                "text": f"{row.latex}" + (f" ({row.condition})" if row.condition else ""),
            }
            for row in r.rows[:3]
        ]
        checks += [c if isinstance(c, str) else c.name for c in r.checks]
        notes += r.conditions
    else:
        notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_complex_plane(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    request = ComplexPlaneInput.model_validate(
        {k: v for k, v in spec.items() if k not in ("id", "title", "op", "note")}
    )
    r = engine.complex_plane(request)
    inputs: list[dict[str, str]] = []
    if request.expression:
        inputs.append({"label": "f(z)", "source": request.expression, "syntax": "text"})
    if request.contour is not None:
        shape = ", ".join(
            f"{k} = {v}" for k, v in request.contour.model_dump(exclude_none=True).items()
        )
        inputs.append({"label": "Contour", "source": shape})
    if request.point:
        inputs.append({"label": "Point", "source": request.point})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        if r.result_latex:
            outputs.append({"label": "Integral", "latex": r.result_latex})
        elif r.residue_latex is not None:
            outputs.append({"label": f"Residue (order {r.order})", "latex": r.residue_latex})
        elif r.value_latex is not None:
            outputs.append({"label": "Value (evaluated numerically)", "latex": r.value_latex})
        if r.evidence:
            checks.append(f"evidence: {r.evidence.replace('_', ' ')}")
        if r.check is not None:
            checks.append(r.check.message)
    else:
        notes.append(f"Refused ({r.reason}).")
    notes.append(r.message)
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_algebraic(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    action = spec["action"]
    r = engine.algebraic(
        action,
        expression=spec.get("input"),
        roots=spec.get("roots") or [],
        variable=spec.get("variable", "x"),
    )
    numbers = [spec["input"]] if action == "minimal_polynomial" else list(spec["roots"])
    inputs = [{"label": "Number", "source": n, "syntax": "latex"} for n in numbers]
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok":
        if r.polynomial_latex:
            outputs.append({"label": "Minimal polynomial", "latex": r.polynomial_latex})
        if r.product_latex:
            outputs.append({"label": "Expanded product", "latex": r.product_latex})
        for c in r.product_coefficients:
            kind = "integer" if c.integer else "rational" if c.rational else "irrational"
            notes.append(f"coefficient of x^{c.power}: {kind}, about {c.value}")
        if r.check is not None:
            checks.append(
                "vanishes at the number to 60 and 120 digits; irreducible over the rationals; "
                f"second algorithm {r.check.second_algorithm.replace('_', ' ')}"
            )
    notes.extend([r.message, *r.notes])
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_limit(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    r = engine.limit(
        LimitInput(
            expression=_expr(spec),
            variable=spec["variable"],
            point=str(spec["point"]),
            direction=spec.get("direction", "both"),
            claimed=spec.get("claimed"),
        )
    )
    inputs = [
        {"label": "Expression", "source": spec["input"], "syntax": _syntax(spec)},
        {
            "label": "Variable and point",
            "source": f"{spec['variable']} -> {spec['point']}",
            "syntax": "latex",
        },
    ]
    if spec.get("claimed"):
        inputs.append(
            {"label": "Claimed value", "source": spec["claimed"], "syntax": _syntax(spec)}
        )
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    notes: list[str] = []
    if r.status.value == "ok" and r.limit_latex:
        outputs.append({"label": "Limit", "latex": r.limit_latex})
    for side in r.sides:
        label = {
            "right": "from the right",
            "left": "from the left",
            "infinity": "along the variable",
        }[side.side]
        if side.status.value == "ok" and side.limit_latex and side.check:
            c = side.check
            detail = (
                c.sequence_summary
                or f"{c.verdict}, uncertainty {c.closest_error} at {c.closest_scale}"
            )
            checks.append(f"{label}: ${side.limit_latex}$ ({c.method.replace('_', ' ')}; {detail})")
        else:
            notes.append(f"{label}: not verified ({side.reason})")
    if r.claim_verdict:
        claim_words = {
            "confirmed": "the claimed value was confirmed by the same check",
            "differs": "the claimed value does not match what was verified",
            "not_confirmed": "the claimed value was not confirmed (nothing was verified)",
        }
        notes.append(claim_words[r.claim_verdict])
    notes.extend([r.message, *r.notes])
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


def run_integral_transform(
    spec: dict[str, Any], engine: Engine, kb: KnowledgeBase
) -> dict[str, Any]:
    del kb
    from minerva_engine import IntegralTransformInput

    r = engine.integral_transform(
        IntegralTransformInput(
            action=spec["action"],
            expression=spec["input"],
            format=spec.get("format", "latex"),
            variable=spec.get("variable"),
            result_variable=spec.get("result_variable"),
            order=spec.get("order"),
            lower=spec.get("lower"),
            second=spec.get("second"),
            kind=spec.get("kind"),
            convention=spec.get("convention"),
            assumptions=spec.get("assumptions", {}),
            candidate=spec.get("candidate"),
        )
    )
    inputs = [{"label": "Function", "source": spec["input"], "syntax": _syntax(spec)}]
    if spec.get("candidate"):
        inputs.append({"label": "Candidate", "source": spec["candidate"], "syntax": _syntax(spec)})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.result_latex:
        outputs.append({"label": "Result", "latex": r.result_latex})
    outputs.extend({"label": "Condition", "latex": c} for c in r.conditions_latex)
    if r.verdict:
        checks.append(f"verdict: {r.verdict}")
    if r.verification and r.verification.passed:
        checks.append(
            f"quadrature at {r.verification.numeric_points} points, max relative difference "
            f"{r.verification.max_rel_error}"
        )
    return _example(spec, r.status.value, inputs, outputs, checks, [r.message, *r.notes])


def run_curve_motion(spec: dict[str, Any], engine: Engine, kb: KnowledgeBase) -> dict[str, Any]:
    del kb
    from minerva_engine import CurveMotionInput

    request = CurveMotionInput(**spec["request"])
    r = engine.curve_motion(request)
    syntax = request.format
    inputs: list[dict[str, str]] = [
        {"label": "Coordinates", "source": ", ".join(request.coordinates), "syntax": "text"}
    ]
    for name, source in (request.curve or {}).items():
        inputs.append({"label": f"Curve: {name}", "source": source, "syntax": syntax})
    if request.potential:
        inputs.append({"label": "Potential V", "source": request.potential, "syntax": syntax})
    if request.mass:
        inputs.append({"label": "Mass", "source": request.mass, "syntax": syntax})
    outputs: list[dict[str, str]] = []
    checks: list[str] = []
    if r.status.value == "ok":
        for e in r.times:
            outputs.append(
                {"label": f"T from {e.label or e.start}", "latex": "T \\approx " + e.value[:12]}
            )
        if r.representation_latex:
            outputs.append(
                {"label": "Formulation (not evaluated)", "latex": r.representation_latex}
            )
    for c in r.checks:
        if c.passed:
            checks.append(f"{c.name.replace('_', ' ')}: passed")
    notes = [r.message]
    if r.verdict:
        notes.append(f"verdict: {r.verdict}")
    if r.reason:
        notes.append(f"reason: {r.reason}")
    return _example(spec, r.status.value, inputs, outputs, checks, notes)


RUNNERS = {
    "curve_motion": run_curve_motion,
    "integral_transform": run_integral_transform,
    "algebraic": run_algebraic,
    "galois": run_galois,
    "groups": run_groups,
    "lie_algebra": run_lie_algebra,
    "spin_multiplets": run_small_tool,
    "finite_probability": run_small_tool,
    "solve_conditions": run_small_tool,
    "limit": run_limit,
    "ode_analyze": run_ode_analyze,
    "ode_solve": run_ode_solve,
    "ode_numeric": run_ode_numeric,
    "simplify": run_simplify,
    "identity": run_identity,
    "inequality": run_inequality,
    "equation_step": run_equation_step,
    "differentiate": run_differentiate,
    "time_derivative": run_time_derivative,
    "expand_motion": run_expand_motion,
    "series": run_series,
    "approximation": run_approximation,
    "matrix": run_matrix,
    "sums": run_sums,
    "expectation": run_expectation,
    "statistics": run_statistics,
    "poisson_counts": run_poisson_counts,
    "wkb": run_field_tool,
    "dirac_algebra": run_field_tool,
    "random_variable_transform": run_field_tool,
    "lda_collapsed": run_lda,
    "green_function": run_field_tool,
    "pde": run_field_tool,
    "perturbation_series": run_field_tool,
    "check_trajectory": run_field_tool,
    "linear_gaussian": run_field_tool,
    "hypothesis_test": run_field_tool,
    "logistic_regression": run_field_tool,
    "quantum_perturbation": run_field_tool,
    "markov_chain": run_field_tool,
    "mvn": run_mvn,
    "plot": run_plot,
    "complex_plane": run_complex_plane,
    "numeric": run_numeric,
    "geometry": run_geometry,
    "vector": run_vector,
    "electromagnetism": run_electromagnetism,
    "distribution": run_distribution,
    "statmech": run_statmech,
    "gaussian_functional": run_field_tool,
    "feynman_diagrams": run_field_tool,
    "nuclear_forces": run_field_tool,
    "field_quantization": run_field_tool,
    "free_field_kernel": run_field_tool,
    "spacetime_kinematics": run_field_tool,
    "hamiltonian_mechanics": run_field_tool,
    "quantum_operators": run_field_tool,
    "convert_units": run_field_tool,
    "check_formula": run_field_tool,
    "four_vectors": run_field_tool,
    "stochastic_process": run_field_tool,
    "identities": run_identities,
    "tensor": run_tensor,
    **{op: run_ml_tool for op in ML_TOOLS},
    "solve": run_solve,
    "units": run_units,
    "lagrangian": run_lagrangian,
    "routh": run_routh,
    "effective_potential": run_effective_potential,
    "recurrence": run_recurrence,
    "variation": run_variation,
    "invariants": run_invariants,
    "discovery": run_discovery,
    "telescoping": run_telescoping,
    "integrate": run_integrate,
    "entry": run_entry,
    "read_formulas": run_read_formulas,
    "substitute": run_substitute,
    "rewrite": run_rewrite,
    "isolate": run_isolate,
}


EXAMPLE_TIMEOUT_SECONDS = 120.0


def _new_engine() -> tuple[Engine, KnowledgeBase]:
    # Generous on purpose: a result must not depend on how fast the machine is. With the default 10 s, five
    # examples near their limit turned into `resource_limit` on a slow or busy runner and the generated files
    # no longer matched. A call that really cannot finish is still stopped by its own size and step caps.
    return Engine(Limits(timeout_seconds=EXAMPLE_TIMEOUT_SECONDS)), KnowledgeBase.load()


def _worker(specs: list[dict[str, Any]], todo: Any, done: Any) -> None:
    """A forked process: takes example numbers from `todo` until the sentinel, answers `(number, result | error)`."""
    engine, kb = _new_engine()
    while (number := todo.get()) is not None:
        try:
            done.put((number, RUNNERS[specs[number]["op"]](specs[number], engine, kb), None))
        except BaseException as exc:  # reported to the parent, which raises it
            done.put((number, None, f"{specs[number]['id']}: {type(exc).__name__}: {exc}"))


def _run_parallel(specs: list[dict[str, Any]], jobs: int) -> list[dict[str, Any]]:
    """The examples' results, in order, from `jobs` forked processes (each with an engine of its own)."""
    context = get_context("fork")
    todo, done = context.Queue(), context.Queue()
    for number in range(len(specs)):
        todo.put(number)
    for _ in range(jobs):
        todo.put(None)
    workers = [context.Process(target=_worker, args=(specs, todo, done)) for _ in range(jobs)]
    for worker in workers:
        worker.start()
    results: dict[int, dict[str, Any]] = {}
    failure: str | None = None
    for _ in range(len(specs)):
        number, result, error = done.get()
        if error is not None:
            failure = failure or error
        else:
            results[number] = result
    for worker in workers:
        worker.join()
    if failure is not None:
        raise RuntimeError(failure)
    return [results[number] for number in range(len(specs))]


def _clocked(ex: dict[str, Any]) -> bool:
    """An example whose output depends on finishing before a wall-clock deadline (a discovery ladder, not pinned)."""
    return ex["op"] == "discovery" and "pins" not in ex


def build(jobs: int = 1) -> dict[str, Any]:
    """Run every example and assemble the record. `jobs` > 1 runs the examples in that many processes (they are
    independent: each has its own engine); the record is the same, in the same order, whatever `jobs` is."""
    spec = yaml.safe_load(SOURCE.read_text())
    kb = KnowledgeBase.load()
    seen: set[str] = set()
    capabilities: list[dict[str, Any]] = []
    groups = [
        {"id": g["id"], "title": g["title"], "summary": " ".join(g["summary"].split())}
        for g in spec["groups"]
    ]
    group_ids = [g["id"] for g in groups]
    if len(set(group_ids)) != len(group_ids):
        raise SystemExit("duplicate group id")
    for cap in spec["capabilities"]:
        if cap.get("group") not in group_ids:
            raise SystemExit(
                f"{cap['id']}: group must be one of {', '.join(group_ids)} (got {cap.get('group')!r})"
            )
    for gid in group_ids:
        if gid in {c["id"] for c in spec["capabilities"]}:
            raise SystemExit(f"group id {gid} clashes with a capability id (page anchors)")
        if not any(c["group"] == gid for c in spec["capabilities"]):
            raise SystemExit(f"group {gid} has no capability")
    for cap in spec["capabilities"]:
        if cap["id"] in seen:
            raise SystemExit(f"duplicate capability id {cap['id']}")
        seen.add(cap["id"])
        if cap["status"] == "planned" and cap.get("examples"):
            raise SystemExit(f"{cap['id']}: planned capabilities carry no examples")
        for ex in cap.get("examples", []):
            if ex["id"] in seen:
                raise SystemExit(f"duplicate example id {ex['id']}")
            seen.add(ex["id"])
    specs = [ex for cap in spec["capabilities"] for ex in cap.get("examples", [])]
    if jobs > 1:
        # A discovery search without pinned families stops at a wall-clock deadline of its own, so it runs alone
        # after the pool: beside the other examples in a CPU-capped CI container it was cut on every attempt
        # (discovery-kepler-spherical, 1.6 s of 6.8 s on a quiet machine). The record is the same either way.
        clocked = [ex for ex in specs if _clocked(ex)]
        results = _run_parallel([ex for ex in specs if not _clocked(ex)], jobs)
        if clocked:
            engine, _ = _new_engine()
            results += [RUNNERS[ex["op"]](ex, engine, kb) for ex in clocked]
    else:
        engine, _ = _new_engine()
        results = [RUNNERS[ex["op"]](ex, engine, kb) for ex in specs]
    by_id = {r["id"]: r for r in results}
    for cap in spec["capabilities"]:
        examples = [by_id[ex["id"]] for ex in cap.get("examples", [])]
        capabilities.append(
            {
                "id": cap["id"],
                "title": cap["title"],
                "status": cap["status"],
                "group": cap["group"],
                "where": [WHERE[w] for w in cap.get("where", [])],
                "needs_model": bool(cap.get("needs_model", False)),
                "summary": " ".join(cap["summary"].split()),
                "limits": [" ".join(item.split()) for item in cap.get("limits", [])],
                "examples": examples,
            }
        )
    return {
        "handbook_entries": len(kb.entries),
        "groups": groups,
        "capabilities": capabilities,
    }


def _tex(latex: str) -> str:
    return f"${latex}$"


def _render_capability(cap: dict[str, Any]) -> list[str]:
    lines = [f"### {cap['title']}", ""]
    where = ", ".join(cap["where"])
    extra = " Needs a model you connect." if cap["needs_model"] else ""
    lines += [f"*Available in:* {where}.{extra}", "", cap["summary"], ""]
    if cap["limits"]:
        lines += ["**Limits**", ""] + [f"- {item}" for item in cap["limits"]] + [""]
    for ex in cap["examples"]:
        lines += [f"#### {ex['title']}", ""]
        for item in ex["input"]:
            value = f"`{item['source']}`" if "source" in item else item["text"]
            if item.get("syntax"):
                value += " (plain text)" if item["syntax"] == "text" else " (LaTeX)"
            if item.get("latex"):
                value += f", read as {_tex(item['latex'])}"
            lines.append(f"- **{item['label']}:** {value}")
        if ex["assumptions"]:
            lines.append(f"- **Assumptions:** {ex['assumptions']}")
        lines.append(f"- **Status:** `{ex['status']}`")
        for out in ex["outputs"]:
            parts = []
            if "latex" in out:
                parts.append(_tex(out["latex"]))
            if "text" in out:
                parts.append(out["text"])
            lines.append(f"- **{out['label']}:** {' — '.join(parts)}")
        for check in ex["checks"]:
            lines.append(f"- **Check:** {check}")
        for note in ex["notes"]:
            lines.append(f"- {note}")
        lines.append("")
    return lines


def render_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# Capabilities",
        "",
        "What Minerva can do today, with examples.",
        "",
        "<!-- Generated by scripts/capabilities.py from capabilities.yaml. Do not edit by hand. -->",
        "",
        "Every example below was run through the real engine and handbook by `scripts/capabilities.py`;",
        "the prose comes from [capabilities.yaml](capabilities.yaml). CI fails if this file is out of date,",
        "so a change in behaviour appears as a diff here. Regenerate with",
        "`uv run python scripts/capabilities.py`.",
        "",
        "**Available in** says which interface exposes a capability: the *workbench* forms, the *handbook pages*,",
        "the *chat* (needs a model you connect, see [self-hosting.md](self-hosting.md)) or the *HTTP API*.",
        "",
    ]
    available = [c for c in data["capabilities"] if c["status"] == "available"]
    planned = [c for c in data["capabilities"] if c["status"] == "planned"]
    for group in data["groups"]:
        members = [c for c in available if c["group"] == group["id"]]
        if not members:
            continue
        lines += [f"## {group['title']}", "", group["summary"], ""]
        for cap in members:
            lines += _render_capability(cap)
    lines += [
        "## Planned",
        "",
        "Not implemented. Listed so that nobody mistakes them for features.",
        "",
    ]
    titles = {g["id"]: g["title"] for g in data["groups"]}
    for cap in planned:
        lines.append(f"- **{cap['title']}** ({titles[cap['group']]}): {cap['summary']}")
    lines.append("")
    return "\n".join(lines)


def render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def stale_outputs(data: dict[str, Any]) -> list[str]:
    """The generated files that do not match `data` (repository-relative paths)."""
    outputs = {MARKDOWN: render_markdown(data), JSON_OUT: render_json(data)}
    return [
        str(path.relative_to(ROOT))
        for path, text in outputs.items()
        if not path.exists() or path.read_text() != text
    ]


def main(argv: list[str]) -> int:
    jobs = int(os.environ.get("MINERVA_CAPABILITIES_JOBS", "1"))
    data = build(jobs)
    if "--check" in argv:
        stale = stale_outputs(data)
        if stale:
            print(
                "out of date: " + ", ".join(stale) + "\nrun: uv run python scripts/capabilities.py",
                file=sys.stderr,
            )
            return 1
        print("capabilities are up to date")
        return 0
    for path, text in {MARKDOWN: render_markdown(data), JSON_OUT: render_json(data)}.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
