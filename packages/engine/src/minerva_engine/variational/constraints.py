"""Constraints by Lagrange multipliers: the augmented integrand `L + Σ λ_k G_k + Σ λ_j(t) g_j`.

The user's constraints are only *read* here. Minerva forms the augmented integrand, hands it to the
ordinary machinery (so every numerical leg runs on the augmented action), and states what the multiplier
rule does and does not give: stationarity of the augmented functional is a NECESSARY condition under a
normality condition that is never checked, and the multipliers are never solved for.

* `integral_constraints`: `∫ G dt = value` with a constant multiplier `λ` (a real parameter symbol).
* `pointwise_constraints`: holonomic `g(x_i, t) = 0` with a multiplier function `λ(t)`, which becomes one
  more unknown function of the augmented functional (its Euler-Lagrange equation is `g = 0`).
"""

from __future__ import annotations

import re

from ..build import RESERVED_NAMES
from ..models import SYMBOL_NAME_MAX, Limits
from .models import (
    ConstraintEcho,
    ConstraintsReport,
    FunctionalInput,
    IntegralConstraint,
    PointwiseConstraint,
    VariationInput,
)
from .reasons import ParseReason, UnsupportedReason
from .setup import _IMPLIES_REAL, Problem, read_problem

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
GREEK = frozenset(
    [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "rho",
        "sigma",
        "tau",
        "phi",
        "chi",
        "psi",
        "omega",
    ]
)
ACTIONS = frozenset({"analyze", "first", "second", "first_integrals"})

NECESSARY = (
    "Stationarity of the augmented functional is a necessary condition (the Euler-Lagrange "
    "multiplier rule), valid when the extremal is not itself an extremal of a constraint functional "
    "(normality). Normality is not checked here, and nothing says the condition is sufficient."
)


def _token(name: str, fmt: str) -> str:
    """How the multiplier is written in the augmented integrand (and in LaTeX on the card)."""
    base, _, sub = name.partition("_")
    if fmt == "text":
        return name
    if base in GREEK:
        head = rf"\{base}"
    elif len(base) == 1:
        head = base
    else:
        raise ParseReason(
            "multiplier_name_unreadable",
            f"in LaTeX a multiplier is a Greek name (lambda, mu...) or one letter, optionally with a "
            f"subscript; {name!r} is neither. Rename it, or use format 'text'.",
        )
    return rf"{head}_{{{sub}}}" if sub else head


def _split_equation(source: str) -> str:
    """`g` or `lhs = rhs` (read as lhs - rhs): the expression whose zero set is the constraint."""
    if source.count("=") > 1 or "<" in source or ">" in source:
        raise UnsupportedReason(
            "constraint_not_an_equation",
            "a pointwise constraint is one equation g = 0 (no inequalities, no chains)",
        )
    if "=" in source:
        lhs, rhs = (part.strip() for part in source.split("="))
        if not lhs or not rhs:
            raise ParseReason("constraint_unreadable", "an equation needs both sides")
        return f"({lhs}) - ({rhs})"
    return source


def _base(data: VariationInput) -> FunctionalInput:
    fields = FunctionalInput.model_fields
    return FunctionalInput.model_construct(**{k: getattr(data, k) for k in fields})


def augment(
    data: VariationInput, limits: Limits
) -> tuple[VariationInput, ConstraintsReport | None, list[Problem]]:
    """The augmented input, the constraints report (augmented LaTeX still to fill) and the sub-problems."""
    if not data.integral_constraints and not data.pointwise_constraints:
        return data, None, []
    if data.action not in ACTIONS:
        raise UnsupportedReason(
            "constraints_unsupported_for_action",
            "constraints are available for the actions analyze, first, second and first_integrals; "
            "the numerical actions would need values for the multipliers, which only the user may give",
        )
    if data.action == "second" and data.pointwise_constraints:
        raise UnsupportedReason(
            "second_variation_with_pointwise_constraints",
            "the second variation under holonomic constraints needs the form restricted to the "
            "tangent space of the constraint surface (a bordered form), which is not computed",
        )
    base_problem = read_problem(_base(data), limits)
    fmt = data.format
    taken: set[str] = (
        {*data.functions, data.variable, *(d.name for d in data.given_functions)}
        | {s.name for s in base_problem.parameters}
        | {s.name for s in base_problem.lagrangian.free_symbols}
    )
    subs: list[Problem] = [base_problem]
    echoes: list[ConstraintEcho] = []
    statements = [NECESSARY]
    integrand = rf"\left({data.integrand}\right)" if fmt == "latex" else f"({data.integrand})"
    assumptions = {k: list(v) for k, v in data.assumptions.items()}
    functions = list(data.functions)
    equations: list[str] = []

    def claim(name: str) -> str:
        if (
            not _NAME.match(name)
            or name in RESERVED_NAMES
            or name in ("a", "b")
            or len(name) > SYMBOL_NAME_MAX
        ):
            raise ParseReason(
                "multiplier_name_invalid", f"{name!r} cannot be used as a multiplier name"
            )
        return _token(name, fmt)

    # Read every expression first: a multiplier may not clash with any symbol of any of them.
    parsed: list[tuple[str, Problem, str]] = []  # (kind, problem, source)
    for ic in data.integral_constraints:
        sub = read_problem(_base(data).model_copy(update={"integrand": ic.integrand}), limits)
        parsed.append(("integral", sub, ic.integrand))
        taken |= {s.name for s in sub.lagrangian.free_symbols}
    for pc in data.pointwise_constraints:
        source = _split_equation(pc.expression)
        sub = read_problem(_base(data).model_copy(update={"integrand": source}), limits)
        jets = sub.jets
        if any(jets.order_in(sub.lagrangian, i) > 0 for i in range(jets.count)):
            raise UnsupportedReason(
                "nonholonomic_constraint_unsupported",
                "the constraint contains a derivative of an unknown function (nonholonomic); only "
                "holonomic constraints g(x, t) = 0 are supported",
            )
        if not any(jets.order_in(sub.lagrangian, i) == 0 for i in range(jets.count)):
            raise UnsupportedReason(
                "constraint_without_unknown_function",
                "a pointwise constraint must involve at least one unknown function",
            )
        parsed.append(("pointwise", sub, source))
        taken |= {s.name for s in sub.lagrangian.free_symbols}

    multipliers = [c.multiplier for c in data.integral_constraints] + [
        c.multiplier for c in data.pointwise_constraints
    ]
    if len(set(multipliers)) != len(multipliers):
        raise ParseReason("multiplier_name_clash", "two constraints use the same multiplier name")
    for name in multipliers:
        if name in taken:
            raise ParseReason(
                "multiplier_name_clash",
                f"the multiplier {name!r} is already a function, the variable or a symbol of the "
                "integrand or of a constraint; choose another name",
            )

    specs: list[IntegralConstraint | PointwiseConstraint] = [
        *data.integral_constraints,
        *data.pointwise_constraints,
    ]
    for (kind, sub, source), spec in zip(parsed, specs, strict=True):
        name = spec.multiplier
        token = claim(name)
        if kind == "integral":
            items = assumptions.setdefault(name, [])
            if not set(items) & _IMPLIES_REAL:
                items.append("real")
            term = (
                rf"{token}\cdot\left({source}\right)" if fmt == "latex" else f"{token}*({source})"
            )
            statements.append(
                f"{name} is an unknown constant, to be determined together with the path from the "
                "value of its constraint; it was not solved for."
            )
            value = spec.value if isinstance(spec, IntegralConstraint) else None
            if value is not None:
                statements.append(
                    f"The prescribed value of the integral constraint ({value}) is recorded; it "
                    "is not used in any computation here."
                )
            echoes.append(
                ConstraintEcho(
                    kind="integral",
                    multiplier=name,
                    multiplier_latex=_token(name, "latex") if fmt == "text" else token,
                    expression_latex=sub.latex(sub.lagrangian),
                    value=value,
                    role="constant multiplier of the integral constraint",
                )
            )
        else:
            functions.append(name)
            call = f"{token}({data.variable})"
            term = rf"{call}\cdot\left({source}\right)" if fmt == "latex" else f"{call}*({source})"
            equations.append(sub.latex(sub.lagrangian) + " = 0")
            echoes.append(
                ConstraintEcho(
                    kind="pointwise",
                    multiplier=name,
                    multiplier_latex=_token(name, "latex") if fmt == "text" else token,
                    expression_latex=sub.latex(sub.lagrangian),
                    role="multiplier function: one more unknown whose Euler-Lagrange equation is the constraint",
                )
            )
        integrand += f" + {term}"
        subs.append(sub)
    if data.pointwise_constraints:
        statements.append(
            "A multiplier function is one more unknown of the augmented functional; its "
            "Euler-Lagrange equation is the constraint g = 0 itself. Regularity of the constraint "
            "(a nonvanishing gradient on the constraint surface) is not checked."
        )
    if data.action == "second":
        statements.append(
            "The second variation is that of the augmented functional; it describes perturbations "
            "that keep the integral constraints to first order, which is not enforced here."
        )
    augmented = data.model_copy(
        update={
            "integrand": integrand,
            "functions": functions,
            "assumptions": assumptions,
            "integral_constraints": [],
            "pointwise_constraints": [],
        }
    )
    report = ConstraintsReport(
        augmented_latex="",
        constraints=echoes,
        constraint_equations_latex=equations,
        statements=statements,
    )
    return augmented, report, subs
