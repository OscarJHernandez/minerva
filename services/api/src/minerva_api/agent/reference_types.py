"""Which `@eN` a tool argument can take: a relation (`y = x^2`) or an expression (`x^2`).

`refs.ResultStore.resolve` substitutes the exact LaTeX of a numbered equation into a tool argument. Before this
module it did not look at what the equation *was*: a relation passed as the whole argument of a tool that reads
an expression failed in the LaTeX parser with "unexpected '='", and an embedded one became `\\left(x = ...\\right)`.
Now each numbered formula has a kind (`equations.relation_kind`: a top-level `=`, no relation, or undecided) and
each (tool, formula field) says what it takes. A kind that the field provably cannot read is refused with a typed
diagnostic naming the equation; **nothing is ever rewritten or split**: which side of an equation to use is the
user's decision (or the model's, in a new call that writes the expression it means).

The table is closed and tested. A field is classified only where the tool's own parser was shown to refuse a
relation (`expression_only`) or to require one (`equation_required`); everything else stays `unclassified`, with
the reason, and gets no check (current behaviour). `test_reference_types.py` fails for a tool with a formula field
that is not in the table, and re-runs every classification against the real tool.
"""

from __future__ import annotations

from typing import Literal

from minerva_engine.notation.models import InputCode, InputDiagnostic

Policy = Literal["expression_only", "equation_required", "unclassified"]

# (tool, field) -> (policy, reason). A reason is mandatory for every entry (a test pins it).
FIELD_POLICY: dict[tuple[str, str], tuple[Policy, str]] = {
    # Expression only: the parser stops at `=` ("unexpected '='" or "takes an expression, not an equation").
    ("simplify", "latex"): ("expression_only", "the parser refuses a relation"),
    ("differentiate", "latex"): ("expression_only", "the parser refuses a relation"),
    ("series", "latex"): ("expression_only", "the parser refuses a relation"),
    ("integrate", "latex"): ("expression_only", "the parser refuses a relation"),
    ("distribution", "latex"): ("expression_only", "the parser refuses a relation"),
    ("time_derivative", "latex"): ("expression_only", "the parser refuses a relation"),
    ("find_identities", "latex"): ("expression_only", "the parser refuses a relation"),
    ("sums", "latex"): ("expression_only", "the parser refuses a relation"),
    ("expectation", "latex"): ("expression_only", "the parser refuses a relation"),
    ("creative_telescoping", "latex"): ("expression_only", "the parser refuses a relation"),
    ("approximation", "latex"): ("expression_only", "the parser refuses a relation"),
    ("evaluate_numeric", "latex"): ("expression_only", "the parser refuses a relation"),
    ("complex_plane", "expression"): ("expression_only", "the parser refuses a relation"),
    ("substitute", "latex"): (
        "expression_only",
        "this operation takes an expression, not an equation",
    ),
    ("rewrite_part", "latex"): (
        "expression_only",
        "this operation takes an expression, not an equation",
    ),
    ("variation", "integrand"): ("expression_only", "the integrand parser refuses a relation"),
    # These Lagrangian readers do not read off a leading `L =` (unlike `analyze_lagrangian`): any `=` is refused
    # with "Send only the Lagrangian as an expression, not an equation".
    ("field_quantization", "lagrangian"): (
        "expression_only",
        "the finite-mode Lagrangian is parsed as one quadratic expression",
    ),
    ("time_derivative", "lagrangian"): ("expression_only", "refuses an equation, `L = ...` too"),
    ("expand_motion", "lagrangian"): ("expression_only", "refuses an equation, `L = ...` too"),
    ("perturbation_series", "lagrangian"): (
        "expression_only",
        "refuses an equation, `L = ...` too",
    ),
    ("check_trajectory", "lagrangian"): ("expression_only", "refuses an equation, `L = ...` too"),
    ("check_trajectory", "hamiltonian"): ("expression_only", "refuses an equation, `H = ...` too"),
    ("perturbation_solve", "lagrangian"): ("expression_only", "refuses an equation, `L = ...` too"),
    ("integrate_motion", "lagrangian"): ("expression_only", "refuses an equation, `L = ...` too"),
    # The tensor text is read by `ast.parse(mode="eval")`, which has no assignment: any `=` is a syntax error.
    ("tensor_canonicalize", "expression"): (
        "expression_only",
        "the text is parsed as one Python expression, so an `=` is a syntax error",
    ),
    # Equation required: the tool reads `left = right` and refuses a bare expression.
    ("solve_polynomial", "equation"): ("equation_required", "needs `left = right`"),
    ("isolate_variable", "equation"): ("equation_required", "needs `left = right`"),
    ("limit", "latex"): ("expression_only", "the parser refuses a relation"),
    ("integral_transform", "latex"): (
        "expression_only",
        "the function is parsed as an expression; an `=` is a parse error",
    ),
    ("galois_group", "latex"): (
        "unclassified",
        "reads a polynomial or an equation `p = q` (as p - q): both kinds are accepted, so nothing is refused",
    ),
    ("minimal_polynomial", "latex"): (
        "expression_only",
        "the number is parsed as an expression; an `=` is a parse error",
    ),
    ("check_identity", "latex"): ("equation_required", "needs one equation with a single `=`"),
    # An inequality has no kind (`relation_kind` is None for another relation sign): never refused. An equation
    # sent here is refused by the engine as "not an inequality", never rewritten.
    ("check_inequality", "latex"): (
        "unclassified",
        "reads an inequality, a relation that has no kind here; an equation is refused by the engine itself",
    ),
    ("hamiltonian_mechanics", "hamiltonian"): (
        "unclassified",
        "H is read as an expression and an `=` is refused by the engine (reject_equation); the other actions take it as a premise",
    ),
    ("hamiltonian_mechanics", "lagrangian"): (
        "unclassified",
        "L is read as an expression and an `=` is refused by the engine (reject_equation)",
    ),
    ("quantum_operators", "expression"): (
        "unclassified",
        "an operator polynomial in a closed notation; an `=` is refused by the quantum reader, not by a kind",
    ),
    ("dirac_algebra", "expression"): (
        "unclassified",
        "a gamma-matrix string in the closed Dirac notation; an `=` is refused by that reader, not by a kind",
    ),
    ("wkb", "potential"): (
        "unclassified",
        "a potential V(x) in the tool's own reader; an `=` is refused by that reader, not by a kind",
    ),
    ("check_units", "equation"): ("equation_required", "needs an equation with an `=` sign"),
    ("pde", "equation"): (
        "unclassified",
        "a name from a closed list (heat, wave, laplace), not a formula: an `@eN` of either kind is refused by the schema",
    ),
    ("solve_recurrence", "equation"): (
        "equation_required",
        "the recurrence is read as `left = right`",
    ),
    # Not classified: no check. The reason says what was not established.
    ("matrix_calculus", "latex"): (
        "unclassified",
        "other actions read a matrix equation (Sylvester, evolution); not every action refuses one",
    ),
    ("vector_calculus", "expression"): (
        "unclassified",
        "the derive, apply and substitute actions read field equations in this argument",
    ),
    **{
        (tool, name): (
            "unclassified",
            "a leading `L =` or `H =` is read off, so a relation of that form is accepted",
        )
        for tool, name in (
            ("analyze_lagrangian", "lagrangian"),
            ("routh_reduce", "lagrangian"),
            ("find_conserved_quantities", "lagrangian"),
            ("find_conserved_quantities", "hamiltonian"),
            ("search_invariants", "lagrangian"),
        )
    },
}


def policy_of(tool: str, field: str) -> Policy | None:
    """What a tool's formula field takes; None for a field this table does not know."""
    entry = FIELD_POLICY.get((tool, field))
    return entry[0] if entry else None


def refusal_diagnostic(
    tool: str, field: str, number: int, kind: Literal["equation", "expression"]
) -> tuple[InputDiagnostic, str] | None:
    """The typed refusal for `@e<number>` of this kind in this field, or None when the field accepts it.

    The diagnostic holds the reference (`@e7`), never the formula; the message is fixed text plus the equation
    number and the names of the tool and the field.
    """
    policy = policy_of(tool, field)
    if policy == "expression_only" and kind == "equation":
        code = InputCode.EQUATION_REFERENCE_NOT_EXPRESSION
        message = (
            f"equation ({number}) is a relation (it has an `=` sign), and `{tool}` reads an expression in "
            f"`{field}`. Nothing was changed. Choose which side of the equation you mean, or ask the user, and "
            "send that expression itself."
        )
        suggestions = ["send the one side of the equation you mean as the expression"]
    elif policy == "equation_required" and kind == "expression":
        code = InputCode.EXPRESSION_REFERENCE_NOT_EQUATION
        message = (
            f"equation ({number}) is an expression (it has no `=` sign), and `{tool}` needs an equation in "
            f"`{field}`. Nothing was changed. State the equation you mean, for example `left = right`."
        )
        suggestions = ["send an equation `left = right`"]
    else:
        return None
    diagnostic = InputDiagnostic(
        code=code, field=field, symbols=[f"@e{number}"], suggestions=suggestions, recoverable=False
    )
    return diagnostic, message
