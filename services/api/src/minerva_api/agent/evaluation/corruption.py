"""Corruption test: every known model mistake, applied to every reference call, must be harmless.

The benchmark has about 130 reference calls, each checked against the engine (`reference.check_reference`).
This module takes each one, applies one *corruption* (a mistake models are known to make: a velocity written
`xdot`, a formula wrapped in `$`, markdown-escaped operators, `L =` in front...), runs it through the same
pipeline a model's call takes (`prepare_arguments`, then `execute`), and compares it with the clean call.
Each corrupted call must end in exactly one of:

``same``                      the result is the clean call's result (after cleaning, or after the engine read
                              the spelling);
``diagnosed``                 a failure that carries a typed reason (an `InputCode` or schema field), which is
                              what lets code, not another model call, decide what happens next;

and anything else is a defect:

``different_verified_result`` a verified result that differs from the clean one: a normalisation changed the
                              mathematics (must be zero, always, and is reported first);
``untyped_failure``           a failure with no typed reason: the model gets only prose.

The operators are the inverses of the normalisations (`notation.transport.DAMAGE` and the derivative
spellings), so the two lists cannot drift apart. A corruption whose arguments are *identical* to the clean
call's after cleaning needs no engine run (the same function of the same arguments): it is counted as
``same_after_cleaning``; `full=True` runs them all anyway. A recovery rate is a measurement, never a
verification: the clean reference calls are the benchmark's ground truth, and nothing here relaxes a check.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from minerva_engine.notation.models import Normalization
from minerva_engine.notation.names import spell_as_command
from minerva_engine.notation.transport import DAMAGE, control_escapes

from ..arguments import repair_arguments
from ..mathinput import (
    CLEANED_FIELDS_OF,
    MATH_FIELDS,
    MATH_LIST_FIELDS,
    _syntax,
    map_names,
    prepare_arguments,
)
from ..tools import ToolContext, ToolOutput, execute
from .cases import load_suite

Arguments = dict[str, Any]
Operator = Callable[[str, Arguments], Arguments | None]

# Tools that declare dependents (coordinates): only there is `xdot` the velocity of `x`.
DEPENDENT_TOOLS = frozenset(
    {
        "analyze_lagrangian",
        "routh_reduce",
        "search_invariants",
        "time_derivative",
        "expand_motion",
        "perturbation_solve",
        "perturbation_series",
        "check_trajectory",
        "integrate_motion",
        "find_conserved_quantities",
    }
)
# Tools with no reference call, and why. A registered tool that is neither covered nor listed fails a test.
EXEMPT: dict[str, str] = {
    "geometry": "its inputs are nested grids, not a formula string; corrupted by tests of its own parser",
    "effective_potential": "its inputs are a metric grid and role names, not a formula string; the metric cells go through the geometry parser, corrupted by tests of its own",
    "hypothesis_test": "finite numeric samples or counts only; schema and negative cases tested in test_hypothesis_api.py",
    "logistic_regression": "explicit grid of exact numeric entries and binary data; the engine refuses damaged entries (test_logistic_regression.py)",
    "optimisation": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_optimisation.py); no expression fields",
    "information_theory": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_information.py); no expression fields",
    "bayesian_computation": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_bayes_computation.py); no expression fields",
    "time_series": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_time_series.py); no expression fields",
    "causal_inference": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_causal.py); no expression fields",
    "ranking": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_ranking.py); no expression fields",
    "classifier": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_classifiers.py); no expression fields",
    "tree_ensemble": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_trees.py); no expression fields",
    "neural_network": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_neural.py); no expression fields",
    "transformer": "exact numbers in lists and grids and named conventions; a damaged entry is refused as parse_error by the engine (test_transformer.py); no expression fields",
    "linear_algebra": "nested grids of exact numbers, refused as parse_error for a damaged entry (test_linear_algebra.py); no expression fields",
    "linear_gaussian": "nested grids of exact numbers, read as integers, decimals or fractions and refused as parse_error for a damaged entry (test_linear_gaussian.py)",
    "random_variable_transform": "densities and transforms are text-syntax entries with numeric constants; damaged ones are refused by the engine (test_random_variable_transform.py)",
    "markov_chain": "state names and a grid of exact numbers or declared-parameter formulas read by the engine's own reader, refused with a typed status when damaged (test_markov.py); no formula string for the corruption suite",
    "quantum_perturbation": "plain-text entries of its own closed grammar and declared scalars; wrong twins and refusals are in test_quantum_perturbation.py, and it has no LaTeX formula field for the corruption suite",
    "hamiltonian_mechanics": "five actions over user-named coordinates, momenta and formulas with no benchmark reference call yet; damaged input is refused with a typed parse_error or checked against its own finite-difference route (test_hamiltonian.py)",
    "convert_units": "unit texts of a closed table and exact decimal numbers; refusals and wrong twins are in test_unit_conversion.py, and it has no LaTeX formula field for the corruption suite",
    "check_formula": "composes check_units and the verified limit tool, whose inputs the corruption suite already covers; its own refusals and wrong twins are in test_formula_check.py",
    "four_vectors": "exact numbers and mass symbols of its own closed grammar; refusals and wrong twins are in test_four_vectors.py, and it has no LaTeX formula field for the corruption suite",
    "quantum_operators": "operator notation of its own closed grammar (x, p, a, J, sigma) and exact spins; refusals and wrong twins are in test_quantum.py, and it has no LaTeX formula field for the corruption suite",
    "dirac_algebra": "Dirac strings, momenta and conventions in the tool's own closed notation with typed enumerations; damaged input is refused with a typed diagnostic (gamma_notation_unread, convention_missing, index_position) and no benchmark reference call exists yet",
    "wkb": "potential V(x) in the strict text or LaTeX reader and typed numbers; damaged input is refused with a typed parse_error and every verdict has a wrong twin in packages/engine/tests/test_wkb.py",
    "nuclear_forces": "operators in the tool's own closed sigma/tau grammar with declared vectors, partial-wave names and enumerated orders; damaged input is refused with a typed parse_error (syntax, undeclared_symbol, missing_argument) and every result has a wrong twin in test_nuclear_forces.py; the registry checks the one-pion action",
    "feynman_diagrams": "interaction terms in the tool's own closed LaTeX grammar with declared names; damaged input is refused with a typed parse_error and every diagram has a wrong twin in test_feynman_diagrams.py; no benchmark reference call yet",
    "perturbation_series": "equations of motion go through the strict reader of the ODE tools (corrupted by their own reference calls) and are only cleaned as text here; typed refusals and wrong twins are in test_perturbation_series.py and no benchmark reference call exists yet",
    "check_trajectory": "the system goes through the strict readers of the Lagrangian tools (corrupted by their own reference calls) and the paths, held in objects, are cleaned like those of variation; typed refusals and wrong twins are in packages/engine/tests/test_check_trajectory.py and no benchmark reference call exists yet",
    "spin_multiplets": "spins are half-integers from a closed grammar with typed refusals; wrong twins are in test_spin_multiplets.py and no benchmark reference call exists yet",
    "finite_probability": "exact numbers and a closed event grammar with typed refusals; wrong twins are in test_finite_probability.py and no benchmark reference call exists yet",
    "solve_conditions": "no benchmark case yet; its equations are LaTeX read through the same list cleaning and strict parsers as other tools, wrong twins are in test_solve_conditions.py",
    "lie_algebra": "algebra and irrep names of the tool's own closed grammar with typed refusals; wrong twins are in test_lie_algebra.py and no benchmark reference call exists yet",
    "lda_collapsed": "finite corpus of integer token IDs and exact rational priors, with structural and range refusals covered by test_lda.py; no expression fields for the formula corruption suite",
    "pde": "coefficients, sizes and data are short formulas of the user's own problem, read by the engine's strict parser (a damaged one is a typed parse_error or coefficient refusal, test_pde_tool.py); no benchmark reference call yet",
    "green_function": "coefficients, ends and conditions are short formulas of the user's own operator, read by the engine's strict parser (a damaged one is a typed parse_error, test_green_function_tool.py); no benchmark reference call yet",
    "multivariate_normal": "its inputs are short text-syntax entries in lists and a grid (mean, covariance, map), which prepare_arguments does not clean; a damaged entry is refused by the engine's own text parser with a typed parse_error (test_mvn.py), never read as another number",
    "complex_plane": "no benchmark case yet; its formula field `expression` goes through the same transport cleaning and parser as `plot`, and the contour, window and point are typed numbers read by the engine's strict reader, refused with a typed reason (`contour_invalid`, `window_invalid`, `point_invalid`) when damaged, never read as another contour (packages/engine/tests/test_complex_plane.py)",
    "load_tools": "takes group names, no mathematics",
    "classic_problem": "takes a problem id and a closed action, no formula; what it discloses is gated by the server from the user's own messages (test_scope.py)",
    "integral_transform": "no benchmark case yet; its function field `latex` goes through the same cleaning and LaTeX parser as `limit`, and its order, terminal and kind are the user's numbers and closed names, refused with a typed reason when missing or unreadable (test_integral_transform_tool.py); `candidate` and `second` are read by the engine's own strict parser and a damaged one is refused as `candidate_unreadable`, never read as another formula",
    "curve_motion": "no benchmark case yet; its inputs are a coordinate list, a curve mapping, a metric grid and entries in text or LaTeX that the engine's own strict parser reads, and a damaged entry is refused with a typed reason (`unreadable_input`, `curve_incomplete`), never read as another curve (test_curve_motion_tool.py)",
    "solve_recurrence": "no benchmark case yet; its equation field is LaTeX read through the same transport cleaning and Builder as `isolate_variable`, and its conditions are refused with a typed code when unreadable",
    "search_invariants": "no benchmark case yet; shares the Lagrangian reader with analyze_lagrangian",
    "sums": "no benchmark case yet; shares the parser with expectation",
    "evaluate_numeric": "no benchmark case yet; its one formula field `latex` goes through the same cleaning and LaTeX parser as `simplify`, and every number is read by the engine's strict reader, which refuses anything but an integer, a decimal, a fraction or an exact product of those with the typed reason `invalid_number` (test_numeric.py, test_everyday_notation.py), never as another number",
}

_VELOCITY = re.compile(r"\b([A-Za-z][A-Za-z0-9]*)_dot\b")
_LATEX_DOT = re.compile(r"\\dot\{([A-Za-z]+)\}")


def _map_fields(
    arguments: Arguments, change: Callable[[str, str], str | None], tool: str = ""
) -> Arguments | None:
    """A copy of `arguments` with `change(field, text)` applied to each mathematical string; None if no field
    changed (the corruption does not apply to this call)."""
    out = copy.deepcopy(arguments)
    changed = False
    for key in (*MATH_FIELDS, *CLEANED_FIELDS_OF.get(tool, ())):
        if isinstance(out.get(key), str):
            new = change(key, out[key])
            if new is not None and new != out[key]:
                out[key], changed = new, True
    for key in MATH_LIST_FIELDS:
        if isinstance(out.get(key), list) and all(isinstance(v, str) for v in out[key]):
            items = [change(key, v) or v for v in out[key]]
            if items != out[key]:
                out[key], changed = items, True
    return out if changed else None


def _damage(name: str) -> Operator:
    def apply(tool: str, arguments: Arguments) -> Arguments | None:
        function = DAMAGE[name]
        return _map_fields(arguments, lambda _key, text: function(text), tool)

    return apply


def _brace_exponents(text: str) -> str:
    """`x^2` -> `x^{2}`, `x^(a+1)` -> `x^{a+1}`, `x^-1` -> `x^{-1}` (the LaTeX habit in a text formula)."""
    out: list[str] = []
    i = 0
    while i < len(text):
        c = text[i]
        if c == "^" and text[i + 1 : i + 2] == "(":
            depth, j = 0, i + 1
            while j < len(text):
                depth += {"(": 1, ")": -1}.get(text[j], 0)
                if depth == 0:
                    break
                j += 1
            if depth == 0:
                out.append("^{" + _brace_exponents(text[i + 2 : j]) + "}")
                i = j + 1
                continue
        match = re.compile(r"\^(-?\d+)(?!\d|\.)").match(text, i)
        if match:
            out.append("^{" + match.group(1) + "}")
            i = match.end()
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _braced_exponent(tool: str, arguments: Arguments) -> Arguments | None:
    """Braces round an exponent, only in a field read as text syntax (in LaTeX they are the syntax itself).
    The inverse of `notation.transport.read_braced_exponents`, which `mathinput` applies to text fields."""
    out = copy.deepcopy(arguments)
    changed = False
    for key in MATH_FIELDS:
        value = out.get(key)
        if (
            isinstance(value, str)
            and "\\" not in value
            and _syntax(tool, arguments, value) == "text"
        ):
            new = _brace_exponents(value)
            if new != value:
                out[key], changed = new, True
    return out if changed else None


def _latex_greek_names(tool: str, arguments: Arguments) -> Arguments | None:
    """A Greek declared name written as the LaTeX command (`nu` -> `\\nu`, `theta_1` -> `\\theta_{1}`) in a field
    that holds a bare name. The inverse of `names.read_command_name`, which `mathinput` applies to those fields."""
    out, changes = map_names(arguments, spell_as_command)
    return out if changes else None


def _control_escape_names(tool: str, arguments: Arguments) -> Arguments | None:
    """A Greek declared name written as the LaTeX command with one backslash in JSON (`theta` -> TAB + `heta`).
    The inverse of the control-character restoration `mathinput` applies before `names.read_command_name`."""
    out, changes = map_names(
        arguments, lambda name: control_escapes(spell_as_command(name) or name)
    )
    return out if changes else None


def _transpose_notation(tool: str, arguments: Arguments) -> Arguments | None:
    """`transpose(m)` written `m^T`, `transpose(x - m)` written `(x - m)^T` in a gradient or identity
    expression. The inverse of `matrix.transpose_notation.read_transpose`, which those actions apply."""
    if tool != "matrix_calculus" or arguments.get("action") not in {
        "gradient",
        "jacobian",
        "hessian",
        "identity",
    }:
        return None

    def spell(text: str) -> str:
        found = re.compile(r"transpose\(").search(text)
        if found is None:
            return text
        depth, j = 0, found.end() - 1
        while j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        if depth != 0:
            return text
        inner = spell(text[found.end() : j])
        operand = inner if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", inner) else f"({inner})"
        return text[: found.start()] + operand + "^T" + spell(text[j + 1 :])

    return _map_fields(arguments, lambda key, text: spell(text) if key == "latex" else None)


_MATRIX_PLAIN_ACTIONS = {"gradient", "jacobian", "hessian", "identity"}
_NAME_RE = r"[A-Za-z][A-Za-z0-9_]*"


def _matrix_plain_field(arguments: Arguments, change: Callable[[str], str]) -> Arguments | None:
    return _map_fields(arguments, lambda key, text: change(text) if key == "latex" else None)


def _as_latex(text: str) -> str:
    """The plain-text matrix syntax written as a model writes LaTeX: `inv(X)` as `X^{-1}`, `transpose(X)` as
    `X^\\top`, `tr(` as `\\operatorname{tr}(`, `logdet(X)` as `\\log\\det X`, `det(` as `\\det(`, and two factors
    side by side. The inverse of `matrix.input_reading.read_latex`."""
    out = re.sub(rf"(?<![A-Za-z0-9_])inv\(\s*({_NAME_RE})\s*\)", r"\1^{-1}", text)
    out = re.sub(rf"(?<![A-Za-z0-9_])transpose\(\s*({_NAME_RE})\s*\)", r"\1^\\top", out)
    out = re.sub(rf"(?<![A-Za-z0-9_])logdet\(\s*({_NAME_RE})\s*\)", r"\\log\\det \1", out)
    out = re.sub(r"(?<![A-Za-z0-9_\\])tr\(", r"\\operatorname{tr}(", out)
    out = re.sub(r"(?<![A-Za-z0-9_\\])det\(", r"\\det(", out)
    return re.sub(
        rf"((?<![A-Za-z0-9_]){_NAME_RE}(?:\^\{{-1\}}|\^\\top)?|\))\*(?=[A-Za-z(])", r"\1 ", out
    )


def _matrix_latex(tool: str, arguments: Arguments) -> Arguments | None:
    """A gradient or identity expression written in LaTeX for the declared names. The inverse of
    `matrix.input_reading.read_latex`: the result must be the clean call's, or a typed refusal."""
    if tool != "matrix_calculus" or arguments.get("action") not in _MATRIX_PLAIN_ACTIONS:
        return None
    return _matrix_plain_field(arguments, _as_latex)


def _transpose_attribute(tool: str, arguments: Arguments) -> Arguments | None:
    """`transpose(x)` written `x.T` (the numpy spelling). The inverse of the `.T` rule of `read_transpose`."""
    if tool != "matrix_calculus" or arguments.get("action") not in _MATRIX_PLAIN_ACTIONS:
        return None

    def spell(text: str) -> str:
        found = re.compile(r"transpose\(").search(text)
        if found is None:
            return text
        depth, j = 0, found.end() - 1
        while j < len(text):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            if depth == 0:
                break
            j += 1
        if depth != 0:
            return text
        inner = spell(text[found.end() : j])
        operand = inner if re.fullmatch(_NAME_RE, inner) else f"({inner})"
        return text[: found.start()] + operand + ".T" + spell(text[j + 1 :])

    return _matrix_plain_field(arguments, spell)


def _identity_symbol(tool: str, arguments: Arguments) -> Arguments | None:
    """`eye(3)` written `I`. The inverse of `matrix.input_reading.read_identity_symbol`: read back as `eye(n)`
    only when one declared square size fits, a typed refusal listing the sizes otherwise, never a guess."""
    if tool != "matrix_calculus" or arguments.get("action") not in _MATRIX_PLAIN_ACTIONS:
        return None
    return _matrix_plain_field(arguments, lambda text: re.sub(r"\beye\(\s*\d+\s*\)", "I", text))


def _assignment(tool: str, arguments: Arguments) -> Arguments | None:
    letters = {"lagrangian": "L", "hamiltonian": "H"}
    return _map_fields(
        arguments, lambda key, text: f"{letters[key]} = {text}" if key in letters else None
    )


def _velocity(rewrite: Callable[[re.Match[str]], str]) -> Operator:
    def apply(tool: str, arguments: Arguments) -> Arguments | None:
        if tool not in DEPENDENT_TOOLS or arguments.get("format") == "latex":
            return None
        return _map_fields(arguments, lambda _key, text: _VELOCITY.sub(rewrite, text))

    return apply


def _latex_dot_as_letters(tool: str, arguments: Arguments) -> Arguments | None:
    """`\\dot{x}` -> `xdot` in a LaTeX field: a product of letters there, which must be refused, not read."""
    if tool not in DEPENDENT_TOOLS:
        return None

    def spell(text: str) -> str | None:
        if "\\" not in text:
            return None

        def replace(match: re.Match[str]) -> str:
            glued = match.start() > 0 and text[match.start() - 1].isalpha()
            return (" " if glued else "") + f"{match.group(1)}dot"

        return _LATEX_DOT.sub(replace, text)

    return _map_fields(arguments, lambda _key, text: spell(text))


def _shaped(
    tool: str, arguments: Arguments, change: Callable[[str, Any, Any], Any]
) -> Arguments | None:
    """Apply `change(field, annotation, value)` to each argument of a known tool; None if nothing changed."""
    from ..tools import TOOLS

    known = TOOLS.get(tool)
    if known is None:
        return None
    out = copy.deepcopy(arguments)
    changed = False
    for key, value in arguments.items():
        info = known.args_model.model_fields.get(key)
        if info is None:
            continue
        new = change(key, info.annotation, value)
        if new is not None:
            out[key], changed = new, True
    return out if changed else None


def _list_as_string(tool: str, arguments: Arguments) -> Arguments | None:
    def change(key: str, annotation: Any, value: Any) -> Any:
        names = isinstance(value, list) and value and all(isinstance(v, str) for v in value)
        if (
            names
            and key not in MATH_LIST_FIELDS
            and all(re.fullmatch(r"[A-Za-z]\w*", v) for v in value)
        ):
            return ", ".join(value)
        return None

    return _shaped(tool, arguments, change)


def _json_as_string(tool: str, arguments: Arguments) -> Arguments | None:
    def change(key: str, annotation: Any, value: Any) -> Any:
        if isinstance(value, dict | list) and value and key not in MATH_LIST_FIELDS:
            return json.dumps(value)
        return None

    return _shaped(tool, arguments, change)


def _number_as_string(tool: str, arguments: Arguments) -> Arguments | None:
    def change(key: str, annotation: Any, value: Any) -> Any:
        if (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and annotation in (int, float)
        ):
            return str(value)
        return None

    return _shaped(tool, arguments, change)


def _kind_wrapped(tool: str, arguments: Arguments) -> Arguments | None:
    """`{"kind": "levels", ...}` sent as `{"levels": {...}}`: the member nested under its own tag."""

    def change(key: str, annotation: Any, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("kind"), str) and len(value) > 1:
            inner = {k: v for k, v in value.items() if k != "kind"}
            return {value["kind"]: inner}
        return None

    return _shaped(tool, arguments, change)


def _matrices_with_entries(
    arguments: Arguments, change: Callable[[dict[str, Any]], dict[str, Any]]
) -> Arguments | None:
    """Apply `change` to each declared matrix that has explicit entries; None if there is no such matrix."""
    items = arguments.get("matrices")
    if not isinstance(items, list):
        return None
    new = [
        change(copy.deepcopy(m))
        if isinstance(m, dict) and isinstance(m.get("entries"), list)
        else m
        for m in items
    ]
    if new == items:
        return None
    return {**arguments, "matrices": new}


def _flat_entries(tool: str, arguments: Arguments) -> Arguments | None:
    """Entries sent as one flat row-major list (a size is kept when given, as a model sends it)."""

    def flatten(matrix: dict[str, Any]) -> dict[str, Any]:
        rows = matrix["entries"]
        if rows and all(isinstance(r, list) for r in rows):
            matrix["entries"] = [e for r in rows for e in r]
        return matrix

    return _matrices_with_entries(arguments, flatten)


def _redundant_size(tool: str, arguments: Arguments) -> Arguments | None:
    """A size (`rows`, `cols`) written next to entries that already have that shape."""

    def add(matrix: dict[str, Any]) -> dict[str, Any]:
        rows = matrix["entries"]
        if rows and all(isinstance(r, list) and r for r in rows):
            matrix["rows"], matrix["cols"] = len(rows), len(rows[0])
        return matrix

    return _matrices_with_entries(arguments, add)


def _formula_alias(tool: str, arguments: Arguments) -> Arguments | None:
    from ..tools import TOOLS

    known = TOOLS.get(tool)
    if known is None:
        return None
    formula = [f for f in known.args_model.model_fields if f in MATH_FIELDS]
    if (
        len(formula) != 1
        or formula[0] not in arguments
        or "expression" in known.args_model.model_fields
    ):
        return None
    out = dict(arguments)
    out["expression"] = out.pop(formula[0])
    return out


OPERATORS: dict[str, Operator] = {
    **{f"transport:{name}": _damage(name) for name in sorted(DAMAGE)},
    "syntax:braced_exponent": _braced_exponent,
    "syntax:transpose_notation": _transpose_notation,
    "syntax:matrix_latex": _matrix_latex,
    "syntax:transpose_attribute": _transpose_attribute,
    "syntax:identity_symbol": _identity_symbol,
    "names:latex_greek": _latex_greek_names,
    "names:control_escape": _control_escape_names,
    "shape:assignment_prefix": _assignment,
    "shape:list_as_string": _list_as_string,
    "shape:json_as_string": _json_as_string,
    "shape:number_as_string": _number_as_string,
    "shape:formula_alias": _formula_alias,
    "shape:kind_wrapped": _kind_wrapped,
    "shape:flat_entries": _flat_entries,
    "shape:redundant_size": _redundant_size,
    "derivative:joined": _velocity(lambda m: f"{m.group(1)}dot"),
    "derivative:leibniz": _velocity(lambda m: f"d{m.group(1)}_dt"),
    "derivative:spaced": _velocity(lambda m: f"{m.group(1)} dot"),
    "derivative:upper": _velocity(lambda m: f"{m.group(1)}_DOT"),
    "derivative:latex_letter_run": _latex_dot_as_letters,
}

SAME = "same"
SAME_AFTER_CLEANING = "same_after_cleaning"
DIAGNOSED = "diagnosed"
DIFFERENT = "different_verified_result"
UNTYPED = "untyped_failure"
OUTCOMES = (DIFFERENT, UNTYPED, SAME, SAME_AFTER_CLEANING, DIAGNOSED)
DEFECTS = (DIFFERENT, UNTYPED)
# The clean reference call itself did not get an answer from the engine. Two calls that both ran out of time look
# alike, so without this a dead engine scores 100% recovered. No reference call ends this way on a working engine
# (honest refusals such as `unsupported` or `not_verified` do, and are compared as answers).
CLEAN_FAILED = "clean_call_failed"
NO_ANSWER = frozenset({"error", "resource_limit"})


@dataclass(frozen=True)
class Reference:
    case: str
    tool: str
    arguments: Arguments


def references() -> list[Reference]:
    """Every reference call of the benchmark that needs no earlier result."""
    out: list[Reference] = []
    for case in (*load_suite("all"), *load_suite("fields")):
        for turn in case.turns():
            ref = turn.reference
            if ref is not None and "@" not in str(ref.arguments):
                out.append(Reference(turn.id, ref.tool, ref.arguments))
    return sorted(out, key=lambda r: (r.tool, r.case))


def pipeline_arguments(
    tool: str, arguments: Arguments
) -> tuple[Arguments, tuple[Normalization, ...]]:
    """The arguments after what the loop does to them before a call is keyed: shape repair, then cleaning."""
    from ..tools import TOOLS

    known = TOOLS.get(tool)
    shaped, shape_notes = (
        repair_arguments(known.args_model, arguments) if known is not None else (arguments, ())
    )
    cleaned, notes = prepare_arguments(tool, shaped)
    return cleaned, (*shape_notes, *notes)


def run_call(
    tool: str, arguments: Arguments, ctx: ToolContext, *, clean: bool = True
) -> ToolOutput:
    """What the loop does with a model's call, without the model: clean the arguments, then execute.

    `clean=False` skips `prepare_arguments` (the engine still reads what it reads): the measurement of what
    the cleaning layer adds."""
    cleaned, notes = pipeline_arguments(tool, arguments) if clean else (arguments, ())
    ctx.input_notes = notes
    try:
        return execute(tool, cleaned, ctx)
    finally:
        ctx.input_notes = ()


def _signature(output: ToolOutput) -> tuple[str, tuple[str, ...]]:
    return output.status, tuple(sorted("".join(f.split()) for f in output.known_latex))


def _typed(output: ToolOutput) -> bool:
    return bool(output.reason_code) or bool(output.invalid_fields)


def classify(clean: ToolOutput, corrupted: ToolOutput) -> str:
    if _signature(clean) == _signature(corrupted):
        return SAME
    if corrupted.status != "ok" and _typed(corrupted):
        return DIAGNOSED
    if corrupted.status == "ok" or (clean.status != "ok" and corrupted.known_latex):
        return DIFFERENT
    return UNTYPED


def shard(refs: list[Reference], part: int, parts: int) -> list[Reference]:
    """The `part`-th (from 1) of `parts` disjoint slices of the reference calls, dealt round robin."""
    if not 1 <= part <= parts:
        raise ValueError(f"shard {part}/{parts}: the part must be between 1 and {parts}")
    return refs[part - 1 :: parts]


def _tally() -> dict[str, int]:
    return dict.fromkeys(OUTCOMES, 0)


def run_corruptions(
    ctx: ToolContext,
    *,
    full: bool = False,
    per_pair: int | None = 1,
    operators: dict[str, Operator] | None = None,
    refs: list[Reference] | None = None,
    clean: bool = True,
) -> dict[str, Any]:
    """Apply each operator to the reference calls and tally the outcomes.

    `per_pair` limits how many reference calls per (operator, tool) are *run through the engine* (a
    corruption identical to the clean call after cleaning is counted without a run); None runs all.
    """
    chosen = operators or OPERATORS
    pool = refs if refs is not None else references()
    clean_cache: dict[str, ToolOutput] = {}
    by_operator: dict[str, dict[str, int]] = defaultdict(_tally)
    by_tool: dict[str, dict[str, int]] = defaultdict(_tally)
    skipped: Counter[str] = Counter()
    defects: list[dict[str, str]] = []
    ran: Counter[tuple[str, str]] = Counter()
    not_comparable = 0  # corrupted calls with no clean answer to compare with

    for name, operator in chosen.items():
        for ref in pool:
            damaged = operator(ref.tool, ref.arguments)
            if damaged is None:
                skipped[name] += 1
                continue
            cleaned_clean, _ = pipeline_arguments(ref.tool, ref.arguments)
            cleaned_damaged, _ = pipeline_arguments(ref.tool, damaged)
            outcome: str
            if clean and cleaned_damaged == cleaned_clean and not full:
                outcome = SAME_AFTER_CLEANING
            else:
                if per_pair is not None and not full and ran[(name, ref.tool)] >= per_pair:
                    continue
                ran[(name, ref.tool)] += 1
                if ref.case not in clean_cache:
                    clean_cache[ref.case] = run_call(ref.tool, ref.arguments, ctx, clean=clean)
                    if clean_cache[ref.case].status in NO_ANSWER:
                        defects.append(
                            {
                                "operator": "none",
                                "tool": ref.tool,
                                "case": ref.case,
                                "outcome": CLEAN_FAILED,
                            }
                        )
                if clean_cache[ref.case].status in NO_ANSWER:
                    not_comparable += 1
                    continue
                outcome = classify(
                    clean_cache[ref.case], run_call(ref.tool, damaged, ctx, clean=clean)
                )
            by_operator[name][outcome] += 1
            by_tool[ref.tool][outcome] += 1
            if outcome in DEFECTS:
                defects.append(
                    {"operator": name, "tool": ref.tool, "case": ref.case, "outcome": outcome}
                )

    totals = _tally()
    for tally in by_operator.values():
        for outcome, count in tally.items():
            totals[outcome] += count
    applied = sum(totals.values())
    recovered = totals[SAME] + totals[SAME_AFTER_CLEANING]
    return {
        "format": 1,
        "mode": ("full" if full else "pr") + ("" if clean else " (without the cleaning layer)"),
        "references": len(pool),
        "tools_covered": len({r.tool for r in pool}),
        "applied": applied,
        "recovered_without_a_model_call": recovered,
        "recovery_rate": round(recovered / applied, 4) if applied else None,
        "totals": totals,
        "by_operator": {k: dict(v) for k, v in sorted(by_operator.items())},
        "by_tool": {k: dict(v) for k, v in sorted(by_tool.items())},
        "not_applicable": dict(sorted(skipped.items())),
        "not_comparable": not_comparable,
        "defects": defects,
    }


def deterministic_view(report: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in report.items() if k != "format"}


def markdown(report: dict[str, Any]) -> str:
    t = report["totals"]
    out = [
        "# Corruption test",
        "",
        "Every known model mistake applied to every reference call of the benchmark, through the same pipeline a "
        "model's call takes. Each corrupted call must give the clean call's result or fail with a typed "
        "reason; anything else is a defect.",
        "",
        f"{report['applied']} corrupted calls over {report['references']} reference calls "
        f"({report['tools_covered']} tools), mode `{report['mode']}`: "
        f"**{t[DIFFERENT]} different verified results**, {t[UNTYPED]} untyped failures; "
        f"{report['recovered_without_a_model_call']} recovered without a model call "
        f"({100 * (report['recovery_rate'] or 0):.1f}%), {t[DIAGNOSED]} diagnosed.",
        "",
        "| Operator | Applied | Same | Same after cleaning | Diagnosed | Untyped | Different |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, tally in report["by_operator"].items():
        out.append(
            f"| {name} | {sum(tally.values())} | {tally[SAME]} | {tally[SAME_AFTER_CLEANING]} | "
            f"{tally[DIAGNOSED]} | {tally[UNTYPED]} | {tally[DIFFERENT]} |"
        )
    if report["not_comparable"]:
        out += [
            "",
            f"{report['not_comparable']} corrupted calls were not compared: the clean call itself got no answer "
            "from the engine.",
        ]
    if report["defects"]:
        out += ["", "## Defects", ""]
        out += [
            f"* `{d['outcome']}`: {d['operator']} on {d['tool']} ({d['case']})"
            for d in report["defects"]
        ]
    return "\n".join(out) + "\n"
