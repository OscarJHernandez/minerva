"""Does a relation hold ALONG the solutions of a user-given ODE? (`check_identity` with `along`.)

The user gives an ordinary differential equation (or a first-order system, or higher-order equations that can be
solved for their highest derivatives) and one target: `d/dt F = G`, or just `F` ("is F conserved?"). Minerva never
invents the ODE: it is an argument, read by the one ODE reader (`reading.read_ode`), and derivatives of the unknowns
inside `F` and `G` (`\\dot q`, `T'`) are replaced by the ODE, which is what "along the solutions" means.

Two legs, reported separately, that share nothing but the user's equations:

* **Symbolic.** The chain rule `D F = dF/dt + sum_i dF/dx_i f_i(x, t)` (`f` is the ODE solved for the highest
  derivatives, written as a first-order system) and the residual `R = D F - G`. `R` simplifying to 0 is the only
  proof. Otherwise the residual is evaluated at random admissible state points (and probed at boundaries, special
  values and exact rational points, confirmed at 60 and 120 digits: `verify_with_witness`); an exact point where it
  is not 0 is a witness that the relation fails.
* **Numeric.** From random admissible initial points the ODE is integrated (SciPy DOP853, tight tolerances, together
  with the running integral of `G`) over a short span, and `F(t1) - F(t0) - integral of G` is compared with a
  tolerance relative to the size of the terms. This never differentiates anything, so a wrong chain rule cannot
  hide in it.

Verdicts: `holds_along` (symbolic zero and the numeric leg agrees: proved), `numerically_holds_along` (the numeric
leg agrees, the symbolic leg found no zero and no witness: evidence, never proof), `does_not_hold` (BOTH legs
disagree with the claim: an exact witness and the numeric defect), `undecided` (everything else: the legs
disagree with each other, the numeric leg could not run, or nothing was established). A relation that holds is
shown only when the numeric leg ran and agreed, even if the symbolic zero was found.

Refused with a typed reason (`InputCode.ALONG_*`): a target with no derivative operator or an operator whose scope is
not one delimited expression, an unknown the ODE does not contain, more unknowns than equations (the system is
underdetermined: choose one variable as the independent one), more equations than unknowns, an ODE that is
implicit in its highest derivative, algebraic constraints, partial derivatives, second derivatives of expressions.
Nothing in the report holds a user expression in a log field: the models below go to the caller only.
"""

from __future__ import annotations

import dataclasses
import math
import random
import re
import time
from typing import Any, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, Field, ValidationError
from scipy.integrate import solve_ivp

from ..counterexample import Budget, find_counterexample
from ..errors import LimitError, MinervaMathError, UnsupportedInput
from ..latexprint import to_latex
from ..models import Limits, Status, Verification
from ..notation.models import InputCode, InputDiagnostic
from ..verify import verify_with_witness
from .analyze import is_zero, solve_highest
from .models import MAX_EQUATIONS, OdeInput
from .reading import OdeProblem, canonical, read_ode

AlongVerdict = Literal["holds_along", "numerically_holds_along", "does_not_hold", "undecided"]

TOLERANCE = 1e-8  # relative defect of F(t1) - F(t0) - integral of G
MIN_POINTS = 4  # admissible trajectories the numeric leg needs before it may agree or disagree
MAX_POINTS = 8
ATTEMPTS = 60
SPAN = 0.5
NUMERIC_SECONDS = 3.0
MAX_OPS = 4_000  # size of a chain-rule expression that is still simplified and lambdified
SYMBOLIC_POINTS = 12


class AlongOde(BaseModel):
    """The ODE a relation is checked along, as the user wrote it (the same reader as `ode_analyze`)."""

    equations: list[str] = Field(
        min_length=1,
        max_length=MAX_EQUATIONS,
        description="The ODE(s) the user stated, each `left = right`, one per unknown (a system has one "
        "equation per unknown), e.g. `\\frac{dq}{dt} = -\\frac{q}{R C}` or `\\ddot x = -\\omega^2 x`. "
        "Never invented: they come from the user's message.",
    )
    unknowns: list[str] = Field(
        default_factory=list,
        max_length=MAX_EQUATIONS,
        description="Names of the unknown functions, only if the notation does not make them clear.",
    )
    independent: str | None = Field(
        default=None,
        max_length=32,
        description="The independent variable (t, V, ...). Ask the user if the equations do not say.",
    )
    format: Literal["latex", "text"] = Field(
        default="latex", description="Notation of `equations` and of the relation."
    )


class AlongWitness(BaseModel):
    """An exact state where the chain-rule derivative of F along the ODE differs from G."""

    substitution: dict[str, str]
    lhs_value: str  # dF/dt along the ODE
    rhs_value: str  # G
    residual: str
    probe: str


class AlongSymbolic(BaseModel):
    zero: bool = False  # the residual simplified to exactly 0 (the only proof)
    points_checked: int = 0
    points_agreed: int = 0
    witness: AlongWitness | None = None
    probes_cut_short: bool = False
    note: str = ""


class AlongNumeric(BaseModel):
    ran: bool = False
    agreed: bool | None = None  # None: it could not run
    points_used: int = 0
    points_tried: int = 0
    span: float = SPAN
    tolerance: float = TOLERANCE
    max_relative_defect: float | None = None
    method: str = "DOP853, rtol 1e-12, atol 1e-14; F(t1) - F(t0) - integral of G"
    note: str = ""


class AlongReport(BaseModel):
    independent: str
    unknowns: list[str]
    kind: Literal["derivative_equals", "conserved"]
    f_latex: str
    g_latex: str
    derivative_latex: str | None = None  # dF/dt with the ODE substituted (the chain rule's result)
    residual_latex: str | None = None  # that minus G, when it is not 0 and short
    first_order_system: list[str] = Field(default_factory=list)  # `x' = ...` after reduction
    proved: bool = False
    symbolic: AlongSymbolic = Field(default_factory=AlongSymbolic)
    numeric: AlongNumeric = Field(default_factory=AlongNumeric)


class AlongResult(BaseModel):
    status: Status
    verdict: AlongVerdict | None = None
    report: AlongReport | None = None
    verification: Verification | None = None
    message: str = ""
    diagnostic: InputDiagnostic | None = None


def _refuse(
    status: Status, code: InputCode, message: str, *, symbols: list[str] | None = None
) -> AlongResult:
    return AlongResult(
        status=status,
        message=message,
        diagnostic=InputDiagnostic(
            code=code, field="along", symbols=symbols or [], suggestions=[], recoverable=False
        ),
    )


# --- reading the target -------------------------------------------------------------------------

_DIFF_D = re.compile(r"^(?:\\mathrm\{d\}|\\operatorname\{d\}|\\text\{d\}|d)")


def _top_level_equals(text: str) -> list[int]:
    depth, found = 0, []
    for i, ch in enumerate(text):
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        elif ch == "=" and depth == 0 and text[max(0, i - 1) : i] not in ("<", ">", "!"):
            found.append(i)
    return found


def _group(text: str, start: int, opener: str) -> int:
    """Index of the bracket matching `text[start] == opener`, or -1."""
    closer = {"{": "}", "(": ")", "[": "]"}[opener]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == opener:
            depth += 1
        elif text[i] == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _delimited(text: str) -> str | None:
    """The inside of `text` when it is exactly one `( )`, `[ ]`, `{ }` or `\\left( \\right)` group."""
    s = text.strip()
    left = re.match(r"\\left\s*([(\[{|])", s)
    if left:
        right = re.search(r"\\right\s*[)\]}|]\s*$", s)
        if right is None or left.group(1) == "|":
            return None
        inner = s[left.end() : right.start()]
        # `\left(a\right) + \left(b\right)` is two groups, not one.
        depth = 0
        for match in re.finditer(r"\\left(?![A-Za-z])|\\right(?![A-Za-z])", inner):
            depth += 1 if match.group(0).startswith("\\left") else -1
            if depth < 0:
                return None
        return inner
    if s and s[0] in "({[":
        end = _group(s, 0, s[0])
        if end == len(s) - 1:
            return s[1:end]
    return None


def _latex_operator(side: str) -> tuple[str, str, bool] | None:
    """`\\frac{d}{d t} (F)` or `\\frac{d (F)}{d t}`: (F, variable, second_or_higher) or None."""
    s = side.strip()
    head = re.match(r"\\[dt]?frac\s*\{", s)
    if head is None:
        return None
    first_end = _group(s, head.end() - 1, "{")
    if first_end < 0:
        return None
    numerator = s[head.end() : first_end].strip()
    after = s[first_end + 1 :].lstrip()
    if not after.startswith("{"):
        return None
    second_end = _group(after, 0, "{")
    if second_end < 0:
        return None
    denominator = after[1:second_end].strip()
    rest = after[second_end + 1 :].strip()
    d_num, d_den = _DIFF_D.match(numerator), _DIFF_D.match(denominator)
    if d_num is None or d_den is None:
        return None
    variable = denominator[d_den.end() :].strip()
    variable = re.sub(r"\^\s*\{?\s*\d+\s*\}?$", "", variable).strip()
    higher = bool(re.search(r"\^", numerator[d_num.end() :][:3])) or bool(
        re.search(r"\^\s*\{?\s*[2-9]", denominator)
    )
    inside_num = numerator[d_num.end() :].strip()
    if inside_num and not higher:
        inner = _delimited(inside_num)
        if inner is None or rest:
            return ("", variable, False)  # operator whose scope is not one delimited expression
        return (inner, variable, False)
    if inside_num:
        return ("", variable, True)
    if not rest:
        return ("", variable, False)
    inner = _delimited(rest)
    return (inner if inner is not None else "", variable, higher)


def _text_operator(side: str) -> tuple[str, str, bool] | None:
    s = side.strip()
    diff = re.match(r"diff\s*\(", s)
    if diff:
        end = _group(s, diff.end() - 1, "(")
        if end != len(s) - 1:
            return None
        body = s[diff.end() : end]
        depth, commas = 0, []
        for i, ch in enumerate(body):
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
            elif ch == "," and depth == 0:
                commas.append(i)
        if len(commas) == 1:
            return (body[: commas[0]].strip(), body[commas[0] + 1 :].strip(), False)
        return ("", "", len(commas) > 1)
    frac = re.match(r"d\s*/\s*d\s*([A-Za-z][A-Za-z0-9_]*)\s*", s)
    if frac:
        rest = s[frac.end() :]
        inner = _delimited(rest) if rest.strip() else None
        return (inner if inner is not None else "", frac.group(1), False)
    return None


@dataclasses.dataclass
class _Target:
    f_text: str
    g_text: str | None  # None: F is conserved
    variable: str


def _read_target(latex: str, fmt: str) -> _Target | AlongResult:
    equals = _top_level_equals(latex)
    if len(equals) > 1:
        return _refuse(
            Status.PARSE_ERROR,
            InputCode.ALONG_RELATION_UNREADABLE,
            "Send one relation: `d/dt (F) = G`, or just `F` to ask whether F is conserved.",
        )
    operator = _latex_operator if fmt == "latex" else _text_operator
    if not equals:
        sides = [latex.strip()]
    else:
        sides = [latex[: equals[0]].strip(), latex[equals[0] + 1 :].strip()]
    found = None
    for index, side in enumerate(sides):
        parsed = operator(side)
        if parsed is not None:
            found = (index, parsed)
            break
    if found is None:
        if equals:
            return _refuse(
                Status.PARSE_ERROR,
                InputCode.ALONG_RELATION_UNREADABLE,
                "Along an ODE the relation must state a time derivative: write `\\frac{d}{dt}\\left(F\\right) = G` "
                "(or `F` alone to ask whether F is conserved). `F = c` is an identity question for "
                "check_identity, not a statement along the solutions.",
            )
        return _Target(sides[0], None, "")
    index, (inner, variable, higher) = found
    if higher:
        return _refuse(
            Status.UNSUPPORTED,
            InputCode.ALONG_RELATION_UNREADABLE,
            "Only a first derivative of the expression is read here; for a second derivative of F "
            "state the relation for dF/dt and check it first.",
        )
    if not inner.strip():
        return _refuse(
            Status.PARSE_ERROR,
            InputCode.ALONG_OPERATOR_SCOPE,
            "The derivative operator must apply to one delimited expression: write "
            "`\\frac{d}{dt}\\left(T V^{\\gamma-1}\\right)`, with the parentheses, so nothing is guessed "
            "about how far it reaches.",
        )
    other = sides[1 - index] if equals else None
    if other is not None and operator(other) is not None:
        return _refuse(
            Status.UNSUPPORTED,
            InputCode.ALONG_RELATION_UNREADABLE,
            "A derivative operator on both sides is not read: write the relation as d/dt (F) = G with "
            "G free of the operator.",
        )
    return _Target(inner, other, canonical(variable) if fmt == "latex" else variable)


# --- the reduction to a first-order system ------------------------------------------------------


@dataclasses.dataclass
class _Reduction:
    states: list[sp.Symbol]
    field: list[sp.Expr]
    variable: sp.Symbol
    parameters: list[sp.Symbol]
    display: dict[sp.Symbol, str]
    problem: OdeProblem
    higher: dict[tuple[str, int], sp.Expr]


def _total(expr: sp.Expr, red: _Reduction) -> sp.Expr:
    result = sp.diff(expr, red.variable)
    for state, rate in zip(red.states, red.field, strict=True):
        part = sp.diff(expr, state)
        if part != 0:
            result += part * rate
    return result


def _substitute_jets(expr: sp.Expr, red: _Reduction) -> sp.Expr:
    mapping = {red.problem.jets[key]: value for key, value in red.higher.items()}
    return expr.xreplace(mapping)


def _build_reduction(
    ode: OdeProblem,
    combined: OdeProblem,
    solved_highest: list[sp.Symbol],
    solved_rhs: list[sp.Expr],
) -> _Reduction | AlongResult:
    states: list[sp.Symbol] = []
    rates: list[sp.Expr] = []
    rhs_of = dict(zip(solved_highest, solved_rhs, strict=True))
    for name in ode.unknowns:
        order = ode.orders[name]
        for k in range(order):
            states.append(combined.jets[(name, k)])
            nxt = combined.jets[(name, k + 1)]
            rates.append(rhs_of[nxt] if k + 1 == order else nxt)
    red = _Reduction(
        states=states,
        field=rates,
        variable=combined.variable,
        parameters=list(combined.parameters),
        display=dict(combined.display),
        problem=combined,
        higher={},
    )
    for name in ode.unknowns:
        order = ode.orders[name]
        derivative = rhs_of[combined.jets[(name, order)]]
        red.higher[(name, order)] = derivative
        for j in range(order + 1, combined.orders[name] + 1):
            derivative = _total(derivative, red)
            if sp.count_ops(derivative) > MAX_OPS:
                return _refuse(
                    Status.RESOURCE_LIMIT,
                    InputCode.ALONG_ODE_NOT_EXPLICIT,
                    "The derivative of the ODE needed for the relation is too large to handle.",
                )
            red.higher[(name, j)] = derivative
    return red


# --- the numeric leg ----------------------------------------------------------------------------


def _real_value(symbol: sp.Symbol, rng: random.Random) -> float:
    if symbol.is_integer:
        pool = [
            n
            for n in range(-4, 5)
            if not (symbol.is_positive and n <= 0)
            and not (symbol.is_negative and n >= 0)
            and not (symbol.is_nonnegative and n < 0)
            and not (symbol.is_nonpositive and n > 0)
            and not (symbol.is_nonzero and n == 0)
        ]
        return float(rng.choice(pool))
    if symbol.is_positive:
        return rng.uniform(0.3, 2.5)
    if symbol.is_negative:
        return -rng.uniform(0.3, 2.5)
    if symbol.is_nonnegative:
        return rng.uniform(0.0, 2.5)
    if symbol.is_nonpositive:
        return -rng.uniform(0.0, 2.5)
    value = rng.uniform(-2.0, 2.0)
    return value if abs(value) > 0.15 else value + math.copysign(0.3, value or 1.0)


def _real_or_none(value: Any) -> float | None:
    try:
        number = complex(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (math.isfinite(number.real) and math.isfinite(number.imag)):
        return None
    if abs(number.imag) > 1e-9 * max(1.0, abs(number.real)):
        return None
    return number.real


def _numeric_leg(
    f_expr: sp.Expr, g_expr: sp.Expr, red: _Reduction, seed: int = 20260407
) -> AlongNumeric:
    out = AlongNumeric()
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    states, params, t = red.states, red.parameters, red.variable
    needed = (f_expr.free_symbols | g_expr.free_symbols) | set().union(
        *(r.free_symbols for r in red.field)
    )
    stray = needed - set(states) - set(params) - {t}
    if stray:
        out.note = "a symbol is neither a state, a parameter nor the independent variable"
        return out
    try:
        field_fn = sp.lambdify([t, *states, *params], red.field, modules="numpy")
        f_fn = sp.lambdify([t, *states, *params], f_expr, modules="numpy")
        g_fn = sp.lambdify([t, *states, *params], g_expr, modules="numpy")
    except (TypeError, ValueError, SyntaxError, NameError):
        out.note = "the expressions could not be turned into numerical functions"
        return out
    started = time.monotonic()
    defects: list[float] = []
    tried = 0

    def rhs(time_value: float, y: np.ndarray, p: list[float]) -> list[float]:
        x = list(y[: len(states)])
        rates = np.asarray(field_fn(time_value, *x, *p), dtype=float).ravel()
        growth = float(np.real(g_fn(time_value, *x, *p)))
        return [*rates, growth]

    for _ in range(ATTEMPTS):
        if len(defects) >= MAX_POINTS or time.monotonic() - started > NUMERIC_SECONDS:
            break
        tried += 1
        p = [_real_value(s, rng) for s in params]
        x0 = [_real_value(s, rng) for s in states]
        t0 = rng.uniform(0.0, 1.0) if t in needed else 0.0
        with np.errstate(all="ignore"):
            first = _real_or_none(f_fn(t0, *x0, *p))
            if first is None:
                continue
            defect = None
            span = SPAN
            for _shrink in range(3):
                try:
                    run = solve_ivp(
                        rhs,
                        (t0, t0 + span),
                        [*x0, 0.0],
                        method="DOP853",
                        args=(p,),
                        rtol=1e-12,
                        atol=1e-14,
                        dense_output=True,
                    )
                except (ValueError, FloatingPointError, ArithmeticError, TypeError):
                    run = None
                if run is not None and run.success and np.all(np.isfinite(run.y)):
                    end = _real_or_none(f_fn(t0 + span, *run.y[: len(states), -1], *p))
                    grid = np.linspace(t0, t0 + span, 21)
                    sizes = []
                    for tau in grid:
                        point = run.sol(tau)
                        gv = _real_or_none(g_fn(tau, *point[: len(states)], *p))
                        sizes.append(abs(gv) if gv is not None else math.nan)
                    if end is not None and not any(math.isnan(v) for v in sizes):
                        integral = float(run.y[-1, -1])
                        mass = float(np.trapezoid(sizes, grid))
                        scale = abs(first) + abs(end) + mass + 1e-300
                        defect = abs(end - first - integral) / scale
                        out.span = span
                        break
                span /= 4
            if defect is None or not math.isfinite(defect):
                continue
            defects.append(defect)
    out.points_tried = tried
    out.points_used = len(defects)
    if len(defects) < MIN_POINTS:
        out.note = (
            "fewer than "
            f"{MIN_POINTS} admissible trajectories (the relation or the solution left its domain "
            "at the sampled starting points)"
        )
        return out
    out.ran = True
    out.max_relative_defect = max(defects)
    out.agreed = out.max_relative_defect <= TOLERANCE
    return out


# --- the symbolic leg ---------------------------------------------------------------------------


def _witness(found: Any, derivative: sp.Expr, g_expr: sp.Expr, red: _Reduction) -> AlongWitness:
    def value(expr: sp.Expr) -> str:
        try:
            return str(to_latex(sp.N(expr.xreplace(found.values), 10), symbol_names=red.display))
        except (ArithmeticError, TypeError, ValueError, AttributeError):
            return ""

    return AlongWitness(
        substitution={
            str(red.display.get(sym, sym.name)): str(to_latex(val))
            for sym, val in found.values.items()
        },
        lhs_value=value(derivative) or found.value_a,
        rhs_value=value(g_expr) or found.value_b,
        residual=found.residual,
        probe=str(found.probe),
    )


def _symbolic_leg(
    derivative: sp.Expr, g_expr: sp.Expr, red: _Reduction
) -> tuple[AlongSymbolic, Verification | None, sp.Expr]:
    residual = derivative - g_expr
    out = AlongSymbolic()
    if sp.count_ops(residual) > MAX_OPS:
        out.note = "the chain-rule expression is too large to simplify"
        return out, None, residual
    out.zero = is_zero(residual)
    verification, found = verify_with_witness(
        derivative, g_expr, symbolic=False, max_points=SYMBOLIC_POINTS
    )
    out.points_checked = verification.numeric_points_checked
    out.points_agreed = verification.numeric_points_agreed
    out.probes_cut_short = verification.probes_cut_short
    if found is None and not verification.passed and not verification.probes_cut_short:
        # The random points already disagree: look for an exact point confirmed at 60 and 120 digits.
        searched = find_counterexample(derivative, g_expr, budget=Budget(points=120, seconds=3.0))
        found = searched.counterexample
        out.probes_cut_short = searched.clock_cut and found is None
    if found is not None:
        out.witness = _witness(found, derivative, g_expr, red)
    out.note = (
        "the residual dF/dt - G simplified to 0 with the ODE substituted"
        if out.zero
        else "the residual did not simplify to 0"
    )
    verification.symbolic_zero = out.zero
    return out, verification, residual


# --- the entry point ----------------------------------------------------------------------------


def _ode_input(along: AlongOde, assumptions: dict[str, list[str]]) -> OdeInput | AlongResult:
    try:
        return OdeInput(
            equations=along.equations,
            format=along.format,
            unknowns=along.unknowns,
            independent=along.independent,
            assumptions=assumptions,
        )
    except ValidationError:
        return _refuse(
            Status.PARSE_ERROR,
            InputCode.ALONG_ODE_UNREADABLE,
            "The ODE or the assumptions could not be read (an equation is empty or too long, or an "
            "assumption is not supported for differential equations).",
        )


def _reader_failure(exc: MinervaMathError, *, where: str) -> AlongResult:
    text = str(exc)
    if re.search(r"partial|\\partial|\\nabla", text, re.I):
        return _refuse(Status.UNSUPPORTED, InputCode.ALONG_PARTIAL_DERIVATIVE, text)
    status = Status.RESOURCE_LIMIT if isinstance(exc, LimitError) else Status.PARSE_ERROR
    if isinstance(exc, UnsupportedInput):
        status = Status.UNSUPPORTED
    code = InputCode.ALONG_ODE_UNREADABLE if where == "ode" else InputCode.ALONG_RELATION_UNREADABLE
    return _refuse(status, code, text)


def check_along(
    latex: str,
    along: AlongOde,
    assumptions: dict[str, list[str]],
    limits: Limits,
) -> AlongResult:
    """Decide the target relation along the solutions of `along` (see the module docstring)."""
    if len(latex) > limits.max_input_chars or any(
        len(e) > limits.max_input_chars for e in along.equations
    ):
        return AlongResult(status=Status.RESOURCE_LIMIT, message="The input is too long.")
    for source in (latex, *along.equations):
        if re.search(r"\\partial|\\nabla|∂", source):
            return _refuse(
                Status.UNSUPPORTED,
                InputCode.ALONG_PARTIAL_DERIVATIVE,
                "Partial derivatives (a PDE) are not supported: only ordinary differential equations.",
            )
    ode_input = _ode_input(along, assumptions)
    if isinstance(ode_input, AlongResult):
        return ode_input
    try:
        ode = read_ode(ode_input, limits)
    except MinervaMathError as exc:
        return _reader_failure(exc, where="ode")

    target = _read_target(latex, along.format)
    if isinstance(target, AlongResult):
        return target
    if target.variable and target.variable != ode.variable.name:
        return _refuse(
            Status.PARSE_ERROR,
            InputCode.ALONG_RELATION_UNREADABLE,
            f"The relation differentiates by {target.variable}, but the ODE's independent variable is "
            f"{ode.variable.name}.",
            symbols=[target.variable],
        )

    # Counting is done on what the user wrote, before anything is solved.
    if len(ode.sides) < len(ode.unknowns):
        return _refuse(
            Status.UNSUPPORTED,
            InputCode.ALONG_UNKNOWNS_EXCEED_EQUATIONS,
            f"There are {len(ode.unknowns)} unknown functions but {len(ode.sides)} equation(s): the "
            "system is underdetermined, so a relation along 'its solutions' is not defined. State one "
            "equation per unknown (for a constraint such as C dT/T = -R dV/V, take V as the independent "
            "variable and T as the one unknown).",
        )
    if len(ode.sides) > len(ode.unknowns):
        return _refuse(
            Status.UNSUPPORTED,
            InputCode.ALONG_EQUATIONS_EXCEED_UNKNOWNS,
            f"There are {len(ode.sides)} equations for {len(ode.unknowns)} unknown function(s): the "
            "system is overdetermined and is not reduced here.",
        )
    solved, reason = solve_highest(ode)
    if solved is None:
        return _refuse(
            Status.UNSUPPORTED,
            InputCode.ALONG_ODE_NOT_EXPLICIT,
            f"The ODE cannot be put in explicit form: {reason}. A relation along its solutions needs "
            "each highest derivative as a function of the rest.",
        )

    # The relation, read with the same reader, as two extra sides of the same problem.
    extra = [f"{target.f_text} = 0"]
    if target.g_text is not None:
        extra.append(f"{target.g_text} = 0")
    combined_input = OdeInput.model_construct(
        equations=[*along.equations, *extra],
        format=along.format,
        unknowns=list(ode.unknowns),
        independent=ode.variable.name,
        assumptions=dict(ode_input.assumptions),
        conditions=[],
    )
    try:
        combined = read_ode(combined_input, limits)
    except MinervaMathError as exc:
        return _reader_failure(exc, where="relation")
    if list(combined.unknowns) != list(ode.unknowns):
        extras = [u for u in combined.unknowns if u not in ode.unknowns]
        return _refuse(
            Status.PARSE_ERROR,
            InputCode.ALONG_UNKNOWN_NOT_IN_ODE,
            "The relation differentiates "
            + ", ".join(extras)
            + ", which the ODE does not contain.",
            symbols=extras,
        )
    n_ode = len(ode.sides)
    f_side, g_side = (
        combined.sides[n_ode][0],
        (combined.sides[n_ode + 1][0] if target.g_text is not None else sp.Integer(0)),
    )
    red = _build_reduction(ode, combined, solved.highest, solved.rhs)
    if isinstance(red, AlongResult):
        return red
    f_expr = sp.sympify(_substitute_jets(f_side, red))
    g_expr = sp.sympify(_substitute_jets(g_side, red))
    derivative = _total(f_expr, red)
    if sp.count_ops(derivative) > MAX_OPS:
        return AlongResult(
            status=Status.RESOURCE_LIMIT,
            message="The chain-rule derivative is too large to check.",
        )

    symbolic, verification, residual = _symbolic_leg(derivative, g_expr, red)
    numeric = _numeric_leg(f_expr, g_expr, red)

    def latex_of(expr: sp.Expr) -> str:
        return str(to_latex(expr, symbol_names=red.display))

    system = [
        f"d({latex_of(s)})/d{red.variable.name} = {latex_of(r)}"
        for s, r in zip(red.states, red.field, strict=True)
    ]
    report = AlongReport(
        independent=red.variable.name,
        unknowns=list(ode.unknowns),
        kind="conserved" if target.g_text is None else "derivative_equals",
        f_latex=latex_of(f_expr),
        g_latex=latex_of(g_expr),
        derivative_latex=latex_of(derivative),
        residual_latex=None if symbolic.zero or sp.count_ops(residual) > 80 else latex_of(residual),
        first_order_system=system,
        symbolic=symbolic,
        numeric=numeric,
    )
    return _decide(report, verification)


def _decide(report: AlongReport, verification: Verification | None) -> AlongResult:
    sym, num = report.symbolic, report.numeric
    witnessed = sym.witness is not None
    if sym.probes_cut_short and not witnessed:
        return AlongResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided",
            report=report,
            verification=verification,
            message="Not decided: the symbolic leg's probes were cut short by the time limit (incomplete, "
            "not a disagreement). Asking again may complete it.",
        )
    if not num.ran:
        return AlongResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided",
            report=report,
            verification=verification,
            message="Not decided: the numerical leg could not run ("
            + (num.note or "no admissible trajectory")
            + "). "
            + (
                "The residual dF/dt - G did simplify to 0, but a relation is shown to hold only when the "
                "independent numerical check also ran."
                if sym.zero
                else "The symbolic leg alone did not settle it."
            ),
        )
    if sym.zero and num.agreed:
        report.proved = True
        return AlongResult(
            status=Status.OK,
            verdict="holds_along",
            report=report,
            verification=verification,
            message="Proved along the ODE: the chain rule with the ODE substituted gives dF/dt - G = 0 "
            "(symbolic zero), and trajectories integrated numerically from "
            f"{num.points_used} random starting points agree (every relative defect within "
            f"{TOLERANCE:.0e}).",
        )
    if sym.zero and not num.agreed:
        return AlongResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided",
            report=report,
            verification=verification,
            message="Not decided: the symbolic leg found dF/dt - G = 0 but the numerical integration "
            f"disagrees (relative defect {num.max_relative_defect:.1e}); the two legs contradict each "
            "other, so nothing is claimed.",
        )
    if witnessed and num.agreed is False:
        return AlongResult(
            status=Status.OK,
            verdict="does_not_hold",
            report=report,
            verification=verification,
            message="Does not hold along the ODE: at the exact state shown, dF/dt (with the ODE "
            "substituted) differs from G, and integrating the ODE numerically also breaks "
            f"F(t1) - F(t0) = integral of G (a relative defect above {TOLERANCE:.0e}). It may "
            "hold for particular solutions or parameter values; this says it does not hold for all.",
        )
    if witnessed and num.agreed:
        return AlongResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided",
            report=report,
            verification=verification,
            message="Not decided: the symbolic leg found a state where dF/dt differs from G, but the "
            "numerical integration agrees within its tolerance; the legs disagree (the difference may "
            "be below the tolerance, or the state may lie outside the real trajectories sampled).",
        )
    if num.agreed is False:
        return AlongResult(
            status=Status.NOT_VERIFIED,
            verdict="undecided",
            report=report,
            verification=verification,
            message="Not decided: the numerical integration breaks the relation (relative defect "
            f"{num.max_relative_defect:.1e}) but the symbolic leg found no exact state where dF/dt "
            "differs from G, so it is not called false.",
        )
    return AlongResult(
        status=Status.OK,
        verdict="numerically_holds_along",
        report=report,
        verification=verification,
        message="No disagreement found: the residual did not simplify to 0, but it vanishes at the "
        f"sampled states and the numerical integration from {num.points_used} starting points agrees "
        f"(every relative defect within {TOLERANCE:.0e}). That is evidence, not a proof.",
    )


__all__ = [
    "AlongOde",
    "AlongReport",
    "AlongResult",
    "AlongVerdict",
    "AlongWitness",
    "check_along",
]
