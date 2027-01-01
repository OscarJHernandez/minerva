"""`identity`: does a stated equation between matrix expressions hold for random real matrices of the declared sizes?

The expression is one equation `lhs = rhs` in the plain-text syntax of the gradient actions (`inv`, `transpose`, `tr`,
`det`, `logdet`, `eye(n)`, `*`, `+`, `-`, integer powers). Every name is a declared matrix, a parameter of a declared
matrix's explicit entries, or a scalar the call gave an assumption; any other name is refused, because reading an
undeclared matrix as a number would make a false identity pass (`S*A*S = A*S*S`).

Evidence, never proof. Both sides are evaluated at random real matrices of the declared sizes and structure (symmetric,
positive definite, diagonal, orthogonal, identity, or the explicit entries with random values for their parameters), at
40 digits, and a result is shown only if they agree at every usable point. A point where an inverse does not exist is
skipped and never counted (an identity needs its inverses to exist), too few usable points is `not_verified`, and a
disagreement is reported only if it survives a recomputation at 80 digits. An inverse of a matrix nobody declared
invertible is refused, never assumed. The symbolic leg is not run (`symbolic_zero` is None).
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass

import mpmath as mp
import sympy as sp

from ..errors import LimitError, MinervaMathError, UnsupportedInput
from ..latexparse import parse_latex
from ..models import Limits, Status
from ..notation.models import InputCode, InputDiagnostic, InputReading
from . import mexpr as mx
from .definitions import (
    apply_definitions,
    check_names,
    definition_lines,
    drop_defined_invertible,
)
from .gradient import Singular, ev_m, ev_s
from .input_reading import read_bold_names, read_identity_symbol, read_matrix_text
from .models import (
    MatrixCalculusInput,
    MatrixCalculusResult,
    MatrixDecl,
    MatrixDefinitionRead,
    MatrixStep,
    MatrixVerification,
)

DPS = 40
CONFIRM_DPS = 80
SAMPLES = 6  # usable random points that must agree
ATTEMPTS = 60
TOL = mp.mpf(10) ** -20
MIN_DET = mp.mpf("0.15")
POSITIVE = {"positive", "nonnegative"}
_SIGN_FREE = {"real", "nonzero", "finite"}
_ONE_EQUATION = re.compile(r"(?<![=<>!])={1,2}(?!=)")


class IdentityRefusal(MinervaMathError):
    """A refusal with a typed reason and the spelling or declaration to send instead."""

    def __init__(
        self,
        message: str,
        code: InputCode | None = None,
        *,
        symbols: tuple[str, ...] = (),
        suggestions: tuple[str, ...] = (),
        reason: str = "parse_error",
        status: Status = Status.PARSE_ERROR,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.symbols = symbols
        self.suggestions = suggestions
        self.reason = reason
        self.status = status


@dataclass
class Frame:
    """Everything a sampled point needs: declarations, explicit entries, parameters and their signs."""

    ctx: mx.Context
    decls: dict[str, MatrixDecl]
    explicit: dict[str, sp.Matrix]
    parameters: list[sp.Symbol]
    scalars: list[str]
    sign: dict[str, str]  # parameter or scalar name -> "positive" | "negative" | "any"
    pd: frozenset[str]
    diagonal: frozenset[str]
    orthogonal: frozenset[str]
    identity: frozenset[str]
    notes: list[str]


Env = tuple[dict[str, mp.matrix], dict[str, mp.mpf]]


def run_identity(
    data: MatrixCalculusInput, limits: Limits, deadline: float
) -> MatrixCalculusResult:
    try:
        data, reading, listing = _read_input(data)
        result = _run(data, limits, deadline)
        result.reading = reading
        result.definitions = listing
        if result.status is Status.OK:
            result.assumptions_used = [*definition_lines(listing), *result.assumptions_used]
        return result
    except IdentityRefusal as exc:
        result = _failed(data, exc.status, exc.reason, str(exc))
        if exc.code is not None:
            result.diagnostic = InputDiagnostic(
                code=exc.code,
                field="latex",
                symbols=list(exc.symbols),
                suggestions=list(exc.suggestions),
                recoverable=exc.status != Status.UNSUPPORTED,
            )
        return result
    except mx.MatrixExprError as exc:
        status = (
            Status.CONDITIONS_NOT_SATISFIED
            if exc.reason == "invertibility_not_declared"
            else (Status.RESOURCE_LIMIT if exc.reason == "resource_limit" else Status.PARSE_ERROR)
        )
        failed = _failed(data, status, exc.reason, str(exc))
        failed.diagnostic = exc.diagnostic()
        return failed
    except LimitError as exc:
        return _failed(data, Status.RESOURCE_LIMIT, "resource_limit", str(exc))
    except UnsupportedInput as exc:
        return _failed(data, Status.UNSUPPORTED, "unsupported_form", str(exc))
    except MinervaMathError as exc:
        return _failed(data, Status.PARSE_ERROR, "parse_error", str(exc))


def _failed(
    data: MatrixCalculusInput, status: Status, reason: str, message: str
) -> MatrixCalculusResult:
    return MatrixCalculusResult(status=status, action=data.action, reason=reason, message=message)


# --------------------------------------------------------------------------- reading


def _read_input(
    data: MatrixCalculusInput,
) -> tuple[MatrixCalculusInput, InputReading | None, list[MatrixDefinitionRead]]:
    if re.search(r"\b(?:conjugate|adjoint)\s*\(", data.expression.input):
        raise IdentityRefusal(
            "The matrix identity checker samples real matrices. It cannot verify complex conjugation "
            "or a Hermitian adjoint, even for explicit complex entries. Real transpose samples "
            "would miss an incorrect conjugation.",
            InputCode.MATRIX_FUNCTION_UNSUPPORTED,
            reason="unsupported_form",
            status=Status.UNSUPPORTED,
        )
    if data.expression.format != "text":
        raise IdentityRefusal(
            mx.not_plain_text_message(data.expression.input).replace(
                "gradient, jacobian and hessian read", "identity reads"
            ),
            InputCode.LATEX_IN_TEXT,
            suggestions=(
                "send the plain-text syntax: inv(A), transpose(B), tr(M), det(M), eye(3)",
            ),
        )
    if data.commuting or data.self_commuting or any(d.depends_on for d in data.matrices):
        raise IdentityRefusal(
            "identity does not read commuting pairs or time-dependent matrices: it checks the "
            "equation for generic matrices of the declared sizes and structure",
            reason="unsupported_form",
            status=Status.UNSUPPORTED,
        )
    data, notes_bold = read_bold_names(data)
    check_names(data)
    names = {d.name for d in data.matrices} | set(data.definitions)
    text, notes_read = read_matrix_text(
        data.expression.input, names, set(data.expression.assumptions)
    )
    text, notes_read, listing = apply_definitions(data, text, notes_read)
    data = drop_defined_invertible(data)
    text, notes_identity = read_identity_symbol(
        text,
        {d.name: d.shape for d in data.matrices},
        data.expression.assumptions,
        lambda candidate: _reads(candidate, data),
    )
    notes = (*notes_bold, *notes_read, *notes_identity)
    scalar_flags = [
        (d.name, [a for a in data.expression.assumptions.get(d.name, []) if a != "noncommutative"])
        for d in data.matrices
    ]
    for name, flags in scalar_flags:
        if flags:
            raise IdentityRefusal(
                f"{name} is declared in `matrices`, so it is a matrix and cannot carry the scalar "
                f"assumptions {flags}: remove the assumption (matrices are real here)",
                InputCode.UNDECLARED_MATRIX_NAME,
                symbols=(name,),
                suggestions=(f"remove {name} from assumptions",),
            )
    if not notes:
        return data, None, listing
    changed = data.model_copy(
        update={"expression": data.expression.model_copy(update={"input": text})}
    )
    return changed, InputReading(format="text", normalizations=list(notes)), listing


_SCALAR_NODES = (
    mx.Num,
    mx.Sym,
    mx.Tr,
    mx.Det,
    mx.LogDet,
    mx.AsScalar,
    mx.SAdd,
    mx.SMul,
    mx.SPow,
    mx.SFun,
)


def _reads(text: str, data: MatrixCalculusInput) -> bool:
    """Does `lhs = rhs` read with these declarations, the two sides of one shape? (`I` as `eye(n)`: which n fit.)"""
    ctx = mx.Context({d.name: d.shape for d in data.matrices})
    try:
        sides = [mx.parse(side, ctx) for side in _split(text)]
        shapes = [(1, 1) if isinstance(n, _SCALAR_NODES) else mx.shape_of(n, ctx) for n in sides]
    except (MinervaMathError, RecursionError):
        return False
    return shapes[0] == shapes[1]


def _split(text: str) -> tuple[str, str]:
    marks = list(_ONE_EQUATION.finditer(text))
    if len(marks) != 1:
        raise IdentityRefusal(
            "identity checks one equation: send `lhs = rhs` with exactly one `=` (for example "
            "`inv(A)*A = eye(3)`)"
            if not marks
            else "identity checks one equation `lhs = rhs`, not a chain: send one pair at a time",
            reason="parse_error",
        )
    mark = marks[0]
    left, right = text[: mark.start()].strip(), text[mark.end() :].strip()
    if not left or not right:
        raise IdentityRefusal("both sides of the equation are needed: `lhs = rhs`")
    return left, right


# --------------------------------------------------------------------------- the frame


def _parse_entry(text: str, limits: Limits) -> sp.Expr:
    expr = parse_latex(text, limits=limits)
    # a bare `i` or `I` parses as a letter: sampled as a real parameter it would refute a true identity
    unit = any(s.name in ("i", "I") for s in expr.free_symbols)
    if unit or expr.has(sp.I) or expr.is_real is False:
        raise UnsupportedInput(
            "identity works over the real numbers only. For complex entries (i) use action evaluate on "
            "each side, writing i as \\mathrm{i}; Pauli commutators: quantum_operators (relation pauli)"
        )
    return expr


def _frame(data: MatrixCalculusInput, limits: Limits) -> Frame:
    names = [d.name for d in data.matrices]
    if len(set(names)) != len(names):
        raise mx.MatrixExprError("a matrix is declared twice")
    unknown = sorted(set(data.invertible) - set(names))
    if unknown:
        raise mx.MatrixExprError(f"invertible names a matrix that is not declared: {unknown}")
    shapes = {d.name: d.shape for d in data.matrices}
    explicit: dict[str, sp.Matrix] = {}
    parameters: dict[str, sp.Symbol] = {}
    for d in data.matrices:
        if d.entries is None:
            continue
        rows = [[_parse_entry(e, limits) for e in row] for row in d.entries]
        matrix = sp.Matrix(rows)
        explicit[d.name] = matrix
        for symbol in matrix.free_symbols:
            if symbol.name in names:
                raise mx.MatrixExprError(
                    f"{symbol.name!r} is a matrix and cannot appear in an entry of {d.name}"
                )
            parameters[symbol.name] = symbol
    invertible = set(data.invertible)
    symmetric: set[str] = set()
    pd: set[str] = set()
    diagonal: set[str] = set()
    orthogonal: set[str] = set()
    identity: set[str] = set()
    notes: list[str] = []
    for d in data.matrices:
        if d.positive_definite:
            pd.add(d.name)
            symmetric.add(d.name)
            invertible.add(d.name)
        elif d.symmetric:
            symmetric.add(d.name)
        if d.structure == "identity":
            identity.update({d.name})
            diagonal.add(d.name)
            symmetric.add(d.name)
            invertible.add(d.name)
            orthogonal.add(d.name)
        elif d.structure == "diagonal":
            diagonal.add(d.name)
            symmetric.add(d.name)
        elif d.structure == "orthogonal":
            orthogonal.add(d.name)
            invertible.add(d.name)
    for name, m in explicit.items():
        square = m.rows == m.cols
        is_symmetric = square and all(
            sp.simplify(m[i, j] - m[j, i]) == 0 for i in range(m.rows) for j in range(m.cols)
        )
        if name in symmetric and not is_symmetric:
            raise mx.MatrixExprError(
                f"{name} is declared symmetric but its entries are not", "declaration_contradicted"
            )
        if is_symmetric and name not in symmetric:
            symmetric.add(name)
            notes.append(f"{name} is symmetric (from the entries)")
        if not m.free_symbols and square:
            nonsingular = m.det() != 0
            if name in invertible and not nonsingular:
                raise mx.MatrixExprError(
                    f"{name} is declared invertible but its determinant is 0",
                    "declaration_contradicted",
                )
            if nonsingular and name not in invertible:
                invertible.add(name)
                notes.append(f"{name} is invertible (from the entries)")
        if (
            name in pd
            and not m.free_symbols
            and not all(ev > 0 for ev in mp.eigsy(mp.matrix(m.tolist()))[0])
        ):
            raise mx.MatrixExprError(
                f"{name} is declared positive definite but is not", "declaration_contradicted"
            )
    ctx = mx.Context(shapes, frozenset(invertible), frozenset(symmetric))
    sign: dict[str, str] = {}
    for name, flags in data.expression.assumptions.items():
        flag_set = set(flags)
        sign[name] = (
            "positive" if flag_set & POSITIVE else ("negative" if "negative" in flag_set else "any")
        )
    return Frame(
        ctx=ctx,
        decls={d.name: d for d in data.matrices},
        explicit=explicit,
        parameters=sorted(parameters.values(), key=lambda s: s.name),
        scalars=[],
        sign=sign,
        pd=frozenset(pd),
        diagonal=frozenset(diagonal),
        orthogonal=frozenset(orthogonal),
        identity=frozenset(identity),
        notes=notes,
    )


# --------------------------------------------------------------------------- invertibility and names


def _walk(node: object):  # type: ignore[no-untyped-def]
    yield node
    match node:
        case (
            mx.T(a)
            | mx.Inv(a)
            | mx.DiagPart(a)
            | mx.Tr(a)
            | mx.Det(a)
            | mx.LogDet(a)
            | mx.AsScalar(a)
        ):
            yield from _walk(a)
        case mx.Prod(fs) | mx.SMul(fs) | mx.Add(fs) | mx.SAdd(fs):
            for f in fs:
                yield from _walk(f)
        case mx.Scale(c, a):
            yield from _walk(c)
            yield from _walk(a)
        case mx.SPow(b, _) | mx.SFun(_, b):
            yield from _walk(b)


def _check_names(sides: list[mx.MNode | mx.SNode], frame: Frame) -> list[str]:
    """Scalars the expression uses: each must be a parameter of an entry or have an assumption."""
    used: set[str] = set()
    for side in sides:
        used |= mx.scalar_symbols(side)
    known = {p.name for p in frame.parameters} | set(frame.sign)
    missing = sorted(used - known)
    if missing:
        raise IdentityRefusal(
            f"{', '.join(missing)} is not declared: a name that is neither a matrix in `matrices` "
            "nor a scalar with an assumption is not read as a number, because an undeclared matrix "
            "read as a number makes a false identity pass",
            InputCode.UNDECLARED_MATRIX_NAME,
            symbols=tuple(missing),
            suggestions=tuple(
                f"declare {n} in `matrices` (rows, cols) if it is a matrix, or give it an assumption "
                'such as {"' + n + '": ["real"]} if it is a scalar'
                for n in missing
            ),
            reason="undeclared_name",
        )
    return sorted(used)


def _check_invertibility(sides: list[mx.MNode | mx.SNode], frame: Frame) -> list[str]:
    """An inverse of a declared matrix needs it declared invertible; a composite is accepted where it exists."""
    used: list[str] = []
    for side in sides:
        for node in _walk(side):
            if not isinstance(node, mx.Inv | mx.LogDet):
                continue
            arg = node.arg
            if isinstance(arg, mx.Var):
                if arg.name not in frame.ctx.invertible:
                    raise IdentityRefusal(
                        f"{arg.name} must be declared invertible: the equation takes its inverse "
                        "(only the user may state that)",
                        InputCode.INVERTIBILITY_NOT_DECLARED,
                        symbols=(arg.name,),
                        suggestions=(f'add "{arg.name}" to `invertible` if it is invertible',),
                        reason="invertibility_not_declared",
                        status=Status.CONDITIONS_NOT_SATISFIED,
                    )
            elif not mx.known_invertible(arg, frame.ctx):
                used.append(
                    f"{mx.text_m(arg)} is invertible where it is evaluated: points where it is "
                    "singular were skipped, never counted"
                )
    return sorted(set(used))


# --------------------------------------------------------------------------- sampling


def _scalar_value(name: str, frame: Frame, rng: random.Random) -> sp.Rational:
    magnitude = sp.Rational(rng.randint(500, 3000), 1000)
    kind = frame.sign.get(name, "any")
    if kind == "negative":
        return -magnitude
    if kind == "any" and rng.random() < 0.5:
        return -magnitude
    return magnitude


def _entry_matrix(frame: Frame, name: str, values: dict[sp.Symbol, sp.Rational]) -> mp.matrix:
    m = frame.explicit[name]
    out = mp.matrix(m.rows, m.cols)
    for i in range(m.rows):
        for j in range(m.cols):
            value = sp.N(m[i, j].subs(values), DPS + 5)
            if not value.is_real:
                raise Singular
            out[i, j] = mp.mpf(str(value))
    return out


def _orthogonal(n: int, rng: random.Random) -> mp.matrix:
    columns: list[mp.matrix] = []
    while len(columns) < n:
        v = mp.matrix([mp.mpf(rng.randint(-1000, 1000)) / 1000 for _ in range(n)])
        for c in columns:
            v = v - (c.T * v)[0, 0] * c
        norm = mp.sqrt((v.T * v)[0, 0])
        if norm > mp.mpf("0.05"):
            columns.append(v / norm)
    out = mp.matrix(n, n)
    for j, c in enumerate(columns):
        for i in range(n):
            out[i, j] = c[i]
    return out


def _abstract(frame: Frame, name: str, rng: random.Random) -> mp.matrix:
    rows, cols = frame.ctx.shapes[name]
    if name in frame.identity:
        return mp.eye(rows)
    if name in frame.orthogonal:
        return _orthogonal(rows, rng)
    invertible = name in frame.ctx.invertible
    for _ in range(60):
        if name in frame.diagonal:
            m = mp.zeros(rows, cols)
            for i in range(rows):
                value = mp.mpf(rng.randint(-1000, 1000)) / 1000
                m[i, i] = value if abs(value) > mp.mpf("0.2") else mp.mpf("0.7")
            return m
        m = mp.matrix(rows, cols)
        for i in range(rows):
            for j in range(cols):
                m[i, j] = mp.mpf(rng.randint(-1000, 1000)) / 1000
        if name in frame.pd:
            m = m * m.T + mp.eye(rows) * mp.mpf("0.3")
        elif name in frame.ctx.symmetric:
            m = (m + m.T) / 2
        if not invertible or abs(mp.det(m)) > MIN_DET:
            return m
    raise Singular


def _draw(frame: Frame, scalars: list[str], seed: str) -> Env:
    rng = random.Random(seed)  # noqa: S311 - deterministic sampling, not cryptographic
    values: dict[sp.Symbol, sp.Rational] = {
        p: _scalar_value(p.name, frame, rng) for p in frame.parameters
    }
    matrices: dict[str, mp.matrix] = {}
    for name, decl in frame.decls.items():
        matrices[name] = (
            _entry_matrix(frame, name, values)
            if decl.entries is not None
            else _abstract(frame, name, rng)
        )
    numbers: dict[str, mp.mpf] = {p.name: mp.mpf(v.p) / v.q for p, v in values.items()}
    for name in scalars:
        if name not in numbers:
            v = _scalar_value(name, frame, rng)
            numbers[name] = mp.mpf(v.p) / v.q
    return matrices, numbers


@dataclass
class _Side:
    node: mx.MNode | mx.SNode

    @property
    def is_matrix(self) -> bool:
        return not isinstance(
            self.node,
            mx.Num
            | mx.Sym
            | mx.Tr
            | mx.Det
            | mx.LogDet
            | mx.AsScalar
            | mx.SAdd
            | mx.SMul
            | mx.SPow
            | mx.SFun,
        )


def _value(side: _Side, env: Env) -> mp.matrix:
    """A side as a matrix (a scalar is a 1 x 1 matrix, so a quadratic form can equal a number)."""
    if side.is_matrix:
        return ev_m(side.node, env)  # type: ignore[arg-type]
    return mp.matrix([[ev_s(side.node, env)]])  # type: ignore[arg-type]


def _gap(a: mp.matrix, b: mp.matrix) -> mp.mpf:
    worst = mp.mpf(0)
    for i in range(a.rows):
        for j in range(a.cols):
            scale = max(mp.mpf(1), abs(a[i, j]), abs(b[i, j]))
            worst = max(worst, abs(a[i, j] - b[i, j]) / scale)
    return worst


def _at(frame: Frame, scalars: list[str], left: _Side, right: _Side, seed: str, dps: int) -> mp.mpf:
    with mp.workdps(dps):
        env = _draw(frame, scalars, seed)
        a, b = _value(left, env), _value(right, env)
        if (a.rows, a.cols) != (b.rows, b.cols):
            raise mx.MatrixExprError("the two sides have different shapes")
        return _gap(a, b)


# --------------------------------------------------------------------------- the operation


def _run(data: MatrixCalculusInput, limits: Limits, deadline: float) -> MatrixCalculusResult:
    frame = _frame(data, limits)
    left_text, right_text = _split(data.expression.input)
    left_node = mx.parse(left_text, frame.ctx)
    right_node = mx.parse(right_text, frame.ctx)
    left, right = _Side(left_node), _Side(right_node)
    for side in (left, right):
        if side.is_matrix:
            mx.shape_of(side.node, frame.ctx)  # type: ignore[arg-type]
    scalars = _check_names([left_node, right_node], frame)
    assumptions = frame.notes + _check_invertibility([left_node, right_node], frame)
    # Every matrix of the equation has numeric entries and nothing else is free: there is one point,
    # not a sample of matrices, and the result says so (QA after PR 313).
    used = [n for n in frame.ctx.shapes if mx.contains(left_node, n) or mx.contains(right_node, n)]
    fixed = (
        bool(used)
        and not scalars
        and all(n in frame.explicit and not frame.explicit[n].free_symbols for n in used)
    )
    shapes = [
        mx.shape_of(s.node, frame.ctx) if s.is_matrix else (1, 1)  # type: ignore[arg-type]
        for s in (left, right)
    ]
    if shapes[0] != shapes[1]:
        raise IdentityRefusal(
            f"the two sides have different shapes: {shapes[0][0]}x{shapes[0][1]} and "
            f"{shapes[1][0]}x{shapes[1][1]}, so the equation cannot hold",
            reason="shape_mismatch",
        )

    usable = skipped = 0
    worst = mp.mpf(0)
    for k in range(ATTEMPTS):
        if usable >= SAMPLES or time.monotonic() > deadline:
            break
        seed = f"identity-{k}"
        try:
            gap = _at(frame, scalars, left, right, seed, DPS)
            if gap > TOL:  # a disagreement counts only if a recomputation at more digits keeps it
                confirm = _at(frame, scalars, left, right, seed, CONFIRM_DPS)
                if confirm <= TOL:
                    skipped += 1
                    continue
                usable += 1
                return _disagreement(data, usable, confirm, fixed)
        except (Singular, ZeroDivisionError, ValueError):
            skipped += 1
            continue
        usable += 1
        worst = max(worst, gap)
    if usable < SAMPLES:
        return MatrixCalculusResult(
            status=Status.NOT_VERIFIED,
            action=data.action,
            reason="too_few_points",
            message=(
                f"Only {usable} of the {SAMPLES} random points needed were usable (an inverse "
                "was singular or the time ran out), so nothing is claimed. Declare the "
                "matrices whose inverses appear invertible, or split the equation."
            ),
        )
    return _agreement(
        data, frame, left, right, assumptions, shapes, usable, skipped, worst, fixed=fixed
    )


def _disagreement(
    data: MatrixCalculusInput, points: int, gap: mp.mpf, fixed: bool = False
) -> MatrixCalculusResult:
    message = (
        "The two sides differ for the given matrices (relative gap "
        f"{mp.nstr(gap, 3)}, confirmed at {CONFIRM_DPS} digits): the equation does not hold for them."
        if fixed
        else "The two sides differ at random real matrices of the declared sizes (relative gap "
        f"{mp.nstr(gap, 3)}, confirmed at {CONFIRM_DPS} digits): this is not an identity for "
        "these declarations. It may still hold for special matrices that were not declared."
    )
    return MatrixCalculusResult(
        status=Status.NOT_VERIFIED,
        action=data.action,
        reason="not_an_identity",
        message=message,
        verification=MatrixVerification(
            method="random_real_matrices",
            points_checked=points,
            points_agreed=points - 1,
            passed=False,
            symbolic_zero=None,
            note="a disagreement confirmed at higher precision",
        ),
    )


def _agreement(
    data: MatrixCalculusInput,
    frame: Frame,
    left: _Side,
    right: _Side,
    assumptions: list[str],
    shapes: list[tuple[int, int]],
    usable: int,
    skipped: int,
    worst: mp.mpf,
    *,
    fixed: bool = False,
) -> MatrixCalculusResult:
    def tex(side: _Side) -> str:
        return mx.latex_m(side.node) if side.is_matrix else mx.latex_s(side.node)  # type: ignore[arg-type]

    left_tex, right_tex = tex(left), tex(right)
    used = sorted({n for s in (left, right) for n in frame.ctx.shapes if mx.contains(s.node, n)})
    sizes = ", ".join(f"{n} {frame.ctx.shapes[n][0]}x{frame.ctx.shapes[n][1]}" for n in used)
    notes = [
        (
            f"checked for the given entries ({sizes}) at {DPS} digits"
            if fixed
            else "checked at random real matrices of the declared sizes"
            + (f" ({sizes})" if sizes else "")
            + f", {usable} points, {DPS} digits"
        )
        + "; a transpose is a transpose, not a conjugate transpose"
    ]
    if used and all(frame.ctx.shapes[n] == (1, 1) for n in used):
        notes.append(
            "every matrix used is 1x1, so these behave as numbers: the check says nothing about "
            "larger matrices"
        )
    if skipped:
        notes.append(f"{skipped} sampled points were skipped (a singular inverse)")
    properties = [
        f"{n}: {', '.join(p)}"
        for n in used
        if (
            p := [
                label
                for label, group in (
                    ("identity", frame.identity),
                    ("diagonal", frame.diagonal - frame.identity),
                    ("orthogonal", frame.orthogonal - frame.identity),
                    ("positive definite", frame.pd),
                    ("symmetric", frame.ctx.symmetric - frame.pd - frame.diagonal),
                    ("invertible", frame.ctx.invertible - frame.pd - frame.orthogonal),
                )
                if n in group
            ]
        )
    ]
    return MatrixCalculusResult(
        status=Status.OK,
        action=data.action,
        method="identity_check",
        method_title="Equation for the given matrices"
        if fixed
        else "Identity at random matrices of the declared sizes",
        result_kind="identity",
        equation_latex=f"{left_tex} = {right_tex}",
        evaluated=False,
        structure="; ".join(properties) if properties else "generic matrices of the declared sizes",
        assumptions_used=assumptions,
        steps=[
            MatrixStep(
                method="identity_check",
                title="Left and right side as read",
                before_latex=left_tex,
                after_latex=right_tex,
                note="equal at every sampled point",
            )
        ],
        verification=MatrixVerification(
            method="random_real_matrices",
            points_checked=usable,
            points_agreed=usable,
            passed=True,
            symbolic_zero=None,
            note=f"largest relative gap {mp.nstr(worst, 2)}",
        ),
        notes=notes,
        message=(
            f"Numerically checked for the given matrices: both sides agree to {DPS} digits. "
            "A numerical check, not a proof."
            if fixed
            else "Numerically checked: both sides agree at random real matrices of the declared "
            "sizes. This is evidence for these declarations, not a proof."
        ),
    )
