"""Matrix expressions with transposes, inverses, traces and determinants (the `gradient` actions).

The existing `expressions` module represents products of declared matrices as noncommutative SymPy
terms, which cannot hold `transpose`, `inv`, `tr`, `det` or `logdet` (SymPy rewrites `X * X**-1` and
`(X**T)**-1` on noncommutative symbols). Gradients therefore use a small tree of their own, read with
Python's `ast` module (never executed) from a plain-text syntax:

    +  -  *  /  **   numbers, names   tr(M) det(M) logdet(M) transpose(M) inv(M)

`*` between two matrices is the matrix product (shapes are checked), `*` with a scalar scales. A product
of matrices whose shape is 1 x 1 (a quadratic form, a trace-like block) is a scalar. Matrices are never
reordered. `logdet` is log |det| (the derivative is the same); everything is over the reals.
"""

from __future__ import annotations

import ast
import itertools
import keyword
import re
from collections.abc import Iterable
from dataclasses import dataclass

import sympy as sp

from ..errors import MinervaMathError
from ..notation.models import InputCode, InputDiagnostic

MAX_NODES = 400
MAX_POWER = 6
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
FUNCTIONS = {"tr", "det", "logdet", "transpose", "inv", "eye"}
# real functions of a scalar (`ln` is `log`): applied to a number, a scalar symbol or a 1 x 1 expression, never to a matrix
SCALAR_FUNCTIONS = {"log": "log", "ln": "log", "exp": "exp", "sqrt": "sqrt"}
# Python reserved words that are ordinary names in mathematics (`lambda` above all): read as names, never as syntax
_KEYWORD = re.compile(
    r"(?<![A-Za-z0-9_.\\])("
    + "|".join(sorted(keyword.kwlist, key=len, reverse=True))
    + r")(?![A-Za-z0-9_(])"
)
_KEYWORD_SUFFIX = "_kw__"
TRANSPOSE_HINT = (
    "^T is read as the transpose only directly after a declared matrix or vector, inv(...) or a "
    "parenthesised matrix expression, and only when T is not a declared symbol; here it is not: "
    "write transpose(m) for the transpose (a power is an integer, ^2 or ^(-1))"
)
_LATEX_WORDS = (
    (re.compile(r"\\(?:log|ln)\s*\\det\b"), "logdet"),
    (re.compile(r"\\(?:operatorname|mathrm|text)\{(tr|det|logdet|inv)\}"), r"\1"),
    (re.compile(r"\\(det|tr)\b"), r"\1"),
    (re.compile(r"\\(?:left|right)\s*(?=[()|])"), ""),
    (re.compile(r"\\cdot\b"), "*"),
)


def plain_text_form(latex: str) -> str | None:
    """A plain-text spelling of a LaTeX expression, only as a hint for the model: None unless a few closed
    rewrites (`\\log\\det`, `\\operatorname{tr}`, Greek names, `^{-1}`) leave no LaTeX behind. Never run."""
    text = latex.strip().strip("$")
    for pattern, repl in _LATEX_WORDS:
        text = pattern.sub(repl, text)
    text = re.sub(
        r"\\([A-Za-z]+)", lambda m: m.group(1) if m.group(1) in _GREEK else m.group(0), text
    )
    text = re.sub(r"\^\{(-?\d+)\}", r"^(\1)", text)
    text = re.sub(r"\^\{\s*(?:T|\\top|\\intercal)\s*\}|\^\\top|\^\\intercal", "^T", text)
    text = re.sub(r"\b([A-Za-z][A-Za-z0-9_]*)\^T\b", r"transpose(\1)", text)
    if re.search(r"[\\{}]|\^T", text) or not text:
        return None
    try:
        ast.parse(
            text.replace("^", "**"), mode="eval"
        )  # a juxtaposed product (`A^(-1)B`) is no hint
    except (SyntaxError, ValueError):
        return None
    return text


def not_plain_text_message(text: str) -> str:
    """Why a LaTeX spelling is refused by the gradient actions, with the plain-text form when it is clear."""
    hint = plain_text_form(text)
    form = f"; this one is `{hint}`" if hint else ""
    return (
        "gradient, jacobian and hessian read the plain-text syntax only, not LaTeX: write "
        "logdet(Sigma), tr(A*B), inv(S), transpose(X), x - mu" + form
    )


_JUXTAPOSITION = re.compile(r"(?<=[A-Za-z0-9_)])\s+(?=[A-Za-z(])|(?<=\))(?=[A-Za-z0-9_(])")


INDEX_NOTATION_MESSAGE = (
    "index notation (x_i, L_ii, A[i, j], sum_i, sum_j(...)) is not read: matrix_calculus reads whole-matrix "
    "expressions and never rewrites components. Whole-matrix spellings of the common cases: sum_i x_i*y_i is "
    "transpose(x)*y; sum_i x_i^2 is transpose(x)*x; sum_i L_ii is tr(L); sum_j A_ij*x_j is A*x; "
    'a diagonal matrix is declared with structure "diagonal" and written as L itself; '
    "an entry-by-entry check belongs to explicit entries in `matrices`"
)
_INDEX_LETTERS = "ijklmnpq"


def index_notation_error() -> MatrixExprError:
    return MatrixExprError(
        INDEX_NOTATION_MESSAGE,
        InputCode.INDEX_NOTATION.value,
        code=InputCode.INDEX_NOTATION,
        suggestions=("transpose(x)*y", "tr(L)", "A*x", "structure diagonal"),
    )


def is_index_name(name: str, names: Iterable[str]) -> bool:
    """`sum_i`, or a declared matrix with an index suffix of one or two index letters (`L_ii`, `x_i`, `m1_i`)."""
    base, sep, index = name.partition("_")
    if not sep or not index or len(index) > 2 or any(c not in _INDEX_LETTERS for c in index):
        return False
    return base == "sum" or base in set(names)


def looks_like_index_notation(text: str, names: Iterable[str]) -> bool:
    """Text that is index notation if it could not be read: a subscripted name, `sum_i`, `x[i]`, `sum(`."""
    declared = set(names)
    if re.search(r"[A-Za-z0-9_)]\s*\[", text) or re.search(r"(?<![A-Za-z0-9_])sum\s*\(", text):
        return True
    return any(
        w not in declared and is_index_name(w, declared)
        for w in re.findall(r"[A-Za-z][A-Za-z0-9]*_[A-Za-z]+", text)
    )


def unreadable_message(text: str, names: Iterable[str] = ()) -> str:
    """Why plain text could not be read, with the spelling that would be when the fix is one `*` per product
    (`w^T A w`), the transpose written as `transpose(...)`. A hint only: the corrected text is never run here."""
    from .transpose_notation import (
        read_transpose,
    )  # local import: it needs nothing from this module

    hint: str | None = None
    guess = _JUXTAPOSITION.sub("*", text.strip())
    guess = read_transpose(guess, set(names))[0]
    if guess != text.strip():
        try:
            ast.parse(
                _KEYWORD.sub(lambda m: m.group(1) + _KEYWORD_SUFFIX, guess).replace("^", "**"),
                mode="eval",
            )
            hint = guess
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            hint = None
    base = "could not read the expression: write every product with `*` (A*B, never A B or A(B))"
    return base + (f"; this one would be `{hint}`" if hint else "")


class MatrixExprError(MinervaMathError):
    """The expression cannot be read, or breaks a shape or declaration rule (`reason` is a code).

    A refusal that has a typed `code` (and the user's `symbols` and the spellings to `suggestions` send) is
    returned with an `InputDiagnostic`: nothing is rewritten for the caller."""

    def __init__(
        self,
        message: str,
        reason: str = "parse_error",
        *,
        code: InputCode | None = None,
        symbols: Iterable[str] = (),
        suggestions: Iterable[str] = (),
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.code = code
        self.symbols = list(symbols)
        self.suggestions = list(suggestions)

    def diagnostic(self, field: str = "latex") -> InputDiagnostic | None:
        if self.code is None:
            return None
        return InputDiagnostic(
            code=self.code,
            field=field,
            symbols=self.symbols,
            suggestions=self.suggestions,
            recoverable=True,
        )


# --------------------------------------------------------------------------- nodes


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class T:
    arg: MNode


@dataclass(frozen=True)
class Inv:
    arg: MNode


@dataclass(frozen=True)
class Prod:
    factors: tuple[MNode, ...]


@dataclass(frozen=True)
class Add:
    terms: tuple[MNode, ...]


@dataclass(frozen=True)
class Scale:
    coeff: SNode
    arg: MNode


@dataclass(frozen=True)
class Ident:
    size: int


@dataclass(frozen=True)
class DiagPart:
    arg: MNode


@dataclass(frozen=True)
class Num:
    value: sp.Rational


@dataclass(frozen=True)
class Sym:
    name: str


@dataclass(frozen=True)
class Tr:
    arg: MNode


@dataclass(frozen=True)
class Det:
    arg: MNode


@dataclass(frozen=True)
class LogDet:
    arg: MNode


@dataclass(frozen=True)
class AsScalar:
    """A matrix product whose shape is 1 x 1, used as a scalar."""

    arg: MNode


@dataclass(frozen=True)
class SAdd:
    terms: tuple[SNode, ...]


@dataclass(frozen=True)
class SMul:
    factors: tuple[SNode, ...]


@dataclass(frozen=True)
class SPow:
    base: SNode
    exponent: int


@dataclass(frozen=True)
class SFun:
    """`log`, `exp` or `sqrt` of a scalar, over the reals: where the argument is outside the domain
    (`log` of a value <= 0, `sqrt` of a negative) the point is skipped by every check, never counted."""

    name: str
    arg: SNode


MNode = Var | T | Inv | Prod | Add | Scale | Ident | DiagPart
SNode = Num | Sym | Tr | Det | LogDet | AsScalar | SAdd | SMul | SPow | SFun
ONE = Num(sp.Integer(1))
ZERO = Num(sp.Integer(0))
MINUS_ONE = Num(sp.Integer(-1))


@dataclass(frozen=True)
class Context:
    """Declared matrices: shapes and the properties the user stated or the entries show."""

    shapes: dict[str, tuple[int, int]]
    invertible: frozenset[str] = frozenset()
    symmetric: frozenset[str] = frozenset()


# --------------------------------------------------------------------------- constructors


def s_mul(*factors: SNode) -> SNode:
    flat: list[SNode] = []
    value = sp.Integer(1)
    for f in factors:
        for g in f.factors if isinstance(f, SMul) else (f,):
            if isinstance(g, Num):
                value = value * g.value
            else:
                flat.append(g)
    if value == 0:
        return ZERO
    if value != 1 or not flat:
        flat.insert(0, Num(value))
    return flat[0] if len(flat) == 1 else SMul(tuple(flat))


def s_add(*terms: SNode) -> SNode:
    flat = [g for t in terms for g in (t.terms if isinstance(t, SAdd) else (t,))]
    return flat[0] if len(flat) == 1 else SAdd(tuple(flat))


def s_pow(base: SNode, exponent: int) -> SNode:
    if exponent == 0:
        return ONE
    if exponent == 1:
        return base
    if isinstance(base, Num):
        if base.value == 0 and exponent < 0:
            raise MatrixExprError("division by zero")
        return Num(sp.Rational(base.value) ** exponent)
    return SPow(base, exponent)


def m_prod(*factors: MNode) -> MNode:
    flat = [g for f in factors for g in (f.factors if isinstance(f, Prod) else (f,))]
    return flat[0] if len(flat) == 1 else Prod(tuple(flat))


def m_add(*terms: MNode) -> MNode:
    flat = [g for t in terms for g in (t.terms if isinstance(t, Add) else (t,))]
    return flat[0] if len(flat) == 1 else Add(tuple(flat))


def m_scale(coeff: SNode, arg: MNode) -> MNode:
    if coeff == ONE:
        return arg
    if isinstance(arg, Scale):
        return Scale(s_mul(coeff, arg.coeff), arg.arg)
    return Scale(coeff, arg)


# --------------------------------------------------------------------------- shapes


def shape_of(m: MNode, ctx: Context) -> tuple[int, int]:
    match m:
        case Var(name):
            return ctx.shapes[name]
        case T(arg):
            r, c = shape_of(arg, ctx)
            return c, r
        case Inv(arg) | DiagPart(arg):
            return shape_of(arg, ctx)
        case Ident(size):
            return size, size
        case Scale(_, arg):
            return shape_of(arg, ctx)
        case Prod(factors):
            shapes = [shape_of(f, ctx) for f in factors]
            for (_, c), (r, _) in itertools.pairwise(shapes):
                if c != r:
                    raise MatrixExprError(f"shapes do not match in a product: {shapes}")
            return shapes[0][0], shapes[-1][1]
        case Add(terms):
            shapes = [shape_of(t, ctx) for t in terms]
            if len(set(shapes)) != 1:
                raise MatrixExprError(f"shapes do not match in a sum: {shapes}")
            return shapes[0]
    raise MatrixExprError("unsupported matrix expression")


def _is_scalar_block(shape: tuple[int, int]) -> bool:
    return shape == (1, 1)


def group_chain(factors: list[MNode], ctx: Context) -> tuple[list[SNode], list[MNode]]:
    """Split a flat chain of matrices into scalar blocks (1 x 1 sub-products) and a conformable chain.

    A block may be one factor: a declared 1 x 1 matrix (`beta`) in `beta*transpose(X)*X` scales, it is not a
    link of the chain. This is tried only when the chain is not conformable as written, the grouping with
    the fewest scalar blocks must be unique, and a product whose shapes match no grouping is still refused."""
    shapes = [shape_of(f, ctx) for f in factors]
    k = len(factors)

    def conformable(lo: int, hi: int) -> bool:
        return all(shapes[i][1] == shapes[i + 1][0] for i in range(lo, hi - 1))

    if conformable(0, k):
        return [], factors

    def removals(pos: int) -> list[list[tuple[int, int]]]:
        if pos >= k:
            return [[]]
        out = removals(pos + 1)
        for hi in range(pos + 1, k + 1):
            if conformable(pos, hi) and (shapes[pos][0], shapes[hi - 1][1]) == (1, 1):
                out += [[(pos, hi), *rest] for rest in removals(hi)]
        return out

    valid: list[tuple[list[tuple[int, int]], list[int]]] = []
    for removed in removals(0):
        kept = [i for i in range(k) if not any(a <= i < b for a, b in removed)]
        if all(shapes[kept[j]][1] == shapes[kept[j + 1]][0] for j in range(len(kept) - 1)):
            valid.append((removed, kept))
    if not valid:
        raise MatrixExprError(
            "the shapes in this product do not match: " + " * ".join(f"{r}x{c}" for r, c in shapes)
        )
    fewest = min(len(r) for r, _ in valid)
    best = [v for v in valid if len(v[0]) == fewest]
    if len(best) > 1:
        raise MatrixExprError(
            "this product can be grouped in more than one way (a 1x1 block could be a scalar "
            "factor in several places); add parentheses or split it"
        )
    removed, kept = best[0]
    return [AsScalar(m_prod(*factors[a:b])) for a, b in removed], [factors[i] for i in kept]


# --------------------------------------------------------------------------- parsing


def parse(text: str, ctx: Context) -> MNode | SNode:
    """Read an expression. Names that are not declared matrices are scalar symbols."""
    if len(text) > 2000:
        raise MatrixExprError("the expression is too long", "resource_limit")
    protected = _KEYWORD.sub(lambda m: m.group(1) + _KEYWORD_SUFFIX, text.strip())
    try:
        tree = ast.parse(protected.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        if "\\" in text or "{" in text:
            raise MatrixExprError(
                not_plain_text_message(text),
                code=InputCode.LATEX_IN_TEXT,
                suggestions=("send the plain-text syntax: inv(A), transpose(B), tr(M), logdet(S)",),
            ) from exc
        if looks_like_index_notation(text, ctx.shapes):
            raise index_notation_error() from exc
        raise MatrixExprError(
            unreadable_message(text, ctx.shapes),
            code=InputCode.IMPLICIT_MULTIPLICATION,
            suggestions=("write every product with `*`",),
        ) from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise MatrixExprError("the expression is too large", "resource_limit")
    return _convert(tree.body, ctx)


def _operands(node: ast.expr, out: list[ast.expr]) -> None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        _operands(node.left, out)
        _operands(node.right, out)
    else:
        out.append(node)


def _convert(node: ast.expr, ctx: Context) -> MNode | SNode:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise MatrixExprError("only numbers are allowed as literals")
        return Num(sp.Rational(str(node.value)))
    if isinstance(node, ast.Name):
        name = node.id.removesuffix(_KEYWORD_SUFFIX)
        if name == "e":
            if name in ctx.shapes:
                raise MatrixExprError("e denotes Euler's number; choose another matrix name")
            return SFun("exp", ONE)
        if name in FUNCTIONS or not _NAME.match(name):
            raise MatrixExprError(f"{name!r} is a function name here; write {name}(…)")
        if name not in ctx.shapes and is_index_name(name, ctx.shapes):
            raise index_notation_error()
        return Var(name) if name in ctx.shapes else Sym(name)
    if isinstance(node, ast.Subscript):
        raise index_notation_error()
    if isinstance(node, ast.Attribute):
        raise MatrixExprError(
            f"`.{node.attr}` is not read: attributes of other languages are not matrix syntax here. "
            "The transpose is transpose(X) (X.T and X^T of a declared matrix are read as it), the inverse "
            "inv(X) or X^(-1), the trace tr(X), the determinant det(X), log|det X| logdet(X), the "
            "identity eye(n)",
            InputCode.MATRIX_ATTRIBUTE_UNSUPPORTED.value,
            code=InputCode.MATRIX_ATTRIBUTE_UNSUPPORTED,
            symbols=(node.attr,),
            suggestions=("transpose(X)", "inv(X)", "tr(X)", "det(X)", "logdet(X)", "eye(n)"),
        )
    if isinstance(node, ast.UnaryOp):
        operand = _convert(node.operand, ctx)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return _scale(MINUS_ONE, operand)
        raise MatrixExprError("unsupported unary operator")
    if isinstance(node, ast.BinOp):
        return _binary(node, ctx)
    if isinstance(node, ast.Call):
        return _call(node, ctx)
    raise MatrixExprError(f"unsupported syntax: {type(node).__name__}")


def _scale(coeff: SNode, operand: MNode | SNode) -> MNode | SNode:
    if _is_s(operand):
        return s_mul(coeff, operand)  # type: ignore[arg-type]
    return m_scale(coeff, operand)  # type: ignore[arg-type]


def _is_s(node: object) -> bool:
    return isinstance(node, Num | Sym | Tr | Det | LogDet | AsScalar | SAdd | SMul | SPow | SFun)


def _binary(node: ast.BinOp, ctx: Context) -> MNode | SNode:
    op = node.op
    if isinstance(op, ast.Pow) and isinstance(node.left, ast.Name) and node.left.id == "e":
        if "e" in ctx.shapes:
            raise MatrixExprError("e denotes Euler's number; choose another matrix name")
        return _scalar_function("exp", "exp", _convert(node.right, ctx), ctx)
    if isinstance(op, ast.Mult):
        parts: list[ast.expr] = []
        _operands(node, parts)
        return _product([_convert(p, ctx) for p in parts], ctx)
    left, right = _convert(node.left, ctx), _convert(node.right, ctx)
    if isinstance(op, ast.Add | ast.Sub):
        sign = ONE if isinstance(op, ast.Add) else MINUS_ONE
        right = _scale(sign, right) if sign != ONE else right
        if _is_s(left) != _is_s(right):
            # a 1 x 1 product (a quadratic form, H Q H^T) plus a declared 1 x 1 matrix (R): both are one number
            scalar, other = (left, right) if _is_s(left) else (right, left)
            if shape_of(other, ctx) == (1, 1):  # type: ignore[arg-type]
                other = AsScalar(other)  # type: ignore[arg-type]
                left, right = (scalar, other) if _is_s(left) else (other, scalar)
        if _is_s(left) and _is_s(right):
            return s_add(left, right)  # type: ignore[arg-type]
        if _is_s(left) or _is_s(right):
            scalar, other = (left, right) if _is_s(left) else (right, left)
            rows, cols = shape_of(other, ctx)  # type: ignore[arg-type]
            raise MatrixExprError(
                f"a scalar and a matrix cannot be added: {text_s(scalar)} is a scalar (a 1x1 "  # type: ignore[arg-type]
                f"expression or a number) but {text_m(other)} is {rows}x{cols}"  # type: ignore[arg-type]
                + "; check that each declared matrix has the size its role needs",
                InputCode.MATRIX_SHAPES_DIFFER.value,
                code=InputCode.MATRIX_SHAPES_DIFFER,
                suggestions=("declare each matrix with the size its role needs",),
            )
        if shape_of(left, ctx) != shape_of(right, ctx):  # type: ignore[arg-type]
            raise MatrixExprError(
                "the matrices in a sum have different shapes: "
                f"{_shape_text(left, ctx)} and {_shape_text(right, ctx)}; both terms must be the same "
                "size. A vector is a matrix with one column: declare it in `matrices` with rows n and "
                'cols 1 (for example {"name": "mu", "rows": 3, "cols": 1}), and check that each name '
                "has the size its role needs",
                InputCode.MATRIX_SHAPES_DIFFER.value,
                code=InputCode.MATRIX_SHAPES_DIFFER,
                suggestions=("declare a vector with cols 1",),
            )
        return m_add(left, right)  # type: ignore[arg-type]
    if isinstance(op, ast.Div):
        if not _is_s(right):
            raise MatrixExprError("division by a matrix: write inv(M) and mind the order")
        return _scale(s_pow(right, -1), left)  # type: ignore[arg-type]
    if isinstance(op, ast.Pow):
        if isinstance(node.right, ast.Name) and node.right.id == "T":
            raise MatrixExprError(TRANSPOSE_HINT)
        if not isinstance(right, Num) or right.value.q != 1:
            raise MatrixExprError("only integer powers are supported")
        k = int(right.value.p)
        if _is_s(left):
            return s_pow(left, k)  # type: ignore[arg-type]
        if k == -1:
            return _inverse(left, ctx)  # type: ignore[arg-type]
        if not 1 <= k <= MAX_POWER:
            raise MatrixExprError(f"a matrix power is between 1 and {MAX_POWER}, or -1")
        return _product([left] * k, ctx)
    raise MatrixExprError("unsupported operator")


def _shape_text(node: MNode | SNode, ctx: Context) -> str:
    rows, cols = shape_of(node, ctx)  # type: ignore[arg-type]
    return f"{text_m(node)} is {rows}x{cols}"  # type: ignore[arg-type]


def _from_matrices(node: MNode | SNode) -> bool:
    """A scalar that is a 1 x 1 matrix expression somewhere in it (not a number or a named scalar)."""
    return any(isinstance(n, AsScalar | Tr | Det | LogDet) for n in _nodes(node))


def _nodes(node: object):  # type: ignore[no-untyped-def]
    yield node
    match node:
        case T(a) | Inv(a) | DiagPart(a) | Tr(a) | Det(a) | LogDet(a) | AsScalar(a):
            yield from _nodes(a)
        case Prod(fs) | SMul(fs) | Add(fs) | SAdd(fs):
            for f in fs:
                yield from _nodes(f)
        case Scale(c, a):
            yield from _nodes(c)
            yield from _nodes(a)
        case SPow(b, _):
            yield from _nodes(b)
        case SFun(_, a):
            yield from _nodes(a)


def _inverse(m: MNode, ctx: Context) -> MNode:
    rows, cols = shape_of(m, ctx)
    if rows != cols:
        raise MatrixExprError("the inverse of a non-square matrix")
    return Inv(m)


_SUPPORTED_CALLS = (
    "the functions read here are tr(A), det(A), logdet(A), transpose(A), inv(A), eye(n) and, of a scalar, "
    "log, exp and sqrt, each with one argument"
)


def _call_error(node: ast.Call) -> MatrixExprError:
    """Which call could not be read and how to write it: never a bare "unsupported function call"."""
    func = node.func
    if isinstance(func, ast.Attribute):
        # `A.trace()` or `np.trace(A)`: the matrix is the argument when there is one, else the owner
        target = ast.unparse(node.args[0]) if node.args else ast.unparse(func.value)
        call = f"{ast.unparse(func.value)}.{func.attr}(...)"
        if func.attr in {"dot", "matmul", "__matmul__"}:
            hint = "write the product with *, and transpose(x)*y for an inner product"
        elif func.attr in {"trace", "det", "inv", "transpose", "T"}:
            word = {"trace": "tr", "T": "transpose"}.get(func.attr, func.attr)
            hint = f"write {word}({target})"
        else:
            hint = _SUPPORTED_CALLS
        return MatrixExprError(f"a method call {call} is not read: {hint}")
    name = func.id if isinstance(func, ast.Name) else ast.unparse(func)
    if node.keywords:
        return MatrixExprError(
            f"{name}(...) with a keyword argument is not read: {_SUPPORTED_CALLS}"
        )
    if isinstance(func, ast.Name) and name in FUNCTIONS | set(SCALAR_FUNCTIONS):
        inside = (
            f"; for a product inside it write {name}(A*B)" if name in FUNCTIONS - {"eye"} else ""
        )
        return MatrixExprError(
            f"{name} takes exactly one argument, {len(node.args)} were given{inside}"
        )
    return MatrixExprError(
        f"{name}(...) with {len(node.args)} arguments is not read: {_SUPPORTED_CALLS}"
    )


def _call(node: ast.Call, ctx: Context) -> MNode | SNode:
    if not isinstance(node.func, ast.Name) or node.keywords or len(node.args) != 1:
        raise _call_error(node)
    name = node.func.id
    if name in SCALAR_FUNCTIONS:
        return _scalar_function(SCALAR_FUNCTIONS[name], name, _convert(node.args[0], ctx), ctx)
    if name not in FUNCTIONS:
        if name == "sum" or name.startswith(("sum_", "prod_")):
            raise index_notation_error()
        raise MatrixExprError(f"unsupported function {name!r}: {_SUPPORTED_CALLS}")
    if name == "eye":
        size = node.args[0]
        if not (
            isinstance(size, ast.Constant) and type(size.value) is int and 1 <= size.value <= 8
        ):
            raise MatrixExprError(
                "eye(n) is the n x n identity matrix: n is a whole number from 1 to 8"
            )
        return Ident(size.value)
    arg = _convert(node.args[0], ctx)
    if _is_s(arg) and _from_matrices(arg) and name in {"inv", "transpose", "tr", "det"}:
        # a 1 x 1 matrix expression is a number: its inverse is the reciprocal, its transpose, trace and det itself
        return s_pow(arg, -1) if name == "inv" else arg  # type: ignore[arg-type]
    if _is_s(arg):
        raise MatrixExprError(f"{name} needs a matrix")
    m: MNode = arg  # type: ignore[assignment]
    rows, cols = shape_of(m, ctx)
    if name == "transpose":
        return T(m)
    if name == "inv":
        return _inverse(m, ctx)
    if rows != cols:
        raise MatrixExprError(f"{name} needs a square matrix, not {rows}x{cols}")
    if name == "tr":
        return Tr(m)
    return Det(m) if name == "det" else LogDet(m)


def _scalar_function(canonical: str, written: str, arg: MNode | SNode, ctx: Context) -> SNode:
    """`log`, `exp`, `sqrt` of a scalar; a 1 x 1 matrix expression is a number, any other matrix is refused."""
    if not _is_s(arg):
        shape = shape_of(arg, ctx)  # type: ignore[arg-type]
        if shape != (1, 1):
            raise MatrixExprError(
                f"{written} needs a scalar (a number, a scalar symbol or a 1x1 expression): its argument "
                f"{text_m(arg)} is {shape[0]}x{shape[1]}, and the matrix {written} is not supported "  # type: ignore[arg-type]
                "(for log |det X| write logdet(X))"
            )
        arg = AsScalar(arg)  # type: ignore[arg-type]
    return SFun(canonical, arg)  # type: ignore[arg-type]


def _product(parts: list[MNode | SNode], ctx: Context) -> MNode | SNode:
    scalars = [p for p in parts if _is_s(p)]
    matrices = [p for p in parts if not _is_s(p)]
    coeffs: list[SNode] = list(scalars)  # type: ignore[arg-type]
    if not matrices:
        return s_mul(*coeffs)
    blocks, chain = group_chain(matrices, ctx)  # type: ignore[arg-type]
    coeffs += blocks
    scalar = s_mul(*coeffs) if coeffs else ONE
    if not chain:
        return scalar
    result = m_prod(*chain)
    if len(matrices) > 1 and shape_of(result, ctx) == (1, 1):
        return s_mul(scalar, AsScalar(result))
    return m_scale(scalar, result)


# --------------------------------------------------------------------------- properties


def contains(node: MNode | SNode, name: str) -> bool:
    match node:
        case Var(n):
            return n == name
        case T(a) | Inv(a) | DiagPart(a) | Tr(a) | Det(a) | LogDet(a) | AsScalar(a):
            return contains(a, name)
        case Prod(fs) | SMul(fs):
            return any(contains(f, name) for f in fs)
        case Add(ts) | SAdd(ts):
            return any(contains(t, name) for t in ts)
        case Scale(c, a):
            return contains(c, name) or contains(a, name)
        case SPow(b, _) | SFun(_, b):
            return contains(b, name)
    return False


def scalar_symbols(node: MNode | SNode) -> set[str]:
    match node:
        case Sym(n):
            return {n}
        case T(a) | Inv(a) | DiagPart(a) | Tr(a) | Det(a) | LogDet(a) | AsScalar(a):
            return scalar_symbols(a)
        case Prod(fs) | SMul(fs) | Add(fs) | SAdd(fs):
            return set().union(*[scalar_symbols(f) for f in fs])
        case Scale(c, a):
            return scalar_symbols(c) | scalar_symbols(a)
        case SPow(b, _) | SFun(_, b):
            return scalar_symbols(b)
    return set()


def known_invertible(m: MNode, ctx: Context) -> bool:
    """Invertibility that follows from the declarations (atoms) and from closure under *, ^T, ^-1."""
    match m:
        case Var(n):
            return n in ctx.invertible
        case T(a) | Inv(a):
            return known_invertible(a, ctx)
        case Prod(fs):
            return all(known_invertible(f, ctx) for f in fs)
        case Scale(Num(v), a):
            return v != 0 and known_invertible(a, ctx)
        case Ident():
            return True
    return False


def atoms_needing_declaration(m: MNode, ctx: Context) -> list[str]:
    """Matrix atoms whose inverse is taken but which are not declared invertible."""
    match m:
        case Var(n):
            return [] if n in ctx.invertible else [n]
        case T(a) | Inv(a):
            return atoms_needing_declaration(a, ctx)
        case Prod(fs):
            return [n for f in fs for n in atoms_needing_declaration(f, ctx)]
        case Scale(_, a):
            return atoms_needing_declaration(a, ctx)
    return []


# --------------------------------------------------------------------------- tidying


def _symmetric(m: MNode, ctx: Context) -> bool:
    return tidy(T(m), ctx) == tidy(m, ctx)


def tidy(m: MNode, ctx: Context) -> MNode:
    """Push transposes inward, drop what is symmetric by declaration, merge like terms."""
    match m:
        case Var() | Ident():
            return m
        case T(a):
            a = tidy(a, ctx)
            return _transpose(a, ctx)
        case Inv(a):
            return Inv(tidy(a, ctx))
        case DiagPart(a):
            return DiagPart(tidy(a, ctx))
        case Scale(c, a):
            inner = tidy(a, ctx)
            if isinstance(c, Num) and isinstance(inner, Add):
                return _merge([m_scale(c, t) for t in inner.terms])
            return m_scale(c, inner)
        case Prod(fs):
            items = [tidy(f, ctx) for f in fs]
            coeff: SNode = ONE
            flat: list[MNode] = []
            for it in items:
                while isinstance(it, Scale):
                    coeff = s_mul(coeff, it.coeff)
                    it = it.arg
                flat.extend(it.factors if isinstance(it, Prod) else [it])
            return m_scale(coeff, m_prod(*flat))
        case Add(ts):
            return _merge([tidy(t, ctx) for t in ts])
    return m


def _transpose(a: MNode, ctx: Context) -> MNode:
    match a:
        case Var(n):
            return a if n in ctx.symmetric else T(a)
        case Ident():
            return a
        case T(b):
            return b
        case Inv(b):
            return a if _symmetric(b, ctx) else T(a)
        case Scale(c, b):
            return m_scale(c, _transpose(b, ctx))
        case Prod(fs):
            return m_prod(*[_transpose(f, ctx) for f in reversed(fs)])
        case Add(ts):
            return _merge([_transpose(t, ctx) for t in ts])
        case DiagPart():
            return a
    return T(a)


def _merge(terms: list[MNode]) -> MNode:
    """Sum like terms: c1 * M + c2 * M = (c1 + c2) * M, with numeric coefficients."""
    order: list[MNode] = []
    numbers: dict[MNode, sp.Rational] = {}
    others: list[MNode] = []
    for t in terms:
        for u in t.terms if isinstance(t, Add) else (t,):
            coeff, body = (u.coeff, u.arg) if isinstance(u, Scale) else (ONE, u)
            if isinstance(coeff, Num):
                if body not in numbers:
                    order.append(body)
                    numbers[body] = sp.Integer(0)
                numbers[body] = numbers[body] + coeff.value
            else:
                others.append(u)
    merged = [m_scale(Num(numbers[b]), b) for b in order if numbers[b] != 0]
    result = merged + others
    if not result:
        raise MatrixExprError("the result is identically zero", "identically_zero")
    return m_add(*result)


# --------------------------------------------------------------------------- rendering (text)


def _num_text(v: sp.Rational) -> str:
    return str(v.p) if v.q == 1 else f"{v.p}/{v.q}"


def text_s(s: SNode, ctx: Context | None = None) -> str:
    match s:
        case Num(v):
            return _num_text(v)
        case Sym(n):
            return n
        case Tr(a):
            return f"tr({text_m(a)})"
        case Det(a):
            return f"det({text_m(a)})"
        case LogDet(a):
            return f"logdet({text_m(a)})"
        case AsScalar(a):
            return f"({text_m(a)})"
        case SAdd(ts):
            return _signed([text_s_signed(t) for t in ts])
        case SMul(fs):
            return "*".join(
                text_s(f) if k == 0 and not isinstance(f, SAdd) else _paren_s(f)
                for k, f in enumerate(fs)
            )
        case SPow(b, k):
            return f"{_paren_s(b)}**{k}" if k >= 0 else f"{_paren_s(b)}**({k})"
        case SFun(name, a):
            return f"{name}({text_s(a)})"
    raise MatrixExprError("cannot print this scalar")


def text_s_signed(s: SNode) -> tuple[bool, str]:
    """(negative, text of the absolute term) for printing a sum."""
    if isinstance(s, Num) and s.value < 0:
        return True, text_s(Num(-s.value))
    if isinstance(s, SMul) and isinstance(s.factors[0], Num) and s.factors[0].value < 0:
        return True, text_s(s_mul(Num(-s.factors[0].value), *s.factors[1:]))
    return False, text_s(s)


def _signed(parts: list[tuple[bool, str]]) -> str:
    out = ""
    for k, (negative, body) in enumerate(parts):
        out += (
            (f"-{body}" if negative else body)
            if k == 0
            else (f" - {body}" if negative else f" + {body}")
        )
    return out


def _paren_s(s: SNode) -> str:
    text = text_s(s)
    if isinstance(s, SAdd) or (isinstance(s, Num) and (s.value.q != 1 or s.value < 0)):
        return f"({text})"
    return text


def text_m(m: MNode) -> str:
    match m:
        case Var(n):
            return n
        case T(a):
            return f"transpose({text_m(a)})"
        case Inv(a):
            return f"inv({text_m(a)})"
        case Ident(n):
            return f"eye({n})"
        case DiagPart(a):
            return f"diagpart({text_m(a)})"
        case Prod(fs):
            return "*".join(_paren_m(f) for f in fs)
        case Scale(c, a):
            if c == MINUS_ONE:
                return f"-{_paren_m(a)}"
            lead = _num_text(c.value) if isinstance(c, Num) else _paren_s(c)
            return f"{lead}*{_paren_m(a)}"
        case Add(ts):
            out = ""
            for k, t in enumerate(ts):
                coeff = t.coeff if isinstance(t, Scale) else ONE
                negative = isinstance(coeff, Num) and coeff.value < 0
                body = text_m(m_scale(Num(-coeff.value), t.arg)) if negative else text_m(t)  # type: ignore[union-attr]
                if k == 0:
                    out = f"-{body}" if negative else body
                else:
                    out += f" - {body}" if negative else f" + {body}"
            return out
    raise MatrixExprError("cannot print this matrix")


def _paren_m(m: MNode) -> str:
    text = text_m(m)
    return f"({text})" if isinstance(m, Add | Scale) else text


# --------------------------------------------------------------------------- rendering (LaTeX)

_GREEK = {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Sigma", "Phi", "Psi", "Omega",
}  # fmt: skip


def _name_latex(name: str) -> str:
    return rf"\{name}" if name in _GREEK else name


def _negate(s: SNode) -> SNode:
    return s_mul(MINUS_ONE, s)


def latex_s(s: SNode) -> str:
    match s:
        case Num(v):
            if v.q == 1:
                return str(v.p)
            sign = "-" if v < 0 else ""
            return rf"{sign}\frac{{{abs(v.p)}}}{{{v.q}}}"
        case Sym(n):
            return _name_latex(n)
        case Tr(a):
            return rf"\operatorname{{tr}}\left({latex_m(a)}\right)"
        case Det(a):
            return rf"\det\left({latex_m(a)}\right)"
        case LogDet(a):
            return rf"\log\left|\det\left({latex_m(a)}\right)\right|"
        case AsScalar(a):
            return latex_m(a)
        case SAdd(ts):
            out = ""
            for k, t in enumerate(ts):
                negative, _ = text_s_signed(t)
                tex = latex_s(t if not negative else _negate(t))
                out += (
                    (f"-{tex}" if negative else tex)
                    if k == 0
                    else (f" - {tex}" if negative else f" + {tex}")
                )
            return out
        case SMul(fs):
            return " ".join(
                rf"\left({latex_s(f)}\right)" if isinstance(f, SAdd) else latex_s(f) for f in fs
            )
        case SPow(b, k):
            return rf"\left({latex_s(b)}\right)^{{{k}}}"
        case SFun(name, a):
            if name == "exp":
                return rf"\exp\left({latex_s(a)}\right)"
            if name == "sqrt":
                return rf"\sqrt{{{latex_s(a)}}}"
            return rf"\log\left({latex_s(a)}\right)"
    raise MatrixExprError("cannot print this scalar")


def _latex_base(m: MNode) -> str:
    return latex_m(m) if isinstance(m, Var) else rf"\left({latex_m(m)}\right)"


def latex_m(m: MNode) -> str:
    match m:
        case Var(n):
            return _name_latex(n)
        case T(a):
            return rf"{_latex_base(a)}^{{\top}}"
        case Inv(a):
            return rf"{_latex_base(a)}^{{-1}}"
        case Ident(n):
            return rf"I_{{{n}}}"
        case DiagPart(a):
            return rf"\operatorname{{diag}}\left({latex_m(a)}\right)"
        case Prod(fs):
            return " ".join(
                rf"\left({latex_m(f)}\right)" if isinstance(f, Add | Scale) else latex_m(f)
                for f in fs
            )
        case Scale(c, a):
            if c == MINUS_ONE:
                return rf"-{_latex_factor(a)}"
            return rf"{latex_s(c)} {_latex_factor(a)}"
        case Add(ts):
            out = ""
            for k, t in enumerate(ts):
                coeff = t.coeff if isinstance(t, Scale) else ONE
                negative = isinstance(coeff, Num) and coeff.value < 0
                body = latex_m(m_scale(Num(-coeff.value), t.arg)) if negative else latex_m(t)  # type: ignore[union-attr]
                out += (
                    (f"- {body}" if negative else body)
                    if k == 0
                    else (f" - {body}" if negative else f" + {body}")
                )
            return out
    raise MatrixExprError("cannot print this matrix")


def _latex_factor(m: MNode) -> str:
    return rf"\left({latex_m(m)}\right)" if isinstance(m, Add) else latex_m(m)


def prettify(m: MNode, ctx: Context) -> MNode:
    """Print `(x - mu) * transpose(x - mu)` instead of `(x - mu) * (transpose(x) - transpose(mu))`."""
    match m:
        case Prod(fs):
            out: list[MNode] = []
            for f in map(lambda g: prettify(g, ctx), fs):
                if isinstance(f, Add):
                    for earlier in out:
                        if isinstance(earlier, Add) and tidy(T(earlier), ctx) == f:
                            f = T(earlier)
                            break
                out.append(f)
            return m_prod(*out)
        case Add(ts):
            return m_add(*[prettify(t, ctx) for t in ts])
        case Scale(c, a):
            return m_scale(c, prettify(a, ctx))
        case T(a):
            return T(prettify(a, ctx))
        case Inv(a):
            return Inv(prettify(a, ctx))
        case DiagPart(a):
            return DiagPart(prettify(a, ctx))
    return m
