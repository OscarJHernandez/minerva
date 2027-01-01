"""Plain-text expression parser.

Uses Python's `ast` module only to *parse* a tiny expression grammar; the tree is then
walked by an explicit whitelist and converted to SymPy objects through `Builder`.
No `eval`, `exec`, `compile` or `sympify` is involved, so no text from the user is ever
executed.

Accepted: numbers, names (symbols), `pi`, `E`, `I`, `+ - * / ** ^`, parentheses, and the
functions listed in `build.FUNCTIONS` (plus `sqrt` and `root(x, n)`), and the calls `re(z)`, `im(z)` and
`conjugate(z)` (`complex_parts.resolve` writes them out when the symbols inside are declared real; `re` and `im`
without an argument stay ordinary names).
"""

from __future__ import annotations

import ast
import itertools
import keyword
import re
from collections.abc import Iterable
from typing import Any

import sympy as sp

from .build import (
    COMPLEX_PARTS,
    CONSTANTS,
    FUNCTIONS,
    FUNCTIONS_2,
    FUNCTIONS_N,
    MAX_NUMERIC_RANGE,
    PIECEWISE_REFUSAL,
    SPECIAL_FUNCTIONS,
    SPECIAL_TEXT_ALIASES,
    TEXT_FUNCTION_ALIASES,
    Builder,
    JetBinding,
    NotationLog,
    RangedDenominator,
    special_function_not_read_here,
)
from .complex_parts import resolve
from .errors import LimitError, ParseError
from .models import Limits
from .notation.models import InputCode, Normalization
from .notation.transport import read_braced_exponents

_MAX_AST_DEPTH = 100

# Python reserved words that are ordinary names in mathematics (`lambda` above all). ast would refuse them as
# syntax, so they are renamed before parsing and read back as plain symbols; operators and constants stay syntax.
_KEYWORD_SYNTAX = frozenset({"and", "or", "not", "if", "else", "True", "False", "None", "in", "is"})
_KEYWORD = re.compile(
    r"(?<![A-Za-z0-9_.\\])("
    + "|".join(sorted(set(keyword.kwlist) - _KEYWORD_SYNTAX, key=len, reverse=True))
    + r")(?![A-Za-z0-9_(])"
)
_KEYWORD_SUFFIX = "_kw__"


def parse_text(
    text: str,
    assumptions: dict[str, list[str]] | None = None,
    limits: Limits | None = None,
    denominators: list[sp.Expr] | None = None,
    noncommutative: Iterable[str] = (),
    functions: dict[str, tuple[str, ...]] | None = None,
    strict_calls: bool = False,
    notation: NotationLog | None = None,
    *,
    allow_noncommutative: bool = False,
    jets: JetBinding | None = None,
    allow_sums: bool = False,
    random_variables: Iterable[str] = (),
    normalizations: list[Normalization] | None = None,
    special_functions: bool | frozenset[str] = False,
    max_numeric_range: int = MAX_NUMERIC_RANGE,
    allow_infinite_sums: bool = False,
    allow_piecewise: bool = False,
    ranged_denominators: list[RangedDenominator] | None = None,
) -> sp.Expr:
    limits = limits or Limits()
    if len(text) > limits.max_input_chars:
        raise LimitError("input is too long")
    builder = Builder(
        assumptions,
        limits,
        noncommutative,
        functions,
        strict_calls,
        notation,
        allow_noncommutative=allow_noncommutative,
        jets=jets,
        allow_sums=allow_sums,
        random_variables=random_variables,
        special_functions=special_functions,
        max_numeric_range=max_numeric_range,
        allow_infinite_sums=allow_infinite_sums,
        allow_piecewise=allow_piecewise,
    )
    builder.latex_plain_constants = False  # in text syntax E and I are the constants
    if denominators is not None:
        builder.denominators = denominators
    if ranged_denominators is not None:
        builder.ranged_denominators = ranged_denominators
    source = _KEYWORD.sub(
        lambda m: m.group(1) + _KEYWORD_SUFFIX,
        read_braced_exponents(text.strip())[0].replace("^", "**"),
    )
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        if "\\" in source:
            raise ParseError(
                "this looks like LaTeX (a backslash command): text syntax uses `*` for products and "
                "`sin(x)`, `theta_dot`; set format latex to write LaTeX",
                code=InputCode.LATEX_IN_TEXT,
                suggestions=["format latex"],
                recoverable=True,
            ) from exc
        raise _syntax_error(text, builder) from exc
    builder.text_source = (
        source  # literals are read from their own digits, never from a binary float
    )
    try:
        expr = _convert(tree.body, builder, 0)
    except ParseError as exc:
        if exc.code is not None:
            raise
        problems = _juxtaposition(text, builder)
        if not problems:
            raise
        raise _syntax_error(text, builder, problems) from exc
    builder.check_tree(expr)
    if builder.complex_parts:
        expr, change = resolve(expr)
        builder.check_tree(expr)
        if change is not None and normalizations is not None:
            normalizations.append(change)
    return expr


_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z_0-9]*)|(?P<op>\*\*|[-+*/^(),\[\]{}=<>!.:;']|\S))"
)
_CALLABLE = frozenset(
    {
        *FUNCTIONS,
        *FUNCTIONS_2,
        *FUNCTIONS_N,
        *TEXT_FUNCTION_ALIASES,
        *COMPLEX_PARTS,
        "sqrt",
        "root",
        "log",
        "Sum",
        "Product",
        "Var",
        "Cov",
        "Piecewise",
    }
)


def _tokens(text: str) -> list[tuple[str, str, int, int]]:
    """(kind, text, start, end) of every token; enough to find juxtaposed factors, not a grammar."""
    out: list[tuple[str, str, int, int]] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None or match.end() == pos:
            break
        kind = match.lastgroup or "op"
        out.append((kind, match.group(kind), match.start(kind), match.end(kind)))
        pos = match.end()
    return out


def _juxtaposition(text: str, b: Builder) -> list[tuple[str, str]]:
    """Every place a product is written without `*`, and every `[` used for grouping, as (as written, fix).

    Only called after the parse failed, so nothing that parses today is affected. A name followed by `(` is a
    call when the name is a function (built in, declared or the unknown function of a functional) or when no
    space separates them; anywhere else juxtaposition is a product the text grammar does not have.
    """
    callable_names = set(_CALLABLE) | set(b.functions)
    if b.jets is not None:
        callable_names |= set(b.jets.dependent)
    toks = _tokens(text)
    found: list[tuple[str, str]] = []
    for prev, cur in itertools.pairwise(toks):
        pk, pt, ps, pe = prev
        ck, ct, cs, ce = cur
        left_factor = pk in ("num", "name") or pt in (")", "]")
        right_factor = ck in ("num", "name") or ct == "("
        if not (left_factor and right_factor):
            continue
        if pk == "name" and ct == "(" and (pt in callable_names or pe == cs):
            # `f(x)` written without a space is meant as a call; its own error (an undeclared function) stands.
            continue
        if pk == "num" and ck == "num":
            continue
        found.append((text[ps:ce], f"{pt}*{ct}"))
    for _kind, tok, start, _end in toks:
        if tok != "[":
            continue
        before = text[:start].rstrip()
        if before and (before[-1].isalnum() or before[-1] == "_") and (b.allow_sums or b.random):
            continue  # x[i] or E[...]: a subscript where the operation reads one
        found.append(("[", "("))
    seen: set[str] = set()
    unique = []
    for written, fixed in found:
        if written not in seen:
            seen.add(written)
            unique.append((written, fixed))
    return unique


def _syntax_error(
    text: str, b: Builder, problems: list[tuple[str, str]] | None = None
) -> ParseError:
    """The error for text that is not in the grammar, with the spots to change when they can be named."""
    if problems is None:
        problems = _juxtaposition(text, b)
    if not problems:
        return ParseError(
            "could not parse the expression: text syntax is Python-like (`2*x`, `x^2`, `sin(x)`, `theta_dot`, "
            "parentheses for grouping)",
            code=InputCode.SYNTAX,
            recoverable=True,
        )
    fixes = "; ".join(
        "use ( ) for grouping instead of [ ]" if w == "[" else f"`{w}` → `{f}`" for w, f in problems
    )
    return ParseError(
        "could not parse the expression: text syntax needs `*` for every product and ( ) for grouping "
        f"({fixes})",
        code=InputCode.IMPLICIT_MULTIPLICATION,
        symbols=[w for w, _ in problems],
        suggestions=[f for _, f in problems],
        recoverable=True,
    )


def _convert(node: ast.AST, b: Builder, depth: int) -> sp.Expr:
    if depth > _MAX_AST_DEPTH:
        raise LimitError("expression is nested too deeply")
    d = depth + 1

    if isinstance(node, ast.Constant):
        value: Any = node.value
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ParseError("only numbers are allowed as literals")
        if isinstance(value, int):
            return b.integer(str(value))
        # The digits as written become an exact rational: repr(float) keeps only ~17 significant digits.
        written = ast.get_source_segment(b.text_source, node) if b.text_source else None
        if written is not None:
            written = written.replace("_", "")
        return b.decimal(written if written else repr(value))

    if isinstance(node, ast.Name):
        name = node.id.removesuffix(_KEYWORD_SUFFIX)
        if name in CONSTANTS:
            if name in {"E", "I"} and b.declares(name):
                raise ParseError(
                    f"Text syntax reserves {name} as a constant, but your assumptions declare "
                    f"{name} as a symbol. Use format latex or rename the symbol in both places.",
                    code=InputCode.AMBIGUOUS_CONSTANT,
                    symbols=[name],
                    suggestions=["format latex", f"rename {name}"],
                    recoverable=True,
                )
            return CONSTANTS[name]
        return b.symbol(name)

    if isinstance(node, ast.UnaryOp):
        operand = _convert(node.operand, b, d)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ParseError("unsupported unary operator")

    if isinstance(node, ast.BinOp):
        left = _convert(node.left, b, d)
        right = _convert(node.right, b, d)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return b.divide(left, right)
        if isinstance(node.op, ast.Pow):
            return b.power(left, right)
        raise ParseError("unsupported operator")

    if isinstance(node, ast.Subscript):
        return _subscript(node, b, d)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ParseError("unsupported function call")
        name = node.func.id
        if name in ("sum", "prod", "product") and name not in b.functions:
            raise ParseError(
                f"write {name.capitalize() if name != 'prod' else 'Product'}(…) with a capital letter, "
                "as in Sum(x[i], (i, 1, n))"
            )
        if name == "Piecewise" and name not in b.functions:
            return b.piecewise(_pieces(node, b, d))
        if b.allow_sums and name in ("Sum", "Product"):
            return _big_operator(node, b, d)
        if b.random and name in ("Var", "Cov"):
            args = [_convert(a, b, d) for a in node.args]
            if len(args) != (1 if name == "Var" else 2):
                raise ParseError(
                    f"{name} takes {'one argument' if name == 'Var' else 'two arguments'}"
                )
            return b.variance(args[0]) if name == "Var" else b.covariance(args[0], args[1])
        args = [_convert(a, b, d) for a in node.args]
        if b.jets is not None and name in b.jets.dependent:
            if args != [b.jets.symbols[b.jets.variable]]:
                raise ParseError(
                    f"{name} is a function of {b.jets.variable}: write {name}({b.jets.variable})"
                )
            return b.jets.symbols[name]
        if name in b.functions:
            return b.declared_call(name, args)
        if name in COMPLEX_PARTS:
            if len(args) != 1:
                raise ParseError(f"{name} takes exactly one argument")
            return b.complex_part(name, args[0])
        if len(args) == 1:
            reading = b.distribution_reading(name)
            if reading in ("dirac_delta", "heaviside"):
                return b.distribution_function(reading, args[0])
            if reading == "unconfirmed":
                # Placeholder so that parsing can finish: the operation asks before using it.
                return b.symbol(name) * args[0]
        if name == "sqrt" and len(args) == 1:
            return b.root(args[0])
        if name == "root" and len(args) == 2:
            if args[1] == 0:
                raise ParseError("root index cannot be zero")
            return b.root(args[0], args[1])
        if name == "log" and len(args) == 2:
            return b.log_base(args[0], args[1])
        canonical = TEXT_FUNCTION_ALIASES.get(name, name)
        if b.reads_special(name):
            return b.special(name, args)
        if SPECIAL_TEXT_ALIASES.get(name, name) in SPECIAL_FUNCTIONS:
            raise special_function_not_read_here(name)
        if b.strict_calls and (
            canonical not in FUNCTIONS
            and canonical not in FUNCTIONS_2
            and canonical not in FUNCTIONS_N
        ):
            raise ParseError(f"{name}(…) is not a known function: declare {name} as a function")
        return b.function(canonical, args)

    raise ParseError(f"unsupported syntax: {type(node).__name__}")


_COMPARE: dict[type[ast.cmpop], str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}


def _pieces(node: ast.Call, b: Builder, depth: int) -> list[tuple[sp.Expr, Any]]:
    """`Piecewise((value, condition), ..., (value, True))`, SymPy's own spelling."""
    if not b.allow_piecewise:
        raise ParseError(PIECEWISE_REFUSAL)
    out = []
    for piece in node.args:
        if not isinstance(piece, ast.Tuple) or len(piece.elts) != 2:
            raise ParseError(
                "each piece is written (value, condition), as in Piecewise((u, u < 1), (2 - u, True))"
            )
        out.append((_convert(piece.elts[0], b, depth), _condition(piece.elts[1], b, depth)))
    return out


def _condition(node: ast.AST, b: Builder, depth: int) -> Any:
    """`u < 1`, `0 <= u < 1`, `(u > 0) & (u < 1)`, `u > 0 and u < 1` or `True`."""
    if depth > _MAX_AST_DEPTH:
        raise LimitError("expression is nested too deeply")
    if isinstance(node, ast.Constant) and node.value is True:
        return sp.true
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return sp.And(*(_condition(v, b, depth + 1) for v in node.values))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return sp.And(_condition(node.left, b, depth + 1), _condition(node.right, b, depth + 1))
    if isinstance(node, ast.Compare):
        sides = [_convert(n, b, depth + 1) for n in (node.left, *node.comparators)]
        return sp.And(
            *(
                b.comparison(sides[k], _COMPARE.get(type(op), "?"), sides[k + 1])
                for k, op in enumerate(node.ops)
            )
        )
    raise ParseError(
        "the condition of a piece is a comparison of the parameter with a number (u < 1, 0 <= u < 1) or True"
    )


def _subscript(node: ast.Subscript, b: Builder, depth: int) -> sp.Expr:
    """`x[i]` (an element of indexed data) and `E[expression]` (an expectation)."""
    if not isinstance(node.value, ast.Name):
        raise ParseError("unsupported syntax: Subscript")
    name = node.value.id
    if isinstance(node.slice, ast.Slice | ast.Tuple):
        raise ParseError("an index must be a single integer expression")
    inner = _convert(node.slice, b, depth)
    if name == "E" and b.random:
        return b.expectation(inner)
    if not b.allow_sums:
        raise ParseError("unsupported syntax: Subscript")
    return b.indexed(name, inner)


def _big_operator(node: ast.Call, b: Builder, depth: int) -> sp.Expr:
    """`Sum(body, (i, a, n))`; with several limits the first one is the innermost, as in SymPy."""
    if len(node.args) < 2 or len(node.args) > 1 + 2:
        raise ParseError(
            "Sum and Product take a summand and one or two (index, lower, upper) limits"
        )
    limit_nodes = node.args[1:]
    opened: list[tuple[sp.Symbol, sp.Expr, sp.Expr]] = []
    # The outermost limit is the last one: read its bounds first, outside every scope.
    try:
        for limit in reversed(limit_nodes):
            if (
                not isinstance(limit, ast.Tuple)
                or len(limit.elts) != 3
                or not isinstance(limit.elts[0], ast.Name)
            ):
                raise ParseError("a limit is written (index, lower, upper)")
            lower = _convert(limit.elts[1], b, depth)
            upper = _convert(limit.elts[2], b, depth)
            index = b.open_sum(limit.elts[0].id, lower)
            opened.append((index, lower, upper))
        body = _convert(node.args[0], b, depth)
        kind = "sum" if node.func.id == "Sum" else "product"  # type: ignore[attr-defined]
        result = body  # `opened` holds the outermost limit first: wrap from the inside out
        for index, lower, upper in reversed(opened):
            result = b.summation(kind, result, index, lower, upper)
        return result
    finally:
        for index, _, _ in opened:
            b.close_sum(index.name)
