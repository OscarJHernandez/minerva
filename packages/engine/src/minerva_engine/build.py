"""Guarded construction of SymPy expressions.

Both parsers (plain text and LaTeX) build trees exclusively through this module, so the
function whitelist and the magnitude guards live in one place. Nothing here evaluates
user text as Python.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from .errors import LimitError, ParseError, RangeNotProvable, UnsupportedInput
from .indexed.guard import SUMS_REFUSAL
from .indexed.randoms import Covariance, Expectation, Variance
from .models import ALLOWED_ASSUMPTIONS, SYMBOL_NAME_MAX, Limits
from .notation.models import InputCode

# Whitelisted functions: canonical name -> constructor taking one argument.
FUNCTIONS: dict[str, Callable[[sp.Expr], sp.Expr]] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "coth": sp.coth,
    "arcsinh": sp.asinh,
    "arccosh": sp.acosh,
    "arctanh": sp.atanh,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "abs": sp.Abs,
    "gamma": sp.gamma,
    "factorial": sp.factorial,
    "factorial2": sp.factorial2,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "sign": sp.sign,
    # Distributions: only the `distribution` operation may work with these (see distributions/).
    "DiracDelta": sp.DiracDelta,
    "Heaviside": sp.Heaviside,
}

# Whitelisted functions of two arguments (`\\binom{n}{k}`, `\\operatorname{B}(a, b)`, `binomial(n, k)`): name -> constructor.
# `Beta` has a capital: a bare `beta` is a symbol (an inverse temperature) in both syntaxes.
FUNCTIONS_2: dict[str, Callable[[sp.Expr, sp.Expr], sp.Expr]] = {
    "binomial": sp.binomial,
    "Beta": sp.beta,
    "polygamma": sp.polygamma,
    # Bessel functions of order nu: `besselj(nu, z)` ... in text, `\operatorname{J}_{\nu}(z)` in LaTeX.
    "besselj": sp.besselj,
    "bessely": sp.bessely,
    "besseli": sp.besseli,
    "besselk": sp.besselk,
}

# Whitelisted functions of two to `MAX_FUNCTION_ARGS` arguments: `\\min(a, b)`, `max(a, b, c)`. The text aliases `min` and
# `max` are the same functions.
FUNCTIONS_N: dict[str, Callable[..., sp.Expr]] = {"Min": sp.Min, "Max": sp.Max}
# LaTeX letters of the Bessel functions (`\operatorname{K}_{\nu}(z)`, `\mathrm{K}_{\nu}(z)`): letter -> FUNCTIONS_2 name.
BESSEL_LETTERS: dict[str, str] = {"J": "besselj", "Y": "bessely", "I": "besseli", "K": "besselk"}

# Aliases accepted by the text parser.
TEXT_FUNCTION_ALIASES: dict[str, str] = {
    "min": "Min",
    "max": "Max",
    "sgn": "sign",
    "ceil": "ceiling",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "asinh": "arcsinh",
    "acosh": "arccosh",
    "atanh": "arctanh",
    "Abs": "abs",
    "Gamma": "gamma",
}

# Special functions read only where the caller opts in (`Builder(special_functions=True)`, today the `complex_plane`
# operation): name -> (fewest arguments, most arguments, constructor). They are NOT in `RESERVED_NAMES`, so a symbol named
# `zeta` or `polylog` keeps its meaning in every other operation; `\\zeta` in LaTeX stays the Greek letter there.
SPECIAL_FUNCTIONS: dict[str, tuple[int, int, Callable[..., sp.Expr]]] = {
    "zeta": (1, 2, sp.zeta),  # Riemann zeta, or Hurwitz zeta(s, a)
    "dirichlet_eta": (1, 1, sp.dirichlet_eta),
    "polylog": (2, 2, sp.polylog),
    "digamma": (1, 1, sp.digamma),
    "airyai": (1, 1, sp.airyai),
    "airybi": (1, 1, sp.airybi),
    "lambertw": (1, 1, sp.LambertW),
}
# An opt-in for some names only keeps exact arguments this small: SymPy writes `digamma(n)` out term by term.
MAX_NARROW_ARGUMENT = 200
SPECIAL_TEXT_ALIASES: dict[str, str] = {"LambertW": "lambertw", "eta": "dirichlet_eta"}
# What `\\operatorname{...}` / `\\mathrm{...}` may spell in LaTeX (only with `special_functions`): word -> name.
SPECIAL_LATEX_WORDS: dict[str, str] = {
    "zeta": "zeta",
    "eta": "dirichlet_eta",
    "dirichleteta": "dirichlet_eta",
    "polylog": "polylog",
    "digamma": "digamma",
    "airyai": "airyai",
    "airybi": "airybi",
    "Ai": "airyai",
    "Bi": "airybi",
    "lambertw": "lambertw",
    "LambertW": "lambertw",
    "W": "lambertw",
}


def special_function_not_read_here(name: str) -> ParseError:
    """`\\zeta(z)`, `zeta(s)`, `polylog(s, z)` ... in an operation that does not read special functions."""
    return ParseError(
        f"{name}(...) is a special function, not read here: complex_plane (action value) reads it, and "
        "evaluate_numeric (action evaluate or root) reads \\operatorname{zeta} and \\operatorname{digamma} "
        "of real numbers. Here it would not be that function (\\zeta(z) would be the letter zeta times z), so "
        "it is refused; if zeta is a plain symbol here, write the product out (\\zeta \\cdot (...))",
        code=InputCode.SPECIAL_FUNCTION_NOT_READ_HERE,
        symbols=[name],
        suggestions=["complex_plane"],
        recoverable=False,
    )


# Real part, imaginary part and complex conjugate: built unevaluated by `Builder.complex_part`, so that the tree is
# what the user wrote, and evaluated (and checked) by `complex_parts.resolve` once the whole input is read. They are
# call forms only (`re(z)` in text, `\operatorname{Re}(z)` / `\Re(z)` in LaTeX): `re` and `im` stay usable as
# symbol names, so nothing that parsed before changes meaning.
COMPLEX_PARTS: dict[str, type[sp.Function]] = {"re": sp.re, "im": sp.im, "conjugate": sp.conjugate}

# Constants available by name in text. Lowercase e also denotes Euler's number in LaTeX.
CONSTANTS: dict[str, sp.Expr] = {"pi": sp.pi, "e": sp.E, "E": sp.E, "I": sp.I, "oo": sp.oo}
RESERVED_NAMES = (
    frozenset(FUNCTIONS)
    | frozenset(FUNCTIONS_2)
    | frozenset(FUNCTIONS_N)
    | frozenset(TEXT_FUNCTION_ALIASES)
    | frozenset(CONSTANTS)
    | {
        "sqrt",
        "root",
    }
)

# The text-syntax constants that LaTeX reads as ordinary symbols (`E` for an energy, `I` for a current): in LaTeX
# the constants come from commands (`\exponentialE`, `\imaginaryI`, `\mathrm{e}`).
LATEX_PLAIN_SYMBOLS = frozenset({"E", "I"})

# Greek letters that are also text-syntax function names: `\gamma` in LaTeX is the letter (the damping rate
# of an oscillator), the Gamma function is `\Gamma`. In text syntax `gamma` stays the function.
GREEK_OVER_FUNCTION = frozenset({"gamma"})

MAX_FUNCTION_ARGS = 4
MAX_SUM_DEPTH = 2  # nested sums and products
MAX_NUMERIC_RANGE = 64  # explicit numeric bounds, so that instance checks stay small
MAX_CONSTANT_RANGE = (
    5000  # the same for one sum of rational numbers (`sums`, action `evaluate_constant`)
)
# Terms of a sum or product of plain numbers that are added up in floating point only (same action): its value is
# a decimal, never a closed form.
MAX_DECIMAL_RANGE = 100_000

# Names that people write for a Dirac delta or a step function but that are ordinary symbols
# everywhere else: `\\delta(x)` is delta times x. Only the distribution operation may read them
# as distributions, and only for a reading that the user confirmed (`NotationLog.readings`).
DISTRIBUTION_CANDIDATES: dict[str, str] = {
    "delta": "dirac_delta",
    "theta": "heaviside",
    "Theta": "heaviside",
}
_READING_FUNCTION = {"dirac_delta": "DiracDelta", "heaviside": "Heaviside"}


@dataclass
class NotationLog:
    """How the user said `delta(...)`, `theta(...)` and `Theta(...)` are to be read, and what happened.

    `readings` comes from the user ("dirac_delta", "heaviside" or "symbol"); the parsers fill in
    `unconfirmed` (a name followed by an argument that nobody has answered for) and `used`.
    """

    readings: dict[str, str] = field(default_factory=dict)
    unconfirmed: dict[str, str] = field(default_factory=dict)
    used: dict[str, str] = field(default_factory=dict)


# Declarations that say nothing a sum's own index does not already say (it is always an integer, and positive
# or nonnegative when its first value is): accepted and ignored for the index of a sum or product.
_INDEX_COMPATIBLE = frozenset({"integer", "real", "positive", "nonnegative", "finite", "nonzero"})


def _integer_declaration(flags: dict[str, bool]) -> bool:
    return "integer" in flags and set(flags) <= _INDEX_COMPATIBLE


_SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class JetBinding:
    """Dependent functions of one independent variable and their derivatives (variational calculus).

    `symbols` maps every accepted spelling to the jet symbol it denotes: the independent variable,
    `x` (the function itself), and `x_dot`, `x_ddot`, `x_d3`, ... up to the declared order. A
    spelling that names a derivative the declaration does not cover is a `ParseError`, never a
    fresh symbol. Off (None) for every operation except `variation`.
    """

    variable: str
    symbols: dict[str, sp.Symbol]
    dependent: frozenset[str]
    orders: dict[str, int]

    def derivative(self, name: str, order: int) -> sp.Symbol:
        if order > self.orders[name]:
            raise ParseError(
                f"the derivative of order {order} of {name} is beyond the declared order "
                f"{self.orders[name]}"
            )
        return self.symbols[name if order == 0 else spelling(name, order)]


def spelling(name: str, order: int) -> str:
    """The text spelling of the derivative of a dependent function: `x`, `x_dot`, `x_ddot`, `x_d3`."""
    if order == 0:
        return name
    return f"{name}_{('dot', 'ddot')[order - 1] if order <= 2 else f'd{order}'}"


MAX_PIECES = 12
PIECEWISE_REFUSAL = (
    "a piecewise expression is read only for a path or curve (the curve of `curve_motion`, a path of "
    "`variation`); elsewhere work on one piece at a time"
)

_DERIVATIVE_SUFFIX = re.compile(r"^(.+)_(dot|ddot|d[0-9]+)$")


@dataclass(frozen=True)
class RangedDenominator:
    """A denominator read inside a sum or product, with the limits `(index, lower, upper)` of its indices."""

    expr: sp.Expr
    limits: tuple[sp.Tuple, ...]

    @property
    def free_symbols(self) -> set[sp.Basic]:
        free: set[sp.Basic] = set(self.expr.free_symbols)
        for limit in self.limits:  # an outer index may stand in an inner bound
            free |= limit[1].free_symbols | limit[2].free_symbols
        return free - {limit[0] for limit in self.limits}


def _pole_markers(name: str, args: list[sp.Expr]) -> list[sp.Expr]:
    """Expressions that vanish where a special function of a real argument has a pole: `zeta(x) - zeta(x) + 1` is
    read as 1 and is still undefined at x = 1."""
    markers = [args[0] - 1] if name == "zeta" else []
    shifted = args[1:] if name == "zeta" else args if name == "digamma" else []
    # zero exactly at 0, -1, -2, ...
    return markers + [x + sp.Abs(x) + sp.Abs(sp.sin(sp.pi * x)) for x in shifted]


class Builder:
    """Creates symbols (with the user's assumptions) and guarded compound expressions."""

    def __init__(
        self,
        assumptions: dict[str, list[str]] | None = None,
        limits: Limits | None = None,
        noncommutative: Iterable[str] = (),
        functions: dict[str, tuple[str, ...]] | None = None,
        strict_calls: bool = False,
        notation: NotationLog | None = None,
        *,
        allow_noncommutative: bool = False,
        jets: JetBinding | None = None,
        allow_sums: bool = False,
        random_variables: Iterable[str] = (),
        moment_notation: bool = False,
        special_functions: bool | frozenset[str] = False,
        max_numeric_range: int = MAX_NUMERIC_RANGE,
        allow_infinite_sums: bool = False,
        allow_piecewise: bool = False,
    ) -> None:
        self.limits = limits or Limits()
        # Only `sums` raises this, for a sum without symbols that it adds up exactly.
        self.max_numeric_range = max_numeric_range
        self.allow_infinite_sums = (
            allow_infinite_sums  # the `sums` operation, which decides convergence itself
        )
        # `Piecewise(...)` and `\\begin{cases}`: only for a path or curve the user gives (`curve_motion`, the paths of
        # `variation`), which split the path at its break points (`nonsmooth.py`). Refused everywhere else.
        self.allow_piecewise = allow_piecewise
        self.cases: dict[
            str, sp.Expr
        ] = {}  # `\\begin{cases}` blocks already read, by their private command
        # Riemann and Hurwitz zeta, Dirichlet eta, polylog, digamma, Airy and Lambert W (`SPECIAL_FUNCTIONS`): read
        # only where the operation can check them (`complex_plane` all of them; `numeric` the names it passes);
        # everywhere else they are refused as before.
        self.special_functions = special_functions
        # Declared dependent functions and their derivatives (operation `variation` only).
        self.jets = jets
        # Finite sums, products and indexed variables exist only in the operations that check them
        # with instances (indexed/); everywhere else they are refused when the parser meets them.
        self.allow_sums = allow_sums
        # Names of random variables (expectation, variance, covariance); empty: E[...] is refused.
        self.random = frozenset(random_variables)
        # `check_units` only: also read a plain `E[X]` and `SD(X)` / `std(X)` (as the square root of the
        # variance) among the moments of the random variables.
        self.moment_notation = moment_notation
        # In LaTeX a bare `E` and `I` are plain symbols (an energy, a current) and the constants are
        # `\exponentialE` / `\imaginaryI`, so a variable named `E` handed to a tool is a symbol too. Only the
        # text reader (`parse_text`) turns this off: there `E` and `I` stay Euler's number and the imaginary unit.
        self.latex_plain_constants = True
        for name in self.random:
            if not _SYMBOL_RE.match(name) or name in RESERVED_NAMES or len(name) > SYMBOL_NAME_MAX:
                raise ParseError(f"invalid random variable name {name!r}")
        self._scope: dict[str, sp.Symbol] = {}  # bound index name -> symbol, outermost first
        self._bases: dict[str, sp.IndexedBase] = {}
        # Off (None) for every operation except `distribution`.
        self.notation = notation
        # Names that stand for matrices: their products keep their order (matrix calculus only).
        self.noncommutative = frozenset(noncommutative)
        if (
            "e" in (assumptions or {})
            or "e" in self.noncommutative
            or (jets is not None and "e" in jets.symbols)
        ):
            raise ParseError(
                "Lowercase e is Euler's number. Rename the variable, for example to q.",
                code=InputCode.AMBIGUOUS_CONSTANT,
                symbols=["e"],
                suggestions=["rename e to q"],
                recoverable=True,
            )
        # Declared real functions of named symbols, e.g. {"f": ("r",)} (differential geometry only).
        self.functions: dict[str, tuple[str, ...]] = {}
        for fname, fargs in (functions or {}).items():
            self._declare_function(fname, tuple(fargs))
        # When set, `name(` for a name that is not a declared function is an error instead of the
        # implicit product `name * (...)`, so an undeclared `f(r)` is never silently read as f*r.
        self.strict_calls = strict_calls
        self._assumptions: dict[str, dict[str, bool]] = {}
        for name, items in (assumptions or {}).items():
            if "noncommutative" in items:
                if not allow_noncommutative:
                    raise UnsupportedInput("noncommutative symbols are not supported here")
                if len(items) > 1:
                    raise ParseError(
                        f"{name!r} cannot be noncommutative and carry other assumptions"
                    )
                self._assumptions[name] = {"commutative": False}
                continue
            unknown = set(items) - ALLOWED_ASSUMPTIONS
            if unknown:
                raise ParseError(f"unknown assumption(s): {sorted(unknown)}")
            self._assumptions[name] = {item: True for item in items}
        self.symbols: dict[str, sp.Symbol] = {}
        # Set when the input wrote a real part, imaginary part or conjugate (evaluated after parsing).
        self.complex_parts = False
        # Denominators met while reading (SymPy may cancel them at once): see restrictions.py
        self.denominators: list[sp.Expr] = []
        # A denominator inside a finite sum or product, with the ranges of the indices it contains: a factor such as
        # (j - 2)/(j - 2) is cancelled while reading, and the sum is still undefined when 2 is in the range of j.
        self.ranged_denominators: list[RangedDenominator] = []
        self._ranged: set[int] = set()  # positions in `denominators` that belong to a closed sum
        # The text-syntax source being read (set by textparse), so a decimal keeps every digit written
        self.text_source: str | None = None

    def declares(self, name: str) -> bool:
        """The caller gave `name` assumptions, so it is a symbol it knows about."""
        return name in self._assumptions

    # -- atoms -------------------------------------------------------------------------
    def integer(self, digits: str) -> sp.Expr:
        if len(digits) > self.limits.max_int_digits:
            raise LimitError("number has too many digits")
        return sp.Integer(int(digits))

    def decimal(self, text: str) -> sp.Expr:
        if len(text) > self.limits.max_int_digits:
            raise LimitError("number has too many digits")
        _, _, power = text.lower().partition("e")
        if power.lstrip("+-").isdigit() and abs(int(power)) > self.limits.max_int_digits:
            raise LimitError("number has too many digits")
        # Exact rational from the decimal string; never a binary float.
        try:
            return sp.Rational(text)
        except (ValueError, TypeError) as exc:
            raise ParseError("invalid number") from exc

    def _declare_function(self, name: str, args: tuple[str, ...]) -> None:
        if len(name) > SYMBOL_NAME_MAX or not _SYMBOL_RE.match(name) or "__" in name:
            raise ParseError(f"invalid function name {name!r}")
        if name in RESERVED_NAMES:
            raise ParseError(f"{name!r} is a reserved function or constant name")
        if not 1 <= len(args) <= MAX_FUNCTION_ARGS or len(set(args)) != len(args):
            raise ParseError(f"function {name!r} needs 1 to {MAX_FUNCTION_ARGS} distinct arguments")
        if name in args:
            raise ParseError(f"{name!r} cannot be both a function and one of its arguments")
        for arg in args:
            if len(arg) > SYMBOL_NAME_MAX or not _SYMBOL_RE.match(arg) or arg in RESERVED_NAMES:
                raise ParseError(f"invalid argument name {arg!r} for function {name!r}")
        self.functions[name] = args

    def declared_call(self, name: str, args: Iterable[sp.Expr]) -> sp.Expr:
        """`name(args)` for a declared function: a real-valued undefined function of its symbols."""
        declared = self.functions[name]
        argv = list(args)
        expected = [self.symbol(a) for a in declared]
        if argv != expected:
            raise ParseError(
                f"{name} is declared as {name}({', '.join(declared)}); "
                "it can only be written with exactly those arguments"
            )
        return sp.Function(name, real=True)(*expected)

    def symbol(self, name: str, *, greek: bool = False) -> sp.Symbol:
        # `greek`: the name was written as the Greek letter command `\gamma` in LaTeX, where the Gamma
        # function is `\Gamma`; a symbol named like a function is refused only when it is ambiguous.
        function_like = name in GREEK_OVER_FUNCTION and greek
        if self.jets is not None:
            known = self.jets.symbols.get(name)
            if known is not None:
                return known
            match = _DERIVATIVE_SUFFIX.match(name)
            while match is not None:
                stem = match.group(1)
                if stem in self.jets.dependent:
                    raise ParseError(
                        f"{name!r} is not a derivative that was declared for {stem!r} "
                        f"(its order is {self.jets.orders[stem]})"
                    )
                match = _DERIVATIVE_SUFFIX.match(stem)
        if name in self._scope:
            return self._scope[name]
        if name in self._bases:
            raise ParseError(f"{name!r} is indexed data here; write {name}[…] for an element")
        if len(name) > SYMBOL_NAME_MAX or not _SYMBOL_RE.match(name) or "__" in name:
            raise ParseError(f"invalid symbol name {name!r}")
        plain_in_latex = self.latex_plain_constants and name in LATEX_PLAIN_SYMBOLS
        if name in RESERVED_NAMES and not function_like and not plain_in_latex:
            raise ParseError(f"{name!r} is a reserved function or constant name")
        if name in self.functions:
            args = ", ".join(self.functions[name])
            raise ParseError(f"{name!r} is a declared function; write {name}({args})")
        if name not in self.symbols:
            if name in self.noncommutative:
                if self._assumptions.get(name):
                    raise ParseError(f"{name!r} is a matrix and cannot carry scalar assumptions")
                self.symbols[name] = sp.Symbol(name, commutative=False)
                return self.symbols[name]
            try:
                flags = self._assumptions.get(name)
                if flags is None and name.endswith("_bar") and self.allow_sums:
                    flags = self._assumptions.get(
                        name[: -len("_bar")], {}
                    )  # a barred x is as real as x
                self.symbols[name] = sp.Symbol(name, **(flags or {}))
            except ValueError as exc:  # sympy's InconsistentAssumptions is a ValueError
                raise ParseError(f"the assumptions for {name!r} contradict each other") from exc
        return self.symbols[name]

    # -- compound ----------------------------------------------------------------------
    def power(self, base: sp.Expr, exponent: sp.Expr) -> sp.Expr:
        # Reject explosive numeric powers *before* SymPy evaluates them.
        if exponent.is_Number and abs(exponent) > self.limits.max_pow_exponent:
            raise LimitError("exponent too large")  # also stops expansion bombs like (x+1)**10**7
        # Bound the digit count of an integer power without computing it.
        if (
            base.is_Integer
            and exponent.is_Integer
            and abs(base) > 1
            and abs(int(exponent)) * len(str(abs(int(base)))) > 10_000
        ):
            raise LimitError("result of power would be too large")
        if exponent.is_Number and exponent < 0 and base.free_symbols:
            self.denominators.append(base)
        return sp.Pow(base, exponent)

    def distribution_reading(self, name: str) -> str | None:
        """How `name(` is to be read: None (not applicable), "unconfirmed", or a confirmed reading.

        Called only when `name` is directly followed by an argument list. An unanswered name is
        recorded so that the operation can ask, and the parser carries on with the ordinary reading.
        """
        log = self.notation
        if log is None or name not in DISTRIBUTION_CANDIDATES:
            return None
        reading = log.readings.get(name)
        if reading is None:
            log.unconfirmed[name] = DISTRIBUTION_CANDIDATES[name]
            return "unconfirmed"
        log.used[name] = reading
        return reading

    def distribution_function(self, reading: str, argument: sp.Expr) -> sp.Expr:
        return self.function(_READING_FUNCTION[reading], [argument])

    def special(self, name: str, args: Iterable[sp.Expr]) -> sp.Expr:
        """`zeta(s)`, `zeta(s, a)`, `polylog(s, z)`, ...: only with `special_functions`."""
        name = SPECIAL_TEXT_ALIASES.get(name, name)
        low, high, build = SPECIAL_FUNCTIONS[name]
        argv = list(args)
        if not low <= len(argv) <= high:
            count = f"{low}" if low == high else f"{low} or {high}"
            raise ParseError(f"{name} takes {count} argument{'s' if high > 1 else ''}")
        bound = 3000 if self.special_functions is True else MAX_NARROW_ARGUMENT
        if any(a.is_Rational and abs(a) > bound for a in argv):
            raise LimitError("argument too large")
        if isinstance(self.special_functions, frozenset):
            self.denominators.extend(_pole_markers(name, argv))
        try:
            return build(*argv)
        except (ValueError, TypeError) as exc:
            raise ParseError(f"{name} needs numeric arguments") from exc

    def reads_special(self, name: str) -> bool:
        name = SPECIAL_TEXT_ALIASES.get(name, name)
        if isinstance(self.special_functions, frozenset):  # numerical use
            return name in self.special_functions
        return self.special_functions and name in SPECIAL_FUNCTIONS

    def function(self, name: str, args: Iterable[sp.Expr]) -> sp.Expr:
        if self.reads_special(name):
            return self.special(name, args)
        canonical = TEXT_FUNCTION_ALIASES.get(name, name)
        argv = list(args)
        if canonical in FUNCTIONS_2:
            if len(argv) != 2:
                raise ParseError(f"{name} takes exactly two arguments")
            # SymPy evaluates these at integer arguments eagerly; bound the work up front.
            if any(a.is_Integer and abs(a) > 3000 for a in argv):
                raise LimitError("argument too large")
            try:
                return FUNCTIONS_2[canonical](argv[0], argv[1])
            except (ValueError, TypeError) as exc:
                raise ParseError(f"{name} needs numeric arguments") from exc
        if canonical in FUNCTIONS_N:
            if not 2 <= len(argv) <= MAX_FUNCTION_ARGS:
                raise ParseError(f"{name} takes from two to {MAX_FUNCTION_ARGS} arguments")
            try:
                return FUNCTIONS_N[canonical](*argv)
            except (ValueError, TypeError) as exc:  # e.g. Min(x, I): not comparable
                raise ParseError(f"{name} needs real arguments") from exc
        if canonical not in FUNCTIONS:
            raise ParseError(f"unsupported function {name!r}")
        if len(argv) != 1:
            raise ParseError(f"{name} takes exactly one argument")
        # SymPy evaluates factorial/gamma of integers eagerly; bound the work up front.
        if (
            canonical in {"factorial", "factorial2", "gamma"}
            and argv[0].is_Integer
            and argv[0] > 3000
        ):
            raise LimitError("argument too large")
        try:
            return FUNCTIONS[canonical](argv[0])
        except (ValueError, TypeError) as exc:  # e.g. DiracDelta(I): not a real argument
            raise ParseError(f"{name} needs a real argument") from exc

    def hypergeometric(
        self, upper: list[sp.Expr], lower: list[sp.Expr], argument: sp.Expr
    ) -> sp.Expr:
        """The generalised hypergeometric function pFq (SymPy's `hyper`), at most four parameters in each row:
        what `integrate` and `sums` print, so a result can be passed back to another tool."""
        if len(upper) > 4 or len(lower) > 4:
            raise ParseError(
                "a hypergeometric function takes at most four upper and four lower parameters"
            )
        if not all(e.is_commutative for e in (*upper, *lower, argument)):
            raise UnsupportedInput(
                "hypergeometric functions of matrices or noncommuting symbols are not supported"
            )
        return sp.hyper(upper, lower, argument)

    def complex_part(self, name: str, argument: sp.Expr) -> sp.Expr:
        """`re`, `im` or `conjugate` of `argument`, unevaluated (see `COMPLEX_PARTS`)."""
        if not argument.is_commutative:
            raise UnsupportedInput(
                "real and imaginary parts of matrices or other noncommuting symbols are not supported"
            )
        self.complex_parts = True
        return COMPLEX_PARTS[name](argument, evaluate=False)

    def log_base(self, argument: sp.Expr, base: sp.Expr) -> sp.Expr:
        return sp.log(argument, base)

    def root(self, radicand: sp.Expr, index: sp.Expr | None = None) -> sp.Expr:
        if index is None:
            return sp.sqrt(radicand)
        return self.power(radicand, sp.Integer(1) / index)

    def divide(self, numerator: sp.Expr, denominator: sp.Expr) -> sp.Expr:
        if denominator == 0:
            raise ParseError("division by zero")
        if denominator.free_symbols:
            self.denominators.append(denominator)
        return numerator / denominator

    # -- finite sums, products, indexed variables --------------------------------------
    def require_sums(self) -> None:
        if not self.allow_sums:
            raise UnsupportedInput(SUMS_REFUSAL)

    @property
    def bound_names(self) -> frozenset[str]:
        return frozenset(self._scope)

    def open_sum(self, name: str, lower: sp.Expr) -> sp.Symbol:
        """Bind the index of a sum or product; the bounds were read outside its scope."""
        self.require_sums()
        if len(name) > SYMBOL_NAME_MAX or not _SYMBOL_RE.match(name) or "__" in name:
            raise ParseError(f"invalid index name {name!r}")
        if name in RESERVED_NAMES:
            raise ParseError(f"{name!r} is a reserved function or constant name")
        if name in self._scope:
            raise ParseError(f"the index {name!r} is already bound by an enclosing sum")
        if len(self._scope) >= MAX_SUM_DEPTH:
            raise ParseError(
                f"sums and products nested deeper than {MAX_SUM_DEPTH} are not supported"
            )
        declared = self._assumptions.get(name)
        if declared is not None and name not in self.symbols and not _integer_declaration(declared):
            raise ParseError(
                f"the index {name!r} is declared in the assumptions: a sum binds its own index (always an "
                "integer), so remove it from the assumptions",
                code=InputCode.BOUND_INDEX_DECLARED,
                symbols=[name],
                suggestions=[f"remove {name} from the assumptions"],
                recoverable=True,
            )
        if (
            name in self.symbols
            or name in self._bases
            or name in self.random
            or name in self.functions
            or (declared is not None and not _integer_declaration(declared))
        ):
            raise ParseError(f"{name!r} is already used as a variable; choose another index")
        flags: dict[str, bool] = {"integer": True}
        if lower.is_positive:
            flags["positive"] = True
        elif lower.is_nonnegative:
            flags["nonnegative"] = True
        self._scope[name] = sp.Symbol(name, **flags)
        return self._scope[name]

    def close_sum(self, name: str) -> None:
        del self._scope[name]

    def summation(
        self, kind: str, body: sp.Expr, index: sp.Symbol, lower: sp.Expr, upper: sp.Expr
    ) -> sp.Expr:
        """`Sum` or `Product` over `index` from `lower` to `upper`, never evaluated."""
        self.require_sums()
        if self.allow_infinite_sums and kind == "sum" and upper is sp.oo and lower.is_Integer:
            self._close_denominators(sp.Tuple(index, lower, upper))
            return sp.Sum(body, (index, lower, upper))
        if lower.has(sp.oo, -sp.oo, sp.zoo) or upper.has(sp.oo, -sp.oo, sp.zoo):
            raise UnsupportedInput("infinite sums and products are not supported")
        if index in lower.free_symbols or index in upper.free_symbols:
            raise ParseError("the bounds of a sum cannot depend on its own index")
        for bound in (lower, upper):
            if bound.is_integer is not True:
                if bound.free_symbols:
                    raise RangeNotProvable(
                        "cannot show that the bounds are integers: declare the symbols in them "
                        "integer (and the upper one positive or nonnegative)"
                    )
                raise ParseError("the bounds of a sum must be integers")
        if lower.is_Integer and upper.is_Integer:
            if lower > upper:
                raise ParseError("the range of this sum is empty (lower bound above upper bound)")
            if upper - lower + 1 > self.max_numeric_range:
                raise LimitError(f"a numeric range is limited to {self.max_numeric_range} terms")
        elif (upper - lower + 1).is_nonnegative is not True:
            fix = (
                "rewrite the whole expression with the larger bound as the other plus a new positive integer "
                "(h > k: h = k + d, d declared positive and integer)"
                if lower.free_symbols
                else "declare the symbols of the upper bound positive (or nonnegative) integers"
            )
            raise RangeNotProvable(
                f"cannot show that the range is non-empty. If the problem implies it, {fix}, call again "
                "and say so; do not ask the user"
            )
        self._close_denominators(sp.Tuple(index, lower, upper))
        maker = sp.Sum if kind == "sum" else sp.Product
        return maker(body, (index, lower, upper))

    def _close_denominators(self, limit: sp.Tuple) -> None:
        """Give every denominator read since with this index free its range (an index may be used by several sums)."""
        index = limit[0]
        for position, ranged in enumerate(self.ranged_denominators):
            if index in ranged.free_symbols:
                self.ranged_denominators[position] = RangedDenominator(
                    ranged.expr, (*ranged.limits, limit)
                )
        for position, expr in enumerate(self.denominators):
            if position not in self._ranged and index in expr.free_symbols:
                self._ranged.add(position)
                self.ranged_denominators.append(RangedDenominator(expr, (limit,)))

    def base(self, name: str) -> sp.IndexedBase:
        self.require_sums()
        if len(name) > SYMBOL_NAME_MAX or not _SYMBOL_RE.match(name) or "__" in name:
            raise ParseError(f"invalid name {name!r}")
        if name in RESERVED_NAMES:
            raise ParseError(f"{name!r} is a reserved function or constant name")
        if name in self.symbols or name in self._scope or name in self.functions:
            raise ParseError(f"{name!r} is used both as a variable and as indexed data")
        if name not in self._bases:
            flags = dict(self._assumptions.get(name, {}))
            if flags.get("commutative") is False:
                raise ParseError(f"{name!r} cannot be both a matrix and indexed data")
            try:
                self._bases[name] = sp.IndexedBase(name, **flags)
            except ValueError as exc:
                raise ParseError(f"the assumptions for {name!r} contradict each other") from exc
        return self._bases[name]

    def indexed(self, name: str, index: sp.Expr) -> sp.Expr:
        """The element `name[index]`; the index is an integer expression."""
        base = self.base(name)
        if index.is_integer is not True:
            raise ParseError(
                f"the index of {name} must be an integer expression; declare its symbols integer"
            )
        return base[index]

    def check_scopes(self, expr: sp.Basic) -> None:
        """No index of a sum or product is also used outside it."""
        bound = {v.name for node in expr.atoms(sp.Sum, sp.Product) for v in node.variables}
        free = {s.name for s in expr.free_symbols if isinstance(s, sp.Symbol)}
        clash = sorted(bound & free)
        if clash:
            raise ParseError(f"the index {clash[0]!r} is also used outside its sum")

    # -- random variables ----------------------------------------------------------------
    def _random_arguments(self, what: str, *args: sp.Expr, any_one: bool = False) -> None:
        """Every argument must contain a declared random variable (a typo guard: `E[Z]` with `Z` undeclared
        must not quietly mean the constant `Z`); with `any_one`, one argument is enough, so that
        `Cov(X, b)` with a symbol `b` not listed as random (a constant) is read, and is 0."""
        if not self.random:
            raise UnsupportedInput(SUMS_REFUSAL)
        random_flags = []
        for arg in args:
            names = {s.name for s in arg.free_symbols if isinstance(s, sp.Symbol)}
            names |= {b.name for b in arg.atoms(sp.IndexedBase)}
            random_flags.append(bool(names & self.random))
        if any_one and any(random_flags):
            return
        for flag in random_flags:
            if not flag:
                raise ParseError(
                    f"{what} contains no random variable declared for this problem "
                    f"({', '.join(sorted(self.random))})"
                )

    def expectation(self, arg: sp.Expr) -> sp.Expr:
        self._random_arguments("E[…]", arg)
        return Expectation(arg)

    def variance(self, arg: sp.Expr) -> sp.Expr:
        self._random_arguments("Var(…)", arg)
        return Variance(arg)

    def covariance(self, a: sp.Expr, b: sp.Expr) -> sp.Expr:
        self._random_arguments("Cov(…)", a, b, any_one=True)
        return Covariance(a, b)

    def standard_deviation(self, arg: sp.Expr) -> sp.Expr:
        """SD(X), read as sqrt(Var(X)): the same quantity, so nothing about it is assumed."""
        self._random_arguments("SD(…)", arg)
        return sp.sqrt(Variance(arg))

    # -- final guards ------------------------------------------------------------------
    def comparison(self, left: sp.Expr, op: str, right: sp.Expr) -> Any:
        """One side of a piece's condition, `u < 1`; both sides are real."""
        relation = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}.get(op)
        if relation is None:
            raise ParseError(
                "a condition of a piece compares with <, <=, > or >=, as in Piecewise((u, u < 1), (2 - u, True))"
            )
        try:
            return relation(left, right)
        except TypeError as exc:
            raise ParseError("a condition of a piece compares real numbers") from exc

    def piecewise(self, pieces: list[tuple[sp.Expr, Any]]) -> sp.Expr:
        """A piecewise path; which piece holds where is decided by `nonsmooth.split`, never here."""
        if not self.allow_piecewise:
            raise ParseError(PIECEWISE_REFUSAL)
        if not 1 <= len(pieces) <= MAX_PIECES:
            raise ParseError(f"a piecewise path has from one to {MAX_PIECES} pieces")
        if any(cond is sp.true for _, cond in pieces[:-1]):
            raise ParseError("only the last piece may hold everywhere else (True, otherwise)")
        return sp.Piecewise(*pieces, evaluate=False)

    def check_tree(self, expr: sp.Basic) -> None:
        nodes = sum(1 for _ in sp.preorder_traversal(expr))
        if nodes > self.limits.max_tree_nodes:
            raise LimitError("expression is too large")
        if _depth(expr) > self.limits.max_tree_depth:
            raise LimitError("expression is nested too deeply")
        self.check_scopes(expr)


def _depth(expr: Any) -> int:
    # Iterative to avoid recursion limits on adversarial input.
    deepest = 0
    stack: list[tuple[Any, int]] = [(expr, 1)]
    while stack:
        node, level = stack.pop()
        deepest = max(deepest, level)
        for child in getattr(node, "args", ()):
            stack.append((child, level + 1))
    return deepest
