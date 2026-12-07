"""Exact enumeration over finite value lists: `finite_domains` of `check_identity` and `check_inequality`.

Binary and other small discrete variables (a graph cut, a Boolean or Ising energy, a small graphical model) are not
real symbols: `x_u (1 - x_v) = x_u - x_u x_v` holds for `x_u, x_v` in `{0, 1}` and, as a polynomial identity, it does
not need sampling at all. The caller lists the values of each variable (`{"x_u": [0, 1]}`); every combination is
substituted exactly (SymPy exact arithmetic, never a float, never a sample) and each combination is judged on its own.

What is claimed, and only that:

* an identity `holds_on_all` the listed assignments when, for each one, the difference is a symbolic zero. It says
  nothing about any other value of those variables;
* a symbol that is not listed stays symbolic. The difference must then be identically zero in it (a polynomial or
  rational function that cancels to 0, or a `simplify` that gives 0); a nonzero polynomial or rational function is a
  failure at that assignment (the sides differ as functions of the remaining symbols); anything else is
  `not_verified`, never "true";
* an inequality is judged only when every symbol is listed (or is a table entry that cancels): the sign of the
  difference at each assignment is an exact number's sign, and a symbol left over is `not_verified`
  (`finite_symbols_left`);
* a failure is the FIRST failing assignment, in the order of the sorted variable names and the listed values: an exact
  counterexample, not a sample.

Values come only from the arguments; the result lists the domain it used. At most `MAX_ASSIGNMENTS` combinations
(4096) and `MAX_VALUES_PER_VARIABLE` values per variable: more is `resource_limit` with the typed code
`finite_domain_too_large`, nothing is truncated. `0^0` is 1 (SymPy's convention) and an undefined value (a zero
denominator) at an assignment is `not_verified`, never a pass.

Table entries (a closed rule). A function-like name is read as an ATOMIC SYMBOL, one per table cell, only when ALL of:
it is a single letter or a Greek letter command with an explicit subscript (`E_{uv}`, `E_u`, `\\theta_{12}`), its
parentheses hold one or more arguments separated by commas, every argument is an integer literal or a listed
variable, and the subscripted name is not itself a listed variable (then `x_u(1)` is a product). `E_{uv}(0, 1)` is
the atom for cell (0, 1) of the table `E_{uv}`; `E_{uv}(x_u, x_v)` becomes, at each assignment, the atom of the cell
that assignment selects, the same atom as the literal `E_{uv}(0, 1)` when `x_u = 0, x_v = 1`. A table entry is an
unconstrained symbol (no assumption, no value: the model may not invent one). With several arguments that are not all
integers or listed variables the input is refused (`finite_table_unreadable`); with one argument that is an
expression (`x_u(1 - x_v)`) the parenthesis is an ordinary product. Every table reference read this way is listed in
the result. Nothing here is evaluated by `eval`, `sympify` or `parse_expr`: the sides go through the strict parser.
"""

from __future__ import annotations

import itertools
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import sympy as sp
from pydantic import BaseModel

from .errors import MinervaMathError, diagnostic_of
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import Limits, Status
from .notation.models import InputCode, InputDiagnostic, Normalization, NormalizationKind

MAX_ASSIGNMENTS = 4096
MAX_VALUES_PER_VARIABLE = 64
MAX_TABLE_REFS = 64
SECONDS = 7.0  # below the sandbox's own limit, so a slow enumeration ends here with a typed reason

DomainValue = int | str

_INT = re.compile(r"^[+-]?\d+$")
_RATIONAL = re.compile(r"^[+-]?\d+\s*/\s*\d+$")
_DECIMAL = re.compile(r"^[+-]?\d+\.\d+$")
_TABLE = re.compile(
    r"(?<![A-Za-z_\\])(?P<base>\\[A-Za-z]+|[A-Za-z])(?P<sub>_\{[^{}]*\}|_[A-Za-z0-9])"
    r"\(\s*(?P<args>[^()]*?)\s*\)"
)
_LETTERS = "QRSTUVWXYZABCDFGHJKLMNOPqrstuvwxyzabcdfghjklmnopq"


class FiniteEnumeration(BaseModel):
    """What was enumerated, for the card and the model: the domain used, the count, the table entries read."""

    domains: dict[str, list[str]]  # variable -> its values (LaTeX), exactly the ones given
    assignments_total: int
    assignments_checked: int
    tables: list[str]  # table references read as atomic symbols, as written (LaTeX)
    symbols_left: list[str]  # symbols that stayed symbolic
    statement: str  # the claim in words, e.g. "holds for every assignment of x_u, x_v in {0, 1}"


@dataclass
class Refusal:
    status: Status
    message: str
    code: InputCode | None = None
    symbols: list[str] = field(default_factory=list)

    def diagnostic(self) -> InputDiagnostic | None:
        if self.code is None:
            return None
        return InputDiagnostic(
            code=self.code, field="finite_domains", symbols=self.symbols, recoverable=False
        )


class _TableRefusal(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class _TableRef:
    name: str  # `E_uv`
    text: str  # `E_{uv}` as first written
    args: tuple[sp.Integer | sp.Symbol, ...]


def _clean(name: str) -> str:
    return re.sub(r"[{}\s\\]", "", name)


def _read_value(raw: Any, limits: Limits) -> sp.Rational | None:
    """One value of a domain, only as an exact number: an integer, `p/q` or a decimal string. Never a float."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return sp.Integer(raw) if len(str(abs(raw))) <= limits.max_int_digits else None
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) > limits.max_int_digits * 2 + 2:
        return None
    try:
        if _INT.match(text) or _DECIMAL.match(text):
            return sp.Rational(text)
        if _RATIONAL.match(text):
            num, den = (int(p) for p in text.replace(" ", "").split("/"))
            return sp.Rational(num, den) if den != 0 else None
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _symbol_of(text: str, limits: Limits) -> sp.Symbol | None:
    """The one symbol the strict parser reads `text` as (`x_{u}` is `x_u`); None for anything else."""
    try:
        expr = parse_latex(text.strip(), {}, limits)
    except MinervaMathError:
        return None
    return expr if isinstance(expr, sp.Symbol) else None


def _is_nonzero_number(value: sp.Expr) -> bool:
    """Exactly nonzero: SymPy decides it, or two precisions agree on a value far above any rounding."""
    if value.is_zero is False:
        return True
    try:
        a, b = sp.N(value, 60), sp.N(value, 120)
        return bool(abs(a) > sp.Float("1e-30", 60) and abs(a - b) < abs(a) * sp.Float("1e-20", 60))
    except (TypeError, ValueError, ArithmeticError):
        return False


class Prepared:
    """The statement read once: parsed sides with table placeholders, the domains, and the substitution."""

    def __init__(
        self,
        domains: list[tuple[sp.Symbol, list[sp.Expr]]],
        sides: list[sp.Expr],
        placeholders: dict[sp.Symbol, _TableRef],
        atom_letter: str,
        ph_text: dict[str, str],
        changes: list[Normalization],
        denominators: list[sp.Expr] | None = None,
    ) -> None:
        self.domains = domains
        self.sides = sides
        self.placeholders = placeholders
        self.atom_letter = atom_letter
        self.changes = changes
        self.denominators = denominators or []  # cancelled while reading: undefined where zero
        self._ph_text = ph_text  # `Q_{1}` -> LaTeX as the user wrote it
        self._atoms: dict[tuple[str, tuple[sp.Expr, ...]], sp.Symbol] = {}
        self._atom_text: dict[str, str] = {}
        self.total = 1
        for _, values in domains:
            self.total *= len(values)

    # --- substitution ---------------------------------------------------------------------------------
    def assignments(self) -> Iterator[dict[sp.Symbol, sp.Expr]]:
        names = [sym for sym, _ in self.domains]
        for combo in itertools.product(*(values for _, values in self.domains)):
            yield dict(zip(names, combo, strict=True))

    def undefined_at(self, assignment: dict[sp.Symbol, sp.Expr]) -> bool:
        """A denominator the parser cancelled (`x/x` read as 1) that is zero at this assignment: the statement is
        not defined there, so it is neither a pass nor a failure."""
        for d in self.denominators:
            value = sp.expand(self.instantiate(d, assignment))
            if value == 0 or value.has(sp.zoo, sp.nan):
                return True
        return False

    def _atom(self, ref: _TableRef, values: tuple[sp.Expr, ...]) -> sp.Symbol:
        key = (ref.name, values)
        found = self._atoms.get(key)
        if found is None:
            found = sp.Symbol(f"{self.atom_letter}_{len(self._atoms) + 1}")
            self._atoms[key] = found
            cells = ", ".join(str(to_latex(v)) for v in values)
            self._atom_text[f"{self.atom_letter}_{{{len(self._atoms)}}}"] = f"{ref.text}({cells})"
        return found

    def instantiate(self, expr: sp.Expr, assignment: dict[sp.Symbol, sp.Expr]) -> sp.Expr:
        mapping: dict[sp.Basic, sp.Expr] = dict(assignment)
        for placeholder, ref in self.placeholders.items():
            values = tuple(a if isinstance(a, sp.Integer) else assignment[a] for a in ref.args)
            mapping[placeholder] = self._atom(ref, values)
        return expr.xreplace(mapping)

    # --- text -----------------------------------------------------------------------------------------
    def latex(self, expr: sp.Expr) -> str:
        """The expression as LaTeX with every table symbol written as the user's table entry."""
        text = str(to_latex(expr))
        for key, original in {**self._ph_text, **self._atom_text}.items():
            text = text.replace(f"{key}^", f"({original})^")
            text = text.replace(key, original)
        return text

    def point(self, assignment: dict[sp.Symbol, sp.Expr]) -> dict[str, str]:
        return {sym.name: str(to_latex(value)) for sym, value in assignment.items()}

    def enumeration(self, checked: int, symbols_left: list[str], claim: str) -> FiniteEnumeration:
        domains = {sym.name: [str(to_latex(v)) for v in values] for sym, values in self.domains}
        return FiniteEnumeration(
            domains=domains,
            assignments_total=self.total,
            assignments_checked=checked,
            tables=[self._ph_text[k] for k in self._ph_text],
            symbols_left=symbols_left,
            statement=self._statement(claim),
        )

    def _statement(self, claim: str) -> str:
        groups: dict[tuple[str, ...], list[str]] = {}
        for sym, values in self.domains:
            groups.setdefault(tuple(str(v) for v in values), []).append(sym.name)
        where = "; ".join(
            f"{', '.join(names)} in {{{', '.join(values)}}}" for values, names in groups.items()
        )
        return f"{claim} every assignment of {where}"

    def symbols_left(self, exprs: list[sp.Expr]) -> list[str]:
        """Symbols still free: the user's names, and each table entry as the user would write it."""
        left: set[str] = set()
        prefix = f"{self.atom_letter}_"
        for e in exprs:
            for s in e.free_symbols:
                if s.name.startswith(prefix):
                    left.add(self._atom_text.get(f"{self.atom_letter}_{{{s.name[2:]}}}", s.name))
                else:
                    left.add(s.name)
        return sorted(left)


def _read_domains(
    finite_domains: dict[str, list[DomainValue]], assumptions: dict[str, list[str]], limits: Limits
) -> list[tuple[sp.Symbol, list[sp.Expr]]] | Refusal:
    def bad(message: str, *symbols: str) -> Refusal:
        return Refusal(
            Status.UNSUPPORTED, message, InputCode.FINITE_DOMAIN_UNREADABLE, list(symbols)
        )

    if not finite_domains:
        return bad(
            '`finite_domains` is empty: list the values of each variable, e.g. {"x_u": [0, 1]}.'
        )
    out: dict[str, tuple[sp.Symbol, list[sp.Expr]]] = {}
    total = 1
    for name, raw in finite_domains.items():
        symbol = _symbol_of(name, limits)
        if symbol is None:
            return bad(
                f"`{name}` is not one symbol the strict parser reads (write `x_u` or `x_{{u}}`).",
                name,
            )
        if symbol.name in out:
            return bad(f"`{name}` is listed twice.", name)
        if symbol.name in assumptions or any(_clean(k) == symbol.name for k in assumptions):
            return bad(
                f"`{name}` has both a list of values and assumptions; give only the values.", name
            )
        if not isinstance(raw, list) or not raw:
            return bad(f"`{name}` needs a non-empty list of values.", name)
        values: list[sp.Expr] = []
        for item in raw:
            value = _read_value(item, limits)
            if value is None:
                return bad(
                    f"`{name}` has a value that is not an exact number (use integers, `p/q` or a "
                    'decimal string such as "0.5").',
                    name,
                )
            if value in values:
                return bad(f"`{name}` lists the value {value} twice.", name)
            values.append(value)
        if len(values) > MAX_VALUES_PER_VARIABLE:
            return Refusal(
                Status.RESOURCE_LIMIT,
                f"`{name}` has {len(values)} values; at most {MAX_VALUES_PER_VARIABLE} per variable.",
                InputCode.FINITE_DOMAIN_TOO_LARGE,
                [name],
            )
        total *= len(values)
        if total > MAX_ASSIGNMENTS:
            return Refusal(
                Status.RESOURCE_LIMIT,
                f"The listed domains give more than {MAX_ASSIGNMENTS} assignments; nothing was "
                "truncated or sampled. List fewer variables or values.",
                InputCode.FINITE_DOMAIN_TOO_LARGE,
                [],
            )
        out[symbol.name] = (symbol, values)
    return [out[k] for k in sorted(out)]


def prepare(
    sides_text: list[str],
    finite_domains: dict[str, list[DomainValue]],
    assumptions: dict[str, list[str]],
    limits: Limits,
) -> Prepared | Refusal:
    """Read the sides and the domains. A refusal carries the status, the message and the typed code."""
    domains = _read_domains(finite_domains, assumptions, limits)
    if isinstance(domains, Refusal):
        return domains
    domain_symbols = {sym.name: sym for sym, _ in domains}
    used = "".join(sides_text) + "".join(finite_domains)
    free_letters = [c for c in dict.fromkeys(_LETTERS) if c not in used]
    if len(free_letters) < 2:
        return Refusal(
            Status.UNSUPPORTED, "The statement uses too many letters to name table entries."
        )
    ph_letter, atom_letter = free_letters[0], free_letters[1]
    placeholders: dict[sp.Symbol, _TableRef] = {}
    by_key: dict[tuple[str, tuple[Any, ...]], sp.Symbol] = {}
    ph_text: dict[str, str] = {}
    changes: list[Normalization] = []

    def rewrite(match: re.Match[str]) -> str:
        before = match.string[: match.start()]
        if re.search(r"[A-Za-z_\\]\d+$", before):  # `x_12E_u(1)`: digits belong to a name before it
            return match[0]
        name = _clean(match["base"] + match["sub"])
        if name in domain_symbols:
            return match[0]  # `x_u(1 - x_v)` with x_u listed: a product
        parts = [p.strip() for p in match["args"].split(",")]
        args: list[sp.Integer | sp.Symbol] = []
        for part in parts:
            if _INT.match(part):
                args.append(sp.Integer(int(part)))
                continue
            symbol = _symbol_of(part, limits) if part else None
            if symbol is None or symbol.name not in domain_symbols:
                break
            args.append(domain_symbols[symbol.name])
        else:
            key = (name, tuple(args))
            placeholder = by_key.get(key)
            if placeholder is None:
                if len(placeholders) >= MAX_TABLE_REFS:
                    raise _TableRefusal(f"More than {MAX_TABLE_REFS} different table references.")
                index = len(placeholders) + 1
                placeholder = sp.Symbol(f"{ph_letter}_{index}")
                by_key[key] = placeholder
                text = re.sub(r"\s+", "", match["base"] + match["sub"])
                placeholders[placeholder] = _TableRef(name, text, tuple(args))
                written = f"{text}({', '.join(parts)})"
                ph_text[f"{ph_letter}_{{{index}}}"] = written
                changes.append(
                    Normalization(
                        kind=NormalizationKind.FUNCTION_APPLICATION,
                        source=written,
                        target="a table entry (one symbol per cell)",
                        note="finite_domains: a subscripted name with integer or listed-variable "
                        "arguments is a table entry, an unconstrained symbol",
                    )
                )
            return f"({ph_letter}_{{{placeholder.name.split('_')[1]}}})"
        if len(parts) > 1:
            raise _TableRefusal(
                f"`{match[0]}` looks like a table entry, but every argument must be an integer or one "
                "of the listed variables."
            )
        return match[0]  # one argument that is an expression: an ordinary product

    clean_assumptions = {k: v for k, v in assumptions.items()}
    try:
        rewritten = [_TABLE.sub(rewrite, side) for side in sides_text]
    except _TableRefusal as exc:
        return Refusal(Status.UNSUPPORTED, exc.message, InputCode.FINITE_TABLE_UNREADABLE, [])
    parsed: list[sp.Expr] = []
    denominators: list[sp.Expr] = []
    try:
        for side in rewritten:
            parsed.append(
                parse_latex(
                    side, clean_assumptions, limits, denominators=denominators, normalizations=[]
                )
            )
    except MinervaMathError as exc:
        return Refusal(Status.PARSE_ERROR, str(exc), _code_of(exc))
    return Prepared(domains, parsed, placeholders, atom_letter, ph_text, changes, denominators)


def _code_of(exc: MinervaMathError) -> InputCode | None:
    diagnostic = diagnostic_of(exc, "latex")
    return diagnostic.code if diagnostic is not None else None


def deadline() -> float:
    return time.monotonic() + SECONDS


def out_of_time() -> Refusal:
    return Refusal(
        Status.RESOURCE_LIMIT,
        "The enumeration ran out of time before every assignment was judged; nothing is concluded.",
        InputCode.FINITE_DOMAIN_TOO_LARGE,
        [],
    )


# --- one assignment, judged exactly ------------------------------------------------------------------


def is_undefined(value: sp.Expr) -> bool:
    return bool(value.has(sp.zoo, sp.nan, sp.oo, -sp.oo))


def zero_status(diff: sp.Expr) -> tuple[str, sp.Expr]:
    """`zero` (a symbolic zero), `nonzero` (provably not identically zero, with the residual), `undecided` or
    `undefined`. A leftover symbol never makes a pass: only a cancellation to 0 does."""
    if is_undefined(diff):
        return "undefined", diff
    expanded = sp.expand(diff)
    if expanded == 0:
        return "zero", sp.Integer(0)
    free = sorted(expanded.free_symbols, key=lambda s: s.name)
    if not free:
        simplified = sp.simplify(expanded)
        if simplified == 0 or simplified.is_zero is True:
            return "zero", sp.Integer(0)
        if _is_nonzero_number(simplified):
            return "nonzero", simplified
        return "undecided", simplified
    if expanded.is_rational_function(*free):
        cancelled = sp.cancel(sp.together(expanded))
        if cancelled == 0:
            return "zero", sp.Integer(0)
        return "nonzero", cancelled
    simplified = sp.simplify(expanded)
    if simplified == 0:
        return "zero", sp.Integer(0)
    return "undecided", simplified


def sign_of(diff: sp.Expr) -> tuple[str, int | None]:
    """The exact sign of a number: (`decided`, -1/0/1), (`undefined`, None) or (`undecided`, None)."""
    if is_undefined(diff):
        return "undefined", None
    value = sp.expand(diff)
    if value.free_symbols:
        return "undecided", None
    for v in (value, sp.simplify(value)):
        if v.is_zero is True:
            return "decided", 0
        if v.is_positive is True:
            return "decided", 1
        if v.is_negative is True:
            return "decided", -1
    if v.is_real is False:
        return "undecided", None
    if _is_nonzero_number(v):
        try:
            return "decided", 1 if sp.N(v, 30) > 0 else -1
        except TypeError:
            return "undecided", None
    return "undecided", None
