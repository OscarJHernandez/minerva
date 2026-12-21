"""Unit conversion over a closed table of units, checked by a second route (tool `convert_units`).

Every unit is a row of `UNITS`: an exact factor to the coherent SI unit of its dimension, that SI unit, and a
*definition* written independently of the factor (for example `erg` is `1 g cm^2 s^-2`, the electronvolt is
`e * 1 V` with the exact SI value of `e`). A conversion is shown only if two routes agree:

* route A: the product of the table factors (and SI-prefix powers of ten) of the units in the two expressions;
* route B: the same product rebuilt from the definitions, recursively down to SI base units, evaluated at 60
  digits with mpmath, together with the dimension vectors rebuilt both from the stored SI unit and from the
  definition (`dimensions.read_unit`'s base-unit bookkeeping).

Everything is exact when the definitions are (all the SI-defined, IAU and statutory conversions here are);
a number that needs pi (parsec, degree, hbar) is exact in pi and printed to 20 significant digits.
The one measured constant is the vacuum permittivity of CODATA 2022, used only when the user picks an
electromagnetic natural-unit convention; the result then carries its relative uncertainty.

Natural units are never a default: the user names the constants set to 1 (`hbar`, `c`, `k_B`, and for
charge `heaviside_lorentz` or `gaussian`). A conversion between unlike dimensions is accepted only if the
dimension difference is exactly a product of powers of the chosen constants (solved exactly over the
rationals) and the result is rebuilt in the other direction.

Temperatures in degC or degF are affine: the tool refuses them unless the call says whether the number is an
absolute temperature or a difference. Units outside the table are refused with the closest names.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any, Literal

import mpmath
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .dimensions import (
    BASE_UNITS,
    DERIVED_UNITS,
    ZERO,
    Dim,
    dim_mul,
    dim_pow,
    dim_text,
)
from .errors import MinervaMathError, ParseError
from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .latexprint import to_latex
from .models import Status

mpmath.mp.dps = 60

R = sp.Rational
PI = sp.pi
C_SI = 299_792_458  # exact (SI 2019)
H_SI = R(662_607_015, 10**42)  # exact
E_SI = R(1_602_176_634, 10**28)  # exact
KB_SI = R(1_380_649, 10**29)  # exact
# CODATA 2022 vacuum electric permittivity: 8.8541878188(14)e-12 F/m, a MEASURED value.
EPS0_SI = R(88_541_878_188, 10**22)
EPS0_REL_UNCERTAINTY = "1.6e-10"


@dataclass(frozen=True)
class UnitDef:
    """One unit of the table. `factor` is the table (route A) value in `si`; `definition` is route B."""

    factor: sp.Expr
    si: str
    definition: tuple[sp.Expr, str] | None  # (coefficient, unit expression of other table units)
    prefixable: bool
    note: str = ""
    convention: str | None = None


def _u(
    factor: sp.Expr | int,
    si: str,
    definition: tuple[sp.Expr | int, str] | None = None,
    *,
    prefixable: bool = False,
    note: str = "",
    convention: str | None = None,
) -> UnitDef:
    d = None if definition is None else (sp.sympify(definition[0]), definition[1])
    return UnitDef(sp.sympify(factor), si, d, prefixable, note, convention)


_SI_NAMES = [*BASE_UNITS, *DERIVED_UNITS]
UNITS: dict[str, UnitDef] = {
    name: _u(1, name, prefixable=name not in ("kg", "rad")) for name in _SI_NAMES if name != "kg"
}
UNITS["kg"] = _u(1, "kg")  # base unit; prefixes are applied to the gram
UNITS["rad"] = _u(1, "rad")
UNITS.update(
    {
        "g": _u(R(1, 1000), "kg", (R(1, 1000), "kg"), prefixable=True),
        "min": _u(60, "s", (60, "s")),
        "h": _u(3600, "s", (60, "min")),
        "d": _u(86_400, "s", (24, "h")),
        "yr": _u(
            31_557_600,
            "s",
            (R(36525, 100), "d"),
            note="Julian year, exactly 365.25 days of 86400 s",
        ),
        "eV": _u(E_SI, "J", (E_SI, "C*V"), prefixable=True, note="exact since the 2019 SI"),
        "erg": _u(R(1, 10**7), "J", (1, "g*cm**2/s**2"), prefixable=True),
        "dyn": _u(R(1, 10**5), "N", (1, "g*cm/s**2"), prefixable=True),
        "G": _u(
            R(1, 10**4),
            "T",
            (R(1, 10**4), "T"),
            prefixable=True,
            note="gauss, Gaussian-CGS magnetic flux density: 1 G = 1e-4 T",
            convention="gaussian_cgs",
        ),
        "statC": _u(
            R(1, 10 * C_SI),
            "C",
            # Gaussian: q^2 = F r^2 with 4 pi eps0 := 1e7 / c^2 (c in m/s, the standard CGS convention)
            (sp.sqrt(R(10**7, C_SI**2) * R(1, 10**5) * R(1, 10**4)), "C"),
            note=(
                "statcoulomb, Gaussian-CGS charge. Only the amount of charge is converted (1 statC = "
                "1/(10 c) C with c in m/s, i.e. 4 pi eps0 = 1e7/c^2); its dimension in the Gaussian system "
                "is g^(1/2) cm^(3/2) s^-1, which is not an SI dimension"
            ),
            convention="gaussian_cgs",
        ),
        "angstrom": _u(R(1, 10**10), "m", (R(1, 10**10), "m")),
        "fermi": _u(R(1, 10**15), "m", (1, "fm")),
        "barn": _u(R(1, 10**28), "m**2", (R(1, 10**28), "m**2"), prefixable=True),
        "atm": _u(101_325, "Pa", (101_325, "Pa"), note="standard atmosphere, exact"),
        "bar": _u(10**5, "Pa", (10**5, "Pa"), prefixable=True),
        "torr": _u(
            R(101_325, 760), "Pa", (R(1, 760), "atm"), note="1/760 of a standard atmosphere"
        ),
        "cal": _u(
            R(4184, 1000),
            "J",
            (R(4184, 1000), "J"),
            prefixable=True,
            note="thermochemical calorie, exactly 4.184 J (not the 4.1868 J international calorie)",
        ),
        "au": _u(
            149_597_870_700, "m", (149_597_870_700, "m"), note="astronomical unit (IAU 2012), exact"
        ),
        "pc": _u(
            648_000 * 149_597_870_700 / PI,
            "m",
            (648_000 / PI, "au"),
            prefixable=True,
            note="parsec = 648000/pi au (IAU 2015)",
        ),
        "ly": _u(
            C_SI * 31_557_600,
            "m",
            (C_SI, "m/s*yr"),
            note="light-year = c x one Julian year",
        ),
        "deg": _u(PI / 180, "rad", (PI / 180, "rad"), note="degree of arc, pi/180 rad"),
        # Kelvin-sized temperature differences; the affine scales are handled separately.
        "degC_diff": _u(1, "K", (1, "K")),
        "degF_diff": _u(R(5, 9), "K", (R(5, 9), "K")),
    }
)

ALIASES = {
    "minute": "min",
    "minutes": "min",
    "hour": "h",
    "hr": "h",
    "day": "d",
    "year": "yr",
    "years": "yr",
    "gram": "g",
    "grams": "g",
    "metre": "m",
    "meter": "m",
    "second": "s",
    "sec": "s",
    "Å": "angstrom",
    "Angstrom": "angstrom",
    "ångström": "angstrom",
    "Ω": "ohm",
    "gauss": "G",
    "statcoulomb": "statC",
    "esu": "statC",
    "dyne": "dyn",
    "lightyear": "ly",
    "light-year": "ly",
    "parsec": "pc",
    "AU": "au",
    "degree": "deg",
    "degrees": "deg",
    "°": "deg",
    "calorie": "cal",
    "cal_th": "cal",
    "kelvin": "K",
    "joule": "J",
    "newton": "N",
    "pascal": "Pa",
    "tesla": "T",
    "coulomb": "C",
    "volt": "V",
    "watt": "W",
    "hertz": "Hz",
    "femtometre": "fm",
    "femtometer": "fm",
    "electronvolt": "eV",
    "micron": "um",
}

PREFIXES: dict[str, int] = {
    "Q": 30, "R": 27, "Y": 24, "Z": 21, "E": 18, "P": 15, "T": 12, "G": 9, "M": 6, "k": 3, "h": 2,
    "da": 1, "d": -1, "c": -2, "m": -3, "u": -6, "µ": -6, "μ": -6, "n": -9, "p": -12, "f": -15,
    "a": -18, "z": -21, "y": -24, "r": -27, "q": -30,
}  # fmt: skip

# Unit names written out. A word has one reading, so its capitals do not matter ("Kelvin", "Hours"); a symbol keeps
# its capitals ("meV" and "MeV" differ by a factor of one billion).
_WORDS: dict[str, str] = {
    "metre": "m", "meter": "m", "gram": "g", "second": "s", "minute": "min", "hour": "h", "day": "d", "year": "yr",
    "ampere": "A", "kelvin": "K", "mole": "mol", "joule": "J", "newton": "N", "pascal": "Pa", "tesla": "T",
    "coulomb": "C", "volt": "V", "watt": "W", "hertz": "Hz", "farad": "F", "electronvolt": "eV", "calorie": "cal",
    "parsec": "pc", "gauss": "G", "dyne": "dyn", "erg": "erg", "barn": "barn", "bar": "bar", "atmosphere": "atm",
    "angstrom": "angstrom", "lightyear": "ly", "light-year": "ly", "degree": "deg", "radian": "rad",
}  # fmt: skip
_WORD_PREFIXES: dict[str, int] = {
    "exa": 18, "peta": 15, "tera": 12, "giga": 9, "mega": 6, "kilo": 3, "hecto": 2, "deci": -1, "centi": -2,
    "milli": -3, "micro": -6, "nano": -9, "pico": -12, "femto": -15, "atto": -18,
}  # fmt: skip
_AFFINE_NAMES = {
    "°C": "degC", "°F": "degF", "celsius": "degC", "centigrade": "degC", "fahrenheit": "degF",
}  # fmt: skip

# absolute value in K = scale * value + offset
_AFFINE_SPEC = {
    "degC": (Fraction(1), Fraction(27315, 100)),
    "degF": (Fraction(5, 9), Fraction(45967, 100) * Fraction(5, 9)),
}

MAX_UNIT_TEXT = 120
MAX_FRACTION_DIGITS = 24  # numerator and denominator together; a longer fraction is unreadable


class UnitRefusal(MinervaMathError):
    """The unit text names something outside the table or breaks a convention rule."""


# --- reading a unit expression -------------------------------------------------------------------
_TOKEN = re.compile(r"\s*(\*\*|[*/^()]|-?\d+|[^\s*/^()\d][^\s*/^()]*)")


@dataclass
class Value:
    factor: sp.Expr  # route A or B number, in coherent SI
    dim: Dim
    used: dict[str, Fraction]  # table names (with prefix split off) -> exponent, for notes
    conventions: set[str]
    prefixed: bool = False


def _tokens(text: str) -> list[str]:
    text = (
        text.strip()
        .replace("·", "*")
        .replace("⋅", "*")
        .replace("\u2212", "-")
        .replace("²", "^2")
        .replace("³", "^3")
    )
    if not text or len(text) > MAX_UNIT_TEXT:
        raise UnitRefusal("give a unit expression of at most 120 characters")
    out: list[str] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise UnitRefusal(f"cannot read the unit text near {text[pos : pos + 10]!r}")
        out.append(m.group(1))
        pos = m.end()
    return out


def _read_word(name: str) -> tuple[str, int] | None:
    """(table name, power of ten) of a unit written out in words, singular or plural: `hours`, `kilometers`."""
    word = name.casefold()
    for text in (word, word.removesuffix("s")):
        if text in _WORDS:
            return _WORDS[text], 0
        for prefix, power in _WORD_PREFIXES.items():
            unit = _WORDS.get(text.removeprefix(prefix)) if text.startswith(prefix) else None
            if unit is not None and UNITS[unit].prefixable:
                return unit, power
    return None


def _split_name(name: str) -> tuple[str, int, UnitDef]:
    """(table name, power of ten of the SI prefix, row) for a unit name, or a refusal with close names."""
    name = ALIASES.get(name, name)
    if name in UNITS:
        return name, 0, UNITS[name]
    for prefix in sorted(PREFIXES, key=len, reverse=True):
        if name.startswith(prefix) and len(name) > len(prefix):
            rest = ALIASES.get(name[len(prefix) :], name[len(prefix) :])
            row = UNITS.get(rest)
            if row is not None and row.prefixable:
                return rest, PREFIXES[prefix], row
    if (word := _read_word(name)) is not None:
        return word[0], word[1], UNITS[word[0]]
    if name in ("degC", "degF", "degK") or affine_name(name):
        raise UnitRefusal(
            f"{name} is an affine temperature scale: it can only be converted as a bare unit, and the call must "
            "say whether the number is an absolute temperature or a temperature difference"
        )
    pool = [*UNITS, *ALIASES]
    close = difflib.get_close_matches(name, pool, n=4, cutoff=0.5)
    hint = f" Closest known units: {', '.join(close)}." if close else ""
    raise UnitRefusal(
        f"unit {name!r} is not in the table.{hint} Known units: SI base and derived units with prefixes, g, min, h, d, "
        "yr, eV, erg, dyn, G, statC, angstrom, fermi, barn, atm, bar, torr, cal, au, pc, ly, deg."
    )


def affine_name(text: str) -> str | None:
    """`degC` or `degF` for a bare temperature scale in any of its spellings, else None."""
    name = text.strip()
    name = _AFFINE_NAMES.get(name, _AFFINE_NAMES.get(name.casefold(), name))
    return name if name in _AFFINE_SPEC else None


class _Reader:
    def __init__(self, text: str, route: str) -> None:
        self.tokens = _tokens(text)
        self.pos = 0
        self.route = route

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def expr(self) -> Value:
        left = self.term()
        while (tok := self.peek()) is not None and tok != ")":
            if tok in ("*", "/"):
                self.pos += 1
                right = self.term()
                left = _combine(left, right, Fraction(1 if tok == "*" else -1))
            else:  # juxtaposition: kg m s^-2
                right = self.term()
                left = _combine(left, right, Fraction(1))
        return left

    def term(self) -> Value:
        base = self.atom()
        tok = self.peek()
        if tok in ("^", "**"):
            self.pos += 1
            return _power(base, self.exponent(False))
        return base

    def exponent(self, fractional: bool) -> Fraction:
        tok = self.peek()
        if tok == "(":
            self.pos += 1
            value = self.exponent(True)
            if self.peek() != ")":
                raise UnitRefusal("unbalanced parenthesis in a unit exponent")
            self.pos += 1
            return value
        if tok is None or not re.fullmatch(r"-?\d+", tok):
            raise UnitRefusal("exponents of units are rational numbers such as 2, -1 or (1/2)")
        self.pos += 1
        value = Fraction(int(tok))
        if fractional and self.peek() == "/":
            self.pos += 1
            den = self.peek()
            if den is None or not re.fullmatch(r"\d+", den) or int(den) == 0:
                raise UnitRefusal("a fractional exponent needs a positive integer denominator")
            self.pos += 1
            value /= int(den)
        return value

    def atom(self) -> Value:
        tok = self.peek()
        if tok is None:
            raise UnitRefusal("the unit text ends early")
        self.pos += 1
        if tok == "(":
            inner = self.expr()
            if self.peek() != ")":
                raise UnitRefusal("unbalanced parenthesis in a unit")
            self.pos += 1
            return inner
        if tok == "1":
            return Value(sp.Integer(1), ZERO, {}, set())
        if re.fullmatch(r"-?\d+", tok):
            raise UnitRefusal("a unit carries no numeric factor; put the number in `value`")
        if tok in ("*", "/", "^", "**", ")"):
            raise UnitRefusal(f"misplaced {tok!r} in the unit text")
        return _named(tok, self.route)


def _combine(a: Value, b: Value, sign: Fraction) -> Value:
    used = dict(a.used)
    for k, v in b.used.items():
        used[k] = used.get(k, Fraction(0)) + sign * v
    dim = dim_mul(a.dim, dim_pow(b.dim, sign))
    return Value(
        a.factor * b.factor**sign if sign == 1 else a.factor / b.factor,
        dim,
        used,
        a.conventions | b.conventions,
    )


def _power(a: Value, e: Fraction) -> Value:
    return Value(
        a.factor ** sp.Rational(e.numerator, e.denominator),
        dim_pow(a.dim, e),
        {k: v * e for k, v in a.used.items()},
        set(a.conventions),
    )


def _si_dim(si: str) -> Dim:
    """Dimension of an SI unit expression by `dimensions` base-unit bookkeeping (route-independent of factors)."""
    from .dimensions import read_unit

    return read_unit(si)


def _named(name: str, route: str) -> Value:
    base, power, row = _split_name(name)
    if route == "table":
        factor = row.factor * sp.Integer(10) ** power
        dim = _si_dim(row.si)
    else:
        if row.definition is None:
            factor, dim = sp.Integer(1), _si_dim(row.si)
        else:
            coefficient, expression = row.definition
            inner = _Reader(expression, route).expr()
            factor, dim = coefficient * inner.factor, inner.dim
        factor = factor * sp.Integer(10) ** power
    conventions = {row.convention} if row.convention else set()
    return Value(sp.sympify(factor), dim, {base: Fraction(1)}, conventions, prefixed=power != 0)


def read(text: str, route: str) -> Value:
    reader = _Reader(text, route)
    value = reader.expr()
    if reader.peek() is not None:
        raise UnitRefusal("unbalanced parenthesis or stray text in the unit")
    return value


def same_unit(a: str, b: str) -> bool:
    """True if two unit texts name the same unit (`h` and `hours`, `degC` and `°C`; never `meV` and `MeV`)."""
    if (scale := affine_name(a)) or affine_name(b):
        return scale == affine_name(b)
    try:
        x, y = read(a, "table"), read(b, "table")
    except MinervaMathError:
        return False
    return x.dim == y.dim and sp.simplify(x.factor - y.factor) == 0


def unit_dimension(text: str) -> Dim:
    """Dimension of a unit expression made of table units (used by `check_units`); affine scales refused."""
    return read(text, "table").dim


# --- model ----------------------------------------------------------------------------------------
Number = Annotated[str, Field(min_length=1, max_length=60)]
UnitText = Annotated[str, Field(min_length=1, max_length=MAX_UNIT_TEXT)]
NaturalConstant = Literal["hbar", "c", "k_B", "heaviside_lorentz", "gaussian"]


class ConvertUnitsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Number = Field(
        description="The number to convert: an integer, decimal or fraction (read exactly: 0.1 is 1/10)."
    )
    from_unit: UnitText = Field(
        description="The unit the value is in, such as `GeV`, `erg/cm^2/s`, `kcal`, `Mpc`."
    )
    to_unit: UnitText = Field(description="The unit to convert to.")
    natural_constants: list[NaturalConstant] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "ONLY for natural units, and the user's choice, never a default: the constants set to 1. "
            "`hbar`, `c`, `k_B`; for electromagnetism `heaviside_lorentz` (eps0 = 1) or `gaussian` "
            "(4 pi eps0 = 1), not both. Leave empty for an ordinary conversion between like dimensions."
        ),
    )
    temperature_kind: Literal["absolute", "difference"] | None = Field(
        default=None,
        description="Needed only for degC or degF: `absolute` for a reading on that scale, `difference` for a change.",
    )


def _parse_number(text: str) -> sp.Rational:
    t = text.strip()
    if "," in t:
        raise UnitRefusal("Use a decimal point and omit grouping separators in the value.")
    if not re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?|[+-]?\d+\s*/\s*\d+", t):
        raise UnitRefusal("`value` must be an integer, a decimal or a fraction such as 3/8")
    if "/" in t:
        num, den = t.split("/")
        if int(den) == 0:
            raise UnitRefusal("division by zero in `value`")
        return R(int(num), int(den))
    return sp.nsimplify(sp.Float(0) + 0, rational=True) * 0 + R(*_decimal_fraction(t))


def _decimal_fraction(t: str) -> tuple[int, int]:
    d = Decimal(t)
    sign, digits, exp = d.as_tuple()
    n = int("".join(map(str, digits))) * (-1 if sign else 1)
    e = int(exp)
    return (n * 10**e, 1) if e >= 0 else (n, 10 ** (-e))


def _digits(x: sp.Expr, n: int = 20) -> str:
    if x.is_Integer:
        return str(x)
    mantissa, e, exponent = str(sp.N(x, n)).partition("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return mantissa + e + exponent


def _display_conversion(request: ConvertUnitsInput, result: sp.Expr, measured: bool = False) -> str:
    """An exact factor can still yield a rounded decimal in the summary."""
    digits = _digits(result)
    exact = not measured and result.is_Rational and R(digits) == result
    return (
        f"{request.value} {request.from_unit} {'=' if exact else '≈'} {digits} {request.to_unit}"
        + (" (exact)" if exact else "")
    )


_CONSTANTS: dict[str, tuple[str, sp.Expr, str]] = {
    # name -> (SI unit text for its dimension, SI value, how it is known)
    "hbar": ("J*s", H_SI / (2 * PI), "exact (h is exact in the 2019 SI)"),
    "c": ("m/s", sp.Integer(C_SI), "exact"),
    "k_B": ("J/K", KB_SI, "exact"),
    "heaviside_lorentz": (
        "F/m",
        EPS0_SI,
        f"MEASURED, CODATA 2022 vacuum permittivity, relative uncertainty {EPS0_REL_UNCERTAINTY}",
    ),
    "gaussian": (
        "F/m",
        4 * PI * EPS0_SI,
        f"MEASURED, CODATA 2022 vacuum permittivity, relative uncertainty {EPS0_REL_UNCERTAINTY}",
    ),
}


def _solve_powers(delta: Dim, constants: Sequence[str]) -> list[Fraction] | None:
    columns = [_si_dim(_CONSTANTS[c][0]) for c in constants]
    matrix = sp.Matrix(
        [
            [sp.Rational(col[i].numerator, col[i].denominator) for col in columns]
            for i in range(len(BASE_UNITS))
        ]
    )
    if matrix.rank() != len(constants):
        raise UnitRefusal("the chosen natural constants are not independent")
    rhs = sp.Matrix([sp.Rational(x.numerator, x.denominator) for x in delta])
    symbols = sp.symbols(f"k0:{len(constants)}")
    solution = sp.linsolve((matrix, rhs), *symbols)
    if not solution:
        return None
    (row,) = solution
    return [Fraction(int(v.p), int(v.q)) for v in row]


def _affine(unit: str, kind: str | None) -> tuple[Fraction, Fraction] | None:
    """(scale, offset) to kelvin for a bare degC / degF, honouring the stated kind; None if not affine."""
    base = affine_name(unit)
    if base is None:
        return None
    if kind is None:
        raise UnitRefusal(
            f"{base} is an affine temperature scale: say whether the value is an absolute temperature "
            "(`temperature_kind` = absolute) or a temperature difference (= difference); the two convert differently"
        )
    scale, offset = _AFFINE_SPEC[base]
    return (scale, offset if kind == "absolute" else Fraction(0))


def _fmt_frac(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def convert_units(request: ConvertUnitsInput) -> FieldToolReport:
    try:
        return _convert(request)
    except UnitRefusal as exc:
        return FieldToolReport(status=Status.UNSUPPORTED, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(status=Status.PARSE_ERROR, message=str(exc))


def _convert(request: ConvertUnitsInput) -> FieldToolReport:
    value = _parse_number(request.value)
    constants = list(request.natural_constants)
    if len(set(constants)) != len(constants):
        raise UnitRefusal("list each natural constant once")
    if "heaviside_lorentz" in constants and "gaussian" in constants:
        raise UnitRefusal(
            "choose one electromagnetic natural-unit convention: heaviside_lorentz or gaussian"
        )

    a_from = _affine(request.from_unit, request.temperature_kind)
    a_to = _affine(request.to_unit, request.temperature_kind)
    if a_from or a_to:
        return _convert_affine(value, request, a_from, a_to, constants)

    conditions: list[str] = []
    checks: list[FieldToolCheck] = []
    start = {r: read(request.from_unit, r) for r in ("table", "definition")}
    end = {r: read(request.to_unit, r) for r in ("table", "definition")}

    # Dimension bookkeeping, route B: from the definitions, and route A: from the stored SI units.
    dim_from, dim_to = start["table"].dim, end["table"].dim
    checks.append(
        FieldToolCheck(
            name="the dimension rebuilt from each unit's definition equals the dimension of its SI unit",
            passed=start["definition"].dim == dim_from and end["definition"].dim == dim_to,
        )
    )

    measured = False
    natural_factor = sp.Integer(1)
    used_constants: list[tuple[str, Fraction]] = []
    if dim_from == dim_to:
        if constants:
            conditions.append(
                "Natural constants were given but not needed: the dimensions already agree."
            )
    else:
        delta = tuple(a - b for a, b in zip(dim_from, dim_to, strict=True))
        if not constants:
            raise UnitRefusal(
                f"{request.from_unit} has dimension [{dim_text(dim_from)}] and {request.to_unit} has "
                f"[{dim_text(dim_to)}], so there is no conversion factor between them in ordinary units. "
                "For natural units, the convention is yours: say which constants are set to 1 "
                "(hbar, c, k_B, and heaviside_lorentz or gaussian for charge)."
            )
        powers = _solve_powers(delta, constants)
        if powers is None:
            raise UnitRefusal(
                f"the dimension difference [{dim_text(delta)}] between the units is not a product of powers of "
                f"{', '.join(constants)}: with those constants set to 1 these quantities are still different "
                "(for example a temperature needs k_B = 1, a charge needs an electromagnetic convention)"
            )
        for name, k in zip(constants, powers, strict=True):
            natural_factor *= _CONSTANTS[name][1] ** sp.Rational(k.numerator, k.denominator)
            if k != 0:
                used_constants.append((name, k))
        # independent re-derivation of the dimension: base-unit bookkeeping of the product of the constants
        rebuilt: Dim = dim_to
        for cname, k in used_constants:
            rebuilt = dim_mul(rebuilt, dim_pow(_si_dim(_CONSTANTS[cname][0]), k))
        checks.append(
            FieldToolCheck(
                name="the unit, times the chosen constants to the solved powers, has the dimension of the quantity converted from",
                passed=rebuilt == dim_from,
            )
        )
        conditions.append(
            "Natural units with "
            + ", ".join(
                f"{c} = 1"
                if c not in ("heaviside_lorentz", "gaussian")
                else (
                    "eps0 = 1 (Heaviside-Lorentz)"
                    if c == "heaviside_lorentz"
                    else "4 pi eps0 = 1 (Gaussian)"
                )
                for c in constants
            )
            + ". Restored constants: "
            + (", ".join(f"{n}^{_fmt_frac(k)}" for n, k in used_constants) or "none")
            + "."
        )
        for cname, power in used_constants:
            if "MEASURED" in _CONSTANTS[cname][2]:
                measured = True
                uncertainty = abs(power) * float(EPS0_REL_UNCERTAINTY)
                conditions.append(
                    f"The permittivity is measured (CODATA 2022). Its contribution to the "
                    f"factor's relative uncertainty is approximately {uncertainty:.2g}."
                )
                break

    factor_a = start["table"].factor / (end["table"].factor * natural_factor)
    factor_b = start["definition"].factor / (end["definition"].factor * natural_factor)
    agree = _agree(factor_a, factor_b)
    checks.append(
        FieldToolCheck(
            name="the factor from the table equals the factor rebuilt from the unit definitions (60 digits)",
            passed=agree,
        )
    )
    if not all(c.passed for c in checks):
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="Two routes to the conversion factor did not agree, so nothing is shown.",
            checks=checks,
        )
    result = sp.simplify(value * factor_a)
    factor = sp.simplify(factor_a)
    precision = (
        "measured constant"
        if measured
        else ("exact" if _shown_exactly(result) else "shown to 20 significant digits")
    )
    rows = [
        FieldToolRow(
            label="Result",
            latex=rf"{_result_latex(value)}\ \mathrm{{{_tex_unit(request.from_unit)}}} {_relation(result, measured)} {_result_latex(result)}\ \mathrm{{{_tex_unit(request.to_unit)}}}",
            condition=precision,
        ),
        FieldToolRow(
            label="Factor",
            latex=rf"1\ \mathrm{{{_tex_unit(request.from_unit)}}} {_relation(factor, measured)} {_result_latex(factor)}\ \mathrm{{{_tex_unit(request.to_unit)}}}",
        ),
    ]
    notes = sorted(
        {
            f"{n}: {UNITS[n].note}"
            for v in (start["table"], end["table"])
            for n in v.used
            if UNITS[n].note
        }
    )
    conditions += notes
    for conv in sorted(start["table"].conventions | end["table"].conventions):
        conditions.append(
            "Gaussian-CGS convention: "
            + (
                "electric charge and magnetic field strength are converted as amounts, 1 statC = 1/(10c) C and 1 G = 1e-4 T."
                if conv == "gaussian_cgs"
                else conv
            )
        )
    return FieldToolReport(
        status=Status.OK,
        message=_display_conversion(request, result, measured),
        rows=rows,
        checks=checks,
        conditions=conditions,
    )


def _agree(a: sp.Expr, b: sp.Expr) -> bool:
    if a.is_Rational and b.is_Rational:
        return bool(a == b)
    x, y = mpmath.mpf(str(sp.N(a, 60))), mpmath.mpf(str(sp.N(b, 60)))
    return bool(x != 0 and abs(x - y) / abs(x) < mpmath.mpf(10) ** -50) or bool(x == y)


def _tex_unit(text: str) -> str:
    """LaTeX for a unit text: exponents braced, products thin-spaced (the text is escaped, not evaluated)."""
    t = text.replace("**", "^")
    t = re.sub(r"\^\s*(\(?-?[0-9/]+\)?)", lambda m: "^{" + m.group(1).strip("()") + "}", t)
    return t.replace("*", r"\,").replace(" ", r"\,")


def _shown_exactly(x: sp.Expr) -> bool:
    """True if `_result_latex` writes `x` with no rounding."""
    return bool(x.is_Rational) and (R(_digits(x)) == x or len(f"{x.p}{x.q}") <= MAX_FRACTION_DIGITS)


def _relation(x: sp.Expr, measured: bool) -> str:
    return "=" if _shown_exactly(x) and not measured else r"\approx"


def _result_latex(x: sp.Expr) -> str:
    """A decimal where 20 digits hold the exact number, a short fraction such as 100/3, and otherwise a decimal
    rounded to 20 digits (`_relation` then says so). Very large and very small numbers are in scientific form."""
    if x.is_Integer and abs(x) < 10**15:
        return to_latex(x)
    if _shown_exactly(x) and R(_digits(x)) != x:
        return to_latex(x)
    if R(1, 10**5) <= abs(x) < 10**9:
        return f"{Decimal(_digits(x)):f}"
    return _sci(x)


def _sci(x: sp.Expr) -> str:
    mantissa, _, exponent = f"{Decimal(str(sp.N(x, 20))):.19e}".partition("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def _convert_affine(
    value: sp.Rational,
    request: ConvertUnitsInput,
    a_from: tuple[Fraction, Fraction] | None,
    a_to: tuple[Fraction, Fraction] | None,
    constants: Sequence[str],
) -> FieldToolReport:
    if constants:
        raise UnitRefusal(
            "natural units are not combined with degC or degF; convert through kelvin"
        )

    def to_kelvin(v: sp.Rational, unit: str, aff: tuple[Fraction, Fraction] | None) -> sp.Rational:
        if aff is None:
            r = read(unit, "table")
            if r.dim != _si_dim("K"):
                raise UnitRefusal(f"{unit} is not a temperature unit")
            return sp.simplify(v * r.factor)
        scale, offset = aff
        return v * R(scale.numerator, scale.denominator) + R(offset.numerator, offset.denominator)

    def from_kelvin(k: sp.Expr, unit: str, aff: tuple[Fraction, Fraction] | None) -> sp.Expr:
        if aff is None:
            return sp.simplify(k / read(unit, "table").factor)
        scale, offset = aff
        return (k - R(offset.numerator, offset.denominator)) / R(scale.numerator, scale.denominator)

    # Validate both ends before doing arithmetic. An inverse using the same
    # wrong scale would still round-trip, so check its definition separately.
    for unit, affine in ((request.from_unit, a_from), (request.to_unit, a_to)):
        if affine is None:
            table = read(unit, "table")
            definition = read(unit, "definition")
            if table.dim != _si_dim("K") or definition.dim != table.dim:
                raise UnitRefusal(f"{unit} is not a temperature unit")
            if not _agree(table.factor, definition.factor):
                return FieldToolReport(
                    status=Status.NOT_VERIFIED, message="Temperature scales disagree."
                )
    kelvin = to_kelvin(value, request.from_unit, a_from)
    result = from_kelvin(kelvin, request.to_unit, a_to)
    back = to_kelvin(result, request.to_unit, a_to)
    # second route: the inverse mapping returns the starting number
    back_value = from_kelvin(back, request.from_unit, a_from)
    checks = [
        FieldToolCheck(
            name="converting the result back returns the starting number exactly",
            passed=sp.simplify(back_value - value) == 0,
        )
    ]
    kind = request.temperature_kind
    reading = "an absolute temperature" if kind == "absolute" else "a temperature difference"
    if kind == "absolute" and (a_from or a_to) and kelvin < 0:
        return FieldToolReport(
            status=Status.CONDITIONS_NOT_SATISFIED,
            message=f"That absolute temperature is {kelvin} K, below absolute zero.",
        )
    if not all(c.passed for c in checks):
        return FieldToolReport(
            status=Status.NOT_VERIFIED, message="The round trip failed.", checks=checks
        )
    return FieldToolReport(
        status=Status.OK,
        message=f"{_display_conversion(request, result)}, read as {reading}.",
        rows=[
            FieldToolRow(
                label="Result",
                latex=rf"{_result_latex(value)}\ \mathrm{{{_tex_unit(request.from_unit)}}} {_relation(sp.simplify(result), False)} {_result_latex(sp.simplify(result))}\ \mathrm{{{_tex_unit(request.to_unit)}}}",
                condition=reading.partition(" ")[2],
            )
        ],
        checks=checks,
        conditions=[
            "degC and degF are affine scales: an absolute temperature has the offset 273.15 K, a difference does not."
        ],
    )


def op_convert_units(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = ConvertUnitsInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the convert_units arguments (value, from_unit, to_unit).",
        ).model_dump(mode="json")
    return convert_units(request).model_dump(mode="json")


__all__ = [
    "UNITS",
    "ConvertUnitsInput",
    "ParseError",
    "UnitRefusal",
    "affine_name",
    "convert_units",
    "op_convert_units",
    "same_unit",
    "unit_dimension",
]
