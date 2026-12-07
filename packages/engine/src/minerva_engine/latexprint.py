"""LaTeX output for every expression Minerva shows.

One printer, one convention: the constants are upright (``\\mathrm{e}``, ``\\mathrm{i}``) and a bare
``e`` or ``i`` in output is always a user symbol. ``latexparse`` reads ``\\mathrm{e}`` and
``\\mathrm{i}`` back as the constants, so printed output survives a round trip. Inverse
trigonometric functions use the full ``\\arcsin`` family the parser accepts, not ``\\operatorname{asin}``.
Velocities and accelerations (the symbols ``q_dot`` and ``q_ddot`` the parser makes of ``\\dot{q}`` and
``\\ddot{q}``) print with the dot, so they read back as the same symbol; ``X_tilde``, ``X_hat`` and ``X_check`` (what the
parser makes of ``\\tilde{X}``, ``\\hat{X}``, ``\\check{X}``) print with their decoration.
"""

from __future__ import annotations

import re
from typing import Any

import sympy as sp
from sympy.printing.latex import LatexPrinter
from sympy.printing.str import StrPrinter

# `theta_dot`, `x_ddot`, `theta_1_dot`: a head, at most one subscript, then the derivative suffix.
_VELOCITY_NAME = re.compile(
    r"^(?P<head>[A-Za-z][A-Za-z0-9]*)(?:_(?P<sub>[A-Za-z0-9]+))?_(?P<kind>dot|ddot|tilde|hat|check)$"
)
_SUFFIXES = frozenset({"dot", "ddot", "tilde", "hat", "check"})


class MinervaLatexPrinter(LatexPrinter):  # type: ignore[misc]
    def _print(self, expr: Any, **kwargs: Any) -> str:
        # `Exp1` carries its own `_latex` method, which the base printer prefers over `_print_Exp1`.
        if expr is sp.E:
            return r"\mathrm{e}"
        return str(super()._print(expr, **kwargs))

    def _print_Symbol(self, expr: sp.Symbol, style: str = "plain") -> str:
        """`theta_dot` is `\\dot{\\theta}`, `theta_1_dot` is `\\dot{\\theta}_{1}` (as the parser reads
        `\\dot{\\theta}_1`). SymPy's default made `theta_{dot}`, and `x_{\\dot{d}}` of `x_ddot`. A name
        the caller maps in `symbol_names` keeps that mapping."""
        match = _VELOCITY_NAME.match(expr.name)
        if (
            expr in self._settings["symbol_names"]
            or match is None
            or match["head"] in _SUFFIXES
            or match["sub"] in _SUFFIXES
        ):
            return str(super()._print_Symbol(expr, style=style))
        head = str(super()._print_Symbol(sp.Symbol(match["head"])))
        tex = rf"\{match['kind']}{{{head}}}"
        if match["sub"] is not None:
            tex += f"_{{{super()._print_Symbol(sp.Symbol(match['sub']))}}}"
        return tex

    # Applied undefined functions print as f(r), their derivatives as f'(r), f''(r), f^{(n)}(r).
    # The parser reads f(r) back when f is declared (geometry); other operations never produce them.
    def _print_Function(self, expr: sp.Basic, exp: Any = None) -> str:
        if not isinstance(type(expr), sp.core.function.UndefinedFunction):
            return str(super()._print_Function(expr, exp=exp))
        args = ", ".join(str(self._print(a)) for a in expr.args)
        tex = rf"{self._print_Symbol(sp.Symbol(type(expr).__name__))}\left({args}\right)"
        return str(self._do_exponent(tex, exp))

    def _print_Derivative(self, expr: sp.Derivative) -> str:
        function = expr.expr
        if (
            isinstance(function, sp.Basic)
            and isinstance(type(function), sp.core.function.UndefinedFunction)
            and len(function.args) == 1
            and len(expr.variable_count) == 1
            and expr.variable_count[0][0] == function.args[0]
        ):
            order = int(expr.variable_count[0][1])
            name = str(self._print_Symbol(sp.Symbol(type(function).__name__)))
            args = str(self._print(function.args[0]))
            mark = "'" * order if order <= 3 else rf"^{{({order})}}"
            return rf"{name}{mark}\left({args}\right)"
        return str(super()._print_Derivative(expr))

    def _print_ExpBase(self, expr: sp.Basic, exp: Any = None) -> str:
        tex = rf"\mathrm{{e}}^{{{self._print(expr.args[0])}}}"
        return str(self._do_exponent(tex, exp))

    # Distributions print with the explicit names the parsers read back (\delta and \theta are
    # ordinary symbols in Minerva's input, so the SymPy defaults would not survive a round trip).
    def _print_DiracDelta(self, expr: sp.Basic, exp: Any = None) -> str:
        if len(expr.args) > 1:  # derivative order: not supported as input, shown honestly
            tex = rf"\operatorname{{DiracDelta}}\left({self._print(expr.args[0])}, {self._print(expr.args[1])}\right)"
        else:
            tex = rf"\operatorname{{DiracDelta}}\left({self._print(expr.args[0])}\right)"
        return str(self._do_exponent(tex, exp))

    def _print_Heaviside(self, expr: sp.Basic, exp: Any = None) -> str:
        # SymPy stores the value at 0 (default 1/2) as a second argument; show it only if it differs.
        if len(expr.args) > 1 and expr.args[1] != sp.S.Half:
            tex = rf"\operatorname{{Heaviside}}\left({self._print(expr.args[0])}, {self._print(expr.args[1])}\right)"
        else:
            tex = rf"\operatorname{{Heaviside}}\left({self._print(expr.args[0])}\right)"
        return str(self._do_exponent(tex, exp))

    def _print_PointDelta(self, expr: sp.Basic, exp: Any = None) -> str:
        """`delta^{(3)}(r - a)`: the source is a point of R^3, `(0, 0, 0)` is the origin."""
        source = expr.args
        if all(a == 0 for a in source):
            tex = r"\delta^{(3)}\left(\mathbf{r}\right)"
        else:
            parts = ", ".join(str(self._print(a)) for a in source)
            tex = rf"\delta^{{(3)}}\left(\mathbf{{r}}-\left({parts}\right)\right)"
        return str(self._do_exponent(tex, exp))

    # Real and imaginary parts print as `\\operatorname{Re}` / `\\operatorname{Im}`, which the parser reads back (SymPy's
    # default `\\operatorname{re}` is not read). The conjugate keeps SymPy's `\\overline{z}`: the LaTeX parser does not
    # read it (a bar is also a mean), so a conjugate is re-entered in text syntax, `conjugate(z)`.
    def _complex_part(self, word: str, expr: sp.Basic, exp: Any) -> str:
        tex = rf"\operatorname{{{word}}}\left({self._print(expr.args[0])}\right)"
        return str(self._do_exponent(tex, exp))

    def _print_re(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._complex_part("Re", expr, exp)

    def _print_im(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._complex_part("Im", expr, exp)

    def _print_beta(self, expr: sp.Basic, exp: Any = None) -> str:
        # SymPy prints the arguments of B(a, b) as raw names (alpha, not \\alpha)
        tex = rf"\operatorname{{B}}\left({self._print(expr.args[0])}, {self._print(expr.args[1])}\right)"
        return str(self._do_exponent(tex, exp))

    # Bessel functions print with the upright letter and the order as a subscript, which the parser reads back.
    def _bessel_tex(self, letter: str, expr: sp.Basic, exp: Any) -> str:
        tex = rf"\operatorname{{{letter}}}_{{{self._print(expr.args[0])}}}\left({self._print(expr.args[1])}\right)"
        return str(self._do_exponent(tex, exp))

    def _print_besselj(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._bessel_tex("J", expr, exp)

    def _print_bessely(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._bessel_tex("Y", expr, exp)

    def _print_besseli(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._bessel_tex("I", expr, exp)

    def _print_besselk(self, expr: sp.Basic, exp: Any = None) -> str:
        return self._bessel_tex("K", expr, exp)

    # Indexed data prints as x_{i}; sums and products as nested single-limit operators (SymPy's
    # multi-limit form is not something the parsers read), the term of an Add in parentheses.
    def _print_Indexed(self, expr: sp.Indexed) -> str:
        label = str(self._print(expr.base.label))
        return rf"{label}_{{{', '.join(str(self._print(i)) for i in expr.indices)}}}"

    def _print_IndexedBase(self, expr: sp.IndexedBase) -> str:
        return str(self._print(expr.label))

    def _big_operator(self, expr: sp.Basic, operator: str) -> str:
        body = expr.function
        text = str(self._print(body))
        if body.is_Add:
            text = rf"\left({text}\right)"
        for index, lower, upper in expr.limits:
            head = rf"{operator}_{{{self._print(index)}={self._print(lower)}}}^{{{self._print(upper)}}}"
            text = f"{head} {text}"
        return text

    def _print_Sum(self, expr: sp.Basic) -> str:
        return self._big_operator(expr, r"\sum")

    def _print_Product(self, expr: sp.Basic) -> str:
        return self._big_operator(expr, r"\prod")

    # `exp` is passed when the moment is the base of a power (`E[X]^2`): the bracket closes the base.
    def _print_Expectation(self, expr: sp.Basic, exp: str | None = None) -> str:
        text = rf"\mathbb{{E}}\left[{self._print(expr.args[0])}\right]"
        return text if exp is None else f"{text}^{{{exp}}}"

    def _print_Variance(self, expr: sp.Basic, exp: str | None = None) -> str:
        text = rf"\operatorname{{Var}}\left({self._print(expr.args[0])}\right)"
        return text if exp is None else f"{text}^{{{exp}}}"

    def _print_Covariance(self, expr: sp.Basic, exp: str | None = None) -> str:
        text = rf"\operatorname{{Cov}}\left({self._print(expr.args[0])}, {self._print(expr.args[1])}\right)"
        return text if exp is None else f"{text}^{{{exp}}}"


class MinervaTextPrinter(StrPrinter):  # type: ignore[misc]
    """Plain-text output that `textparse` reads back; expectations print as E[...], Var(...), Cov(...)."""

    def _print_Expectation(self, expr: sp.Basic) -> str:
        return f"E[{self._print(expr.args[0])}]"

    def _print_Variance(self, expr: sp.Basic) -> str:
        return f"Var({self._print(expr.args[0])})"

    def _print_Covariance(self, expr: sp.Basic) -> str:
        return f"Cov({self._print(expr.args[0])}, {self._print(expr.args[1])})"


_DEFAULTS: dict[str, Any] = {"imaginary_unit": "ri", "inv_trig_style": "full"}


def to_latex(expr: Any, **settings: Any) -> str:
    """Print ``expr`` as LaTeX with Minerva's constant convention."""
    return str(MinervaLatexPrinter({**_DEFAULTS, **settings}).doprint(expr))


def to_text(expr: Any) -> str:
    """Print ``expr`` in the plain-text syntax (``Sum(f, (i, 1, n))``, ``x[i]``, ``E[X]``)."""
    return str(MinervaTextPrinter().doprint(expr))
