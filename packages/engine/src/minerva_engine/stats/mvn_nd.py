"""The Normal distribution of three or four components (`stats/mvn.py` keeps the two-component case).

The exact algebra is the same as for two components (a precision matrix by the adjugate, the Schur
complement, `A Sigma A^T`), and the same refusals apply: a covariance that is not exactly symmetric, not
positive definite (decided by the leading principal minors) or singular is refused before anything is
computed, and an undecided sign is a premise of the result.

The independent check is **not** a quadrature. A nested quadrature takes minutes per integral above two
dimensions (see `docs/multivariate-normal.md`), so each result is checked at sample points against SciPy's
`multivariate_normal` and NumPy linear algebra, which share no code with the exact algebra:

* `density`: the printed density, read back, equals `scipy.stats.multivariate_normal.pdf` of the numeric
  mean and covariance at sample points (so it fixes the normalising constant and every entry of the
  precision matrix at once);
* `marginal`: the joint density factorises as marginal x conditional, `f(x) = f_a(x_a) f_{b|a}(x_b | x_a)`,
  with the printed marginal read back and the conditional built numerically (NumPy solve), against SciPy's
  joint density;
* `conditional`: `f(x_a = v, x_b) = f_a(v) f_{b|a}(x_b)` with the printed conditional read back, against
  SciPy's joint density;
* `affine`: the printed mean and covariance of `A X + b` equal NumPy's `A mu + b` and `A Sigma A^T`, and the
  characteristic function `exp(i s.m - s^T C s / 2)` of the printed result equals `exp(i s.b)` times the
  characteristic function of the original at `A^T s`, at sample frequency vectors;
* `moments`: the printed correlation matrix equals `D^{-1/2} Sigma D^{-1/2}` from NumPy.

Agreement is a relative difference below `REL_TOL`. Numerical agreement is evidence, not a proof.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import sympy as sp
from scipy.stats import multivariate_normal

from ..distributions.models import Condition
from ..latexprint import to_latex, to_text
from ..models import Limits, Status
from . import mvn as B
from .mvn_models import MvnCheck, MvnInput, MvnResult
from .numeric import sample_symbol

REL_TOL = 1e-9
MAX_DIM = 4
N_POINTS = 6


# --------------------------------------------------------------------------------------- model


class NModel:
    """A Normal model of 3 or 4 components: mean, covariance, names, and what is undecided."""

    def __init__(self, data: MvnInput, limits: Limits) -> None:
        d = len(data.mean)
        if not 3 <= d <= MAX_DIM:
            raise AssertionError("NModel is for three or four components")
        if len(data.covariance) != d or any(len(row) != d for row in data.covariance):
            raise B.MvnRefusal(
                Status.PARSE_ERROR, "parse_error", f"the covariance must be a {d} x {d} matrix"
            )
        self.d, self.data, self.limits = d, data, limits
        self.mu = [
            B._parse(t, data, limits, f"mean entry {k + 1}") for k, t in enumerate(data.mean)
        ]
        self.S = sp.Matrix(
            d,
            d,
            lambda i, j: B._parse(
                data.covariance[i][j], data, limits, f"covariance entry ({i + 1}, {j + 1})"
            ),
        )
        for i in range(d):
            for j in range(i + 1, d):
                if sp.simplify(self.S[i, j] - self.S[j, i]) != 0:
                    raise B.MvnRefusal(
                        Status.PARSE_ERROR,
                        "not_symmetric",
                        f"a covariance matrix is symmetric: entries ({i + 1}, {j + 1}) and "
                        f"({j + 1}, {i + 1}) differ (Minerva does not symmetrise it for you)",
                    )
        self.conditions: list[Condition] = []
        self.det = sp.factor(sp.expand(self.S.det()))
        self._positive_definite()
        B._Model._real_entries(self)  # type: ignore[arg-type]
        self.vars = self._variables()

    def _positive_definite(self) -> None:
        if sp.simplify(self.det) == 0:
            raise B.MvnRefusal(
                Status.UNSUPPORTED,
                "singular_covariance",
                "the covariance matrix is singular (its determinant is zero): the distribution has no "
                "density, and Minerva does not use a pseudoinverse",
            )
        for k in range(1, self.d + 1):
            minor = self.det if k == self.d else sp.factor(sp.expand(self.S[:k, :k].det()))
            label = (
                "\\Sigma_{11}"
                if k == 1
                else "\\det\\Sigma"
                if k == self.d
                else f"\\det\\Sigma_{{1:{k}}}"
            )
            latex = f"{label} = {to_latex(minor)} > 0"
            sign = sp.simplify(minor).is_positive
            if sign is False:
                raise B.MvnRefusal(
                    Status.CONDITIONS_NOT_SATISFIED,
                    "not_positive_definite",
                    f"the covariance matrix is not positive definite: {latex} fails",
                )
            if sign is None:
                self.conditions.append(
                    Condition(
                        latex=latex,
                        established=False,
                        how="positive definiteness (leading principal minors) is not decided by the "
                        "declared assumptions",
                        parameter="covariance",
                        role="given",
                    )
                )

    def _variables(self) -> list[sp.Symbol] | None:
        names = self.data.variables
        if names is None:
            return None
        if (
            len(names) != self.d
            or len(set(names)) != self.d
            or "e" in names
            or not all(B._NAME.fullmatch(n) for n in names)
        ):
            raise B.MvnRefusal(
                Status.PARSE_ERROR,
                "parse_error",
                f"name the {self.d} components with {self.d} distinct plain names",
            )
        used = {s.name for e in [*self.mu, *self.S] for s in e.free_symbols}
        if used & set(names):
            raise B.MvnRefusal(
                Status.PARSE_ERROR,
                "parse_error",
                "a component name is also a symbol of the mean or the covariance",
            )
        return [sp.Symbol(n, real=True) for n in names]

    def need_variables(self) -> list[sp.Symbol]:
        if self.vars is None:
            raise B.MvnRefusal(
                Status.PARSE_ERROR,
                "variables_missing",
                f"name the {self.d} components (variables) for this operation",
            )
        return self.vars

    def index_of(self, name: str, what: str) -> int:
        for k, v in enumerate(self.need_variables()):
            if v.name == name:
                return k
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "index_invalid",
            f"{what} must be one of the components ({', '.join(v.name for v in self.need_variables())})",
        )


# --------------------------------------------------------------------------------- exact algebra


def _inverse(matrix: sp.Matrix) -> sp.Matrix:
    """The inverse by the adjugate, each entry tidied (no SymPy `inv`, which may pick a pivot)."""
    det = sp.factor(sp.expand(matrix.det()))
    adj = matrix.adjugate()
    return sp.Matrix(matrix.rows, matrix.cols, lambda i, j: B._tidy(sp.cancel(adj[i, j] / det)))


def _precision(cov: sp.Matrix) -> sp.Matrix:
    return _inverse(cov)


def _gauss_density(names: list[sp.Symbol], mean: list[sp.Expr], cov: sp.Matrix) -> sp.Expr:
    k = len(names)
    if k == 1:
        return B._normal_1d(names[0], mean[0], cov[0, 0])
    det = sp.factor(sp.expand(cov.det()))
    prec = _precision(cov)
    dx = [v - mu for v, mu in zip(names, mean, strict=True)]
    q = sum(
        (1 if i == j else 2) * prec[i, j] * dx[i] * dx[j] for i in range(k) for j in range(i, k)
    )
    return sp.exp(-q / 2) / ((2 * sp.pi) ** sp.Rational(k, 2) * sp.sqrt(det))


def _correlation(cov: sp.Matrix) -> sp.Matrix:
    k = cov.rows
    return sp.Matrix(
        k,
        k,
        lambda i, j: (
            sp.Integer(1) if i == j else sp.simplify(cov[i, j] / sp.sqrt(cov[i, i] * cov[j, j]))
        ),
    )


def _conditional_params(
    mu: list[sp.Expr],
    cov: sp.Matrix,
    a: list[int],
    b: list[int],
    values: list[sp.Expr],
) -> tuple[list[sp.Expr], sp.Matrix]:
    """Mean and covariance of X_b given X_a = values (the Schur complement)."""
    s_aa = cov.extract(a, a)
    s_ba = cov.extract(b, a)
    s_bb = cov.extract(b, b)
    gain = s_ba * _inverse(s_aa)
    shift = sp.Matrix(values) - sp.Matrix([mu[i] for i in a])
    mean = (sp.Matrix([mu[i] for i in b]) + gain * shift).applyfunc(B._tidy)
    new_cov = (s_bb - gain * s_ba.T).applyfunc(B._tidy)
    return list(mean), new_cov


def _affine_covariance(a: sp.Matrix, cov: sp.Matrix) -> sp.Matrix:
    return (a * cov * a.T).applyfunc(B._tidy)


# ------------------------------------------------------------------------------ numerical oracle


def _num(m: NModel, point: B.Point) -> tuple[np.ndarray, np.ndarray]:
    mu = np.array([B._value(e, point) for e in m.mu])
    s = np.array([[B._value(m.S[i, j], point) for j in range(m.d)] for i in range(m.d)])
    return mu, s


def _zs(k: int) -> np.ndarray:
    """Fixed standard-normal sample directions: the first is the mean itself."""
    z = np.random.default_rng(229).standard_normal((N_POINTS, k))
    z[0] = 0.0
    return z


def _close(a: float, b: float, scale: float | None = None) -> bool:
    ref = abs(b) if scale is None else scale
    return math.isfinite(a) and abs(a - b) <= REL_TOL * max(ref, 1e-300)


def _admissible(m: NModel, point: B.Point, extra: list[sp.Expr]) -> bool:
    s = m.S.xreplace(point)
    if not all(e.is_real for e in [*s, *(e.xreplace(point) for e in m.mu)]):
        return False
    if not all(s[:k, :k].det().is_positive for k in range(1, m.d + 1)):
        return False
    return all(e.xreplace(point).is_nonzero for e in extra)


def _points(m: NModel, exprs: list[sp.Expr], nonzero: list[sp.Expr]) -> list[B.Point]:
    rng = B._rng()
    symbols = B._symbols([*m.mu, *m.S, *exprs])
    out: list[B.Point] = []
    for _ in range(B.ATTEMPTS):
        if len(out) >= B.MAX_POINTS:
            break
        point = {s: sample_symbol(s, rng) for s in symbols}
        if _admissible(m, point, nonzero) and point not in out:
            out.append(point)
        if not symbols:
            break
    return out


def _has_symbols(m: NModel, exprs: list[sp.Expr]) -> bool:
    return bool(B._symbols([*m.mu, *m.S, *exprs]))


def _read(expr: sp.Expr, m: NModel) -> sp.Expr:
    return B._read_back(expr, m)  # type: ignore[arg-type]


def _lam(expr: sp.Expr, args: list[sp.Symbol], point: B.Point) -> Callable[..., float]:
    return B._lambda(expr, args, point)


# --------------------------------------------------------------------------------------- actions


def _density(m: NModel, result: MvnResult, deadline: float) -> None:
    names = m.need_variables()
    f = _gauss_density(names, m.mu, m.S)
    shown = _read(f, m)
    result.density_text, result.density_latex = to_text(f), to_latex(f)
    const = MvnCheck(
        kind="normalisation",
        method="the printed density at the mean equals (2 pi)^(-d/2) det(Sigma)^(-1/2) from NumPy's "
        "log-determinant",
    )
    pointwise = MvnCheck(
        kind="density_pdf",
        method="the printed density against scipy.stats.multivariate_normal.pdf of the numeric mean "
        f"and covariance at {N_POINTS} sample points",
    )

    def one(point: B.Point) -> list[bool]:
        mu, s = _num(m, point)
        g = _lam(shown, names, point)
        sign, logdet = np.linalg.slogdet(s)
        ok_const = sign > 0 and _close(
            g(*mu), math.exp(-0.5 * (m.d * math.log(2 * math.pi) + logdet))
        )
        ref = multivariate_normal(mu, s)
        root = np.linalg.cholesky(s)
        ok = [_close(g(*x), float(ref.pdf(x))) for x in (mu + root @ z for z in _zs(m.d))]
        return [bool(ok_const), all(ok)]

    _check([const, pointwise], m, [], one, deadline)
    result.checks = [const, pointwise]


def _moments(m: NModel, result: MvnResult, deadline: float) -> None:
    corr = _correlation(m.S)
    shown = [[_read(corr[i, j], m) for j in range(m.d)] for i in range(m.d)]
    rows_text = [[to_text(corr[i, j]) for j in range(m.d)] for i in range(m.d)]
    rows_latex = [[to_latex(corr[i, j]) for j in range(m.d)] for i in range(m.d)]
    result.correlation_text = "[" + ", ".join("[" + ", ".join(r) + "]" for r in rows_text) + "]"
    result.correlation_latex = (
        "\\begin{pmatrix}" + " \\\\ ".join(" & ".join(r) for r in rows_latex) + "\\end{pmatrix}"
    )
    check = MvnCheck(
        kind="moments",
        method="the printed correlation matrix against D^(-1/2) Sigma D^(-1/2) from NumPy, and the "
        "numeric covariance is positive definite (Cholesky)",
    )

    def one(point: B.Point) -> list[bool]:
        _, s = _num(m, point)
        np.linalg.cholesky(s)
        d = np.sqrt(np.diag(s))
        ref = s / np.outer(d, d)
        return [
            all(
                abs(B._value(shown[i][j], point) - ref[i, j]) <= REL_TOL * max(abs(ref[i, j]), 1e-4)
                for i in range(m.d)
                for j in range(m.d)
            )
        ]

    _check([check], m, [], one, deadline)
    result.checks = [check]


def _set_distribution(
    result: MvnResult, names: list[sp.Symbol], mean: list[sp.Expr], cov: sp.Matrix, f: sp.Expr
) -> None:
    result.variables = [v.name for v in names]
    result.mean_text, result.mean_latex = B._texts(mean)
    result.covariance_text, result.covariance_latex = B._grid(cov)
    result.density_text, result.density_latex = to_text(f), to_latex(f)


def _check(
    checks: list[MvnCheck],
    m: NModel,
    extra: list[sp.Expr],
    one: Callable[[B.Point], list[bool]],
    deadline: float,
    nonzero: list[sp.Expr] | None = None,
) -> None:
    B._run_checks(checks, _points(m, extra, nonzero or []), one, deadline, _has_symbols(m, extra))


def _marginal(m: NModel, result: MvnResult, deadline: float) -> None:
    if m.data.keep is None:
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "index_invalid",
            "say which components the marginal keeps (names separated by commas)",
        )
    kept = [n.strip() for n in m.data.keep.split(",")]
    a = [m.index_of(n, "a component kept") for n in kept]
    if len(set(a)) != len(a) or len(a) >= m.d:
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "index_invalid",
            f"keep between 1 and {m.d - 1} distinct components",
        )
    b = [i for i in range(m.d) if i not in a]
    names = [m.need_variables()[i] for i in a]
    mean = [m.mu[i] for i in a]
    cov = m.S.extract(a, a).applyfunc(B._tidy)
    f = _gauss_density(names, mean, cov)
    shown = _read(f, m)
    _set_distribution(result, names, mean, cov, f)
    check = MvnCheck(
        kind="factorisation",
        method="SciPy's joint density equals the printed marginal times the conditional of the other "
        f"components (built with NumPy), at {N_POINTS} sample points",
    )

    def one(point: B.Point) -> list[bool]:
        mu, s = _num(m, point)
        joint = multivariate_normal(mu, s)
        g = _lam(shown, names, point)
        s_aa = s[np.ix_(a, a)]
        s_ba = s[np.ix_(b, a)]
        gain = np.linalg.solve(s_aa, s_ba.T).T
        c_cov = s[np.ix_(b, b)] - gain @ s_ba.T
        root_a, root_c = np.linalg.cholesky(s_aa), np.linalg.cholesky(c_cov)
        ok = []
        for za, zb in zip(_zs(len(a)), _zs(len(b))[::-1], strict=True):
            x_a = mu[a] + root_a @ za
            c_mean = mu[b] + gain @ (x_a - mu[a])
            x_b = c_mean + root_c @ zb
            x = np.zeros(m.d)
            x[a], x[b] = x_a, x_b
            cond = multivariate_normal(c_mean, c_cov).pdf(x_b)
            ok.append(_close(g(*x_a) * float(cond), float(joint.pdf(x))))
        return [all(ok)]

    _check([check], m, [], one, deadline)
    result.checks = [check]


def _conditional(m: NModel, result: MvnResult, deadline: float) -> None:
    given = m.data.given or {}
    if not 1 <= len(given) < m.d:
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "index_invalid",
            f"give the values of between 1 and {m.d - 1} components to condition on",
        )
    a = [m.index_of(n, "a component conditioned on") for n in given]
    if len(set(a)) != len(a):
        raise B.MvnRefusal(Status.PARSE_ERROR, "index_invalid", "a component is named twice")
    b = [i for i in range(m.d) if i not in a]
    values = [B._parse(t, m.data, m.limits, "a value conditioned on") for t in given.values()]
    comp_names = {v.name for v in m.need_variables()}
    if any(comp_names & {s.name for s in v.free_symbols} for v in values):
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "parse_error",
            "a value conditioned on is a number or a parameter, not a component of the distribution",
        )
    for v in values:
        if v.is_real is not True:
            m.conditions.append(
                Condition(
                    latex=f"{to_latex(v)} \\in \\mathbb{{R}}",
                    established=False,
                    how="the value conditioned on is not declared real",
                    parameter="given",
                    role="given",
                )
            )
    names = [m.need_variables()[i] for i in b]
    mean, cov = _conditional_params(m.mu, m.S, a, b, values)
    f = _gauss_density(names, mean, cov)
    shown = _read(f, m)
    _set_distribution(result, names, mean, cov, f)
    check = MvnCheck(
        kind="factorisation",
        method="SciPy's joint density at the conditioned values equals the marginal of the "
        "conditioned components times the printed conditional, at "
        f"{N_POINTS} sample points",
    )

    def one(point: B.Point) -> list[bool]:
        mu, s = _num(m, point)
        v = np.array([B._value(e, point) for e in values])
        joint = multivariate_normal(mu, s)
        marg = multivariate_normal(mu[a], s[np.ix_(a, a)])
        g = _lam(shown, names, point)
        s_aa = s[np.ix_(a, a)]
        s_ba = s[np.ix_(b, a)]
        gain = np.linalg.solve(s_aa, s_ba.T).T
        c_mean = mu[b] + gain @ (v - mu[a])
        c_cov = s[np.ix_(b, b)] - gain @ s_ba.T
        root = np.linalg.cholesky(c_cov)
        ok = []
        for z in _zs(len(b)):
            x_b = c_mean + root @ z
            x = np.zeros(m.d)
            x[a], x[b] = v, x_b
            ok.append(_close(float(marg.pdf(v)) * g(*x_b), float(joint.pdf(x))))
        return [all(ok)]

    _check([check], m, list(values), one, deadline)
    result.checks = [check]


def _affine(m: NModel, result: MvnResult, deadline: float) -> None:
    data = m.data
    d = m.d
    if data.matrix is None or data.offset is None:
        raise B.MvnRefusal(
            Status.PARSE_ERROR, "parse_error", "an affine image needs the matrix A and the offset b"
        )
    rows = len(data.matrix)
    if rows < 1 or rows > d or any(len(r) != d for r in data.matrix) or len(data.offset) != rows:
        raise B.MvnRefusal(
            Status.PARSE_ERROR,
            "parse_error",
            f"A must have between 1 and {d} rows of {d} entries, and b one entry per row of A",
        )
    a = sp.Matrix(
        rows,
        d,
        lambda r, c: B._parse(data.matrix[r][c], data, m.limits, f"A entry ({r + 1}, {c + 1})"),
    )
    b = sp.Matrix(
        [B._parse(t, data, m.limits, f"b entry {k + 1}") for k, t in enumerate(data.offset)]
    )
    rank_expr = sp.factor(sp.expand((a * a.T).det())) if rows < d else sp.factor(a.det())
    if sp.simplify(rank_expr) == 0:
        raise B.MvnRefusal(
            Status.UNSUPPORTED,
            "map_singular",
            "A does not have full row rank: the image is a degenerate distribution without a "
            "density, which is not supported",
        )
    if any(e.is_real is not True for e in [*a, *b]):
        m.conditions.append(
            Condition(
                latex="\\text{the entries of } A \\text{ and } b \\text{ are real}",
                established=False,
                how="a symbol not declared real is complex, and then the covariance of A X + b is "
                "not A Sigma A^T",
                parameter="matrix",
                role="given",
            )
        )
    if sp.simplify(rank_expr).is_nonzero is not True:
        m.conditions.append(
            Condition(
                latex=f"{to_latex(rank_expr)} \\neq 0",
                established=False,
                how="the map A has full row rank only if this holds; the declared assumptions do not "
                "decide it",
                parameter="matrix",
                role="given",
            )
        )
    mean = (a * sp.Matrix(m.mu) + b).applyfunc(B._tidy)
    cov = _affine_covariance(a, m.S)
    result.mean_text, result.mean_latex = B._texts(list(mean))
    result.covariance_text, result.covariance_latex = B._grid(cov)
    shown_mean = [_read(e, m) for e in mean]
    shown_cov = [[_read(cov[r, c], m) for c in range(rows)] for r in range(rows)]
    moments = MvnCheck(
        kind="moments",
        method="the printed mean and covariance against NumPy's A mu + b and A Sigma A^T",
    )
    cf = MvnCheck(
        kind="characteristic_function",
        method="the characteristic function of the printed result equals exp(i s.b) times that of the "
        f"original at A^T s, at {N_POINTS} sample frequency vectors",
    )

    def one(point: B.Point) -> list[bool]:
        mu, s = _num(m, point)
        an = np.array([[B._value(a[r, c], point) for c in range(d)] for r in range(rows)])
        bn = np.array([B._value(b[r], point) for r in range(rows)])
        mean_n = np.array([B._value(e, point) for e in shown_mean])
        cov_n = np.array(
            [[B._value(shown_cov[r][c], point) for c in range(rows)] for r in range(rows)]
        )
        ref_mean, ref_cov = an @ mu + bn, an @ s @ an.T
        scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
        ok_m = all(
            _close(mean_n[r], ref_mean[r], abs(ref_mean[r]) + math.sqrt(ref_cov[r, r]))
            for r in range(rows)
        )
        ok_c = all(
            _close(cov_n[r, c], ref_cov[r, c], scale[r, c])
            for r in range(rows)
            for c in range(rows)
        )
        ok_cf = True
        for freq in _zs(rows)[1:]:
            lhs = np.exp(1j * freq @ mean_n - 0.5 * freq @ cov_n @ freq)
            t = an.T @ freq
            rhs = np.exp(1j * freq @ bn) * np.exp(1j * t @ mu - 0.5 * t @ s @ t)
            ok_cf &= abs(lhs - rhs) <= REL_TOL * max(abs(rhs), 1e-300)
        return [bool(ok_m and ok_c), bool(ok_cf)]

    _check([moments, cf], m, [*a, *b], one, deadline, [rank_expr])
    result.checks = [moments, cf]


def _iid_unsupported(m: NModel, result: MvnResult, deadline: float) -> None:
    raise B.MvnRefusal(
        Status.UNSUPPORTED,
        "dimension_unsupported",
        "the likelihood of independent samples is implemented for two components only",
    )


ACTIONS: dict[str, Callable[[NModel, MvnResult, float], None]] = {
    "density": _density,
    "moments": _moments,
    "marginal": _marginal,
    "conditional": _conditional,
    "affine": _affine,
    "iid_likelihood": _iid_unsupported,
}
