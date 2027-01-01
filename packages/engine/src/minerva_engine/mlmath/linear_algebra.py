"""Linear algebra on the user's explicit matrices: decompositions, projections, least squares, PCA.

Exact rational arithmetic throughout (SymPy), so most results are exact formulas. A result is shown only
if (a) it reconstructs the input exactly (a symbolic zero), (b) its factors have their defining
properties (orthogonality, triangularity, positive diagonal, idempotence ...), and (c) an independent
numerical computation by mpmath at 60 digits, which shares no code with the exact route, agrees.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import mpmath as mp
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field

from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..models import Status
from ..stats.finite_numeric import Entry, Grid, Vector
from .common import (
    DIGITS,
    InputError,
    all_passed,
    check,
    column,
    is_zero_matrix,
    matches_multiset,
    matrix,
    numeric_zero,
    rational,
    to_mp,
)
from .common import row as exact_row

Action = Literal[
    "eigen",
    "spectral",
    "svd",
    "qr",
    "lu",
    "cholesky",
    "projection",
    "least_squares",
    "pca",
    "inverse",
    "inverse_update",
    "norms",
]

MAX_SIZE = 6
MAX_EXACT_LATEX = 600  # characters of an exact row
DECIMALS = 12


class LinearAlgebraInput(BaseModel):
    """One action on the user's matrix (rows of exact numbers)."""

    model_config = ConfigDict(extra="forbid")

    action: Action = Field(
        description=(
            "eigen: eigenvalues, multiplicities, eigenvectors, Jordan form. spectral: symmetric A = Q Lambda Q^T and "
            "definiteness. svd: singular value decomposition, rank, pseudoinverse, best rank-k approximation. "
            "qr: Gram-Schmidt QR. lu: LU with row permutation. cholesky: A = L L^T. projection: projector onto "
            "the column space and the four fundamental subspaces (and the projection of `vector`). least_squares: "
            "minimise |A x - b|^2 (optionally with a ridge penalty). pca: principal components of data rows. "
            "inverse: A^{-1}, exactly and in decimals. "
            "inverse_update: Sherman-Morrison/Woodbury inverse of A + U C V^T. norms: trace, determinant, rank, norms."
        )
    )
    matrix: Grid = Field(
        description="The matrix A (for pca: the data, one row per observation), rows of integers, decimals or fractions."
    )
    vector: Vector | None = Field(
        default=None, description="b for least_squares or projection; only when the user gave one."
    )
    rank: int | None = Field(
        default=None,
        ge=1,
        le=MAX_SIZE,
        description="svd: k for the best rank-k approximation, only if the user asked for one.",
    )
    ridge: Entry | None = Field(
        default=None,
        description="least_squares: the ridge penalty lambda, only if the user gave one.",
    )
    covariance_divisor: Literal["n", "n-1"] | None = Field(
        default=None,
        description="pca: divide the scatter matrix by n or n-1. The user's convention: ask, never pick.",
    )
    update_u: Grid | None = Field(default=None, description="inverse_update: U (n x k).")
    update_v: Grid | None = Field(default=None, description="inverse_update: V (n x k).")
    update_c: Grid | None = Field(
        default=None, description="inverse_update: C (k x k); leave out for A + U V^T."
    )


Reason = Literal[
    "parse_error",
    "shape_mismatch",
    "too_large",
    "not_square",
    "not_symmetric",
    "not_positive_definite",
    "singular",
    "rank_deficient",
    "convention_missing",
    "verification_failed",
    "resource_limit",
]


class LinearAlgebraResult(FieldToolReport):
    action: Action | None = None
    reason: Reason | None = None


def row(label: str, value: sp.Basic | sp.MatrixBase | str | int) -> FieldToolRow:
    """An exact entry nobody can read (nested roots of large numbers) is given in decimals, and the label says so."""
    exact = exact_row(label, value)
    if len(exact.latex) <= MAX_EXACT_LATEX or isinstance(value, str | int) or value.free_symbols:
        return exact
    return exact_row(f"{label}, rounded to {DECIMALS} digits", value.evalf(DECIMALS))


def _refuse(action: str, status: Status, reason: Reason, message: str) -> LinearAlgebraResult:
    return LinearAlgebraResult(status=status, action=action, reason=reason, message=message)


def _finish(
    action: Action,
    rows: list[FieldToolRow],
    checks: list[FieldToolCheck],
    message: str,
    conditions: list[str] | None = None,
) -> LinearAlgebraResult:
    if not all_passed(checks):
        return LinearAlgebraResult(
            status=Status.NOT_VERIFIED,
            action=action,
            reason="verification_failed",
            message="A check did not pass, so no result is shown.",
            checks=checks,
        )
    return LinearAlgebraResult(
        status=Status.OK,
        action=action,
        message=message,
        rows=rows,
        checks=checks,
        conditions=conditions or [],
    )


def _numeric_eigenvalues(a: sp.Matrix) -> list[mp.mpc]:
    with mp.workdps(DIGITS):
        values = mp.eig(to_mp(a), left=False, right=False)
        return [mp.mpc(v) for v in values]


def _numeric_singular_values(a: sp.Matrix) -> list[mp.mpf]:
    with mp.workdps(DIGITS):
        return [mp.mpf(s) for s in mp.svd_r(to_mp(a), compute_uv=False)]


def _square(action: Action, a: sp.Matrix) -> LinearAlgebraResult | None:
    if a.rows != a.cols:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_square",
            f"This needs a square matrix; A is {a.rows} x {a.cols}.",
        )
    return None


def _symmetric(action: Action, a: sp.Matrix) -> LinearAlgebraResult | None:
    if (refused := _square(action, a)) is not None:
        return refused
    if a != a.T:
        return _refuse(
            action,
            Status.UNSUPPORTED,
            "not_symmetric",
            "A is not symmetric (A != A^T), so the spectral theorem and Cholesky do not apply as stated.",
        )
    return None


def _orthonormal_eigenbasis(a: sp.Matrix) -> tuple[list[sp.Expr], list[sp.Matrix]]:
    """Eigenvalues (with multiplicity, descending) and orthonormal eigenvectors of a symmetric matrix."""
    pairs: list[tuple[sp.Expr, sp.Matrix]] = []
    for value, _, vectors in a.eigenvects(simplify=True):
        for vec in sp.GramSchmidt(vectors, True):
            pairs.append((sp.simplify(value), sp.simplify(vec)))
    pairs.sort(key=lambda p: float(sp.N(p[0])), reverse=True)
    return [p[0] for p in pairs], [p[1] for p in pairs]


# --- actions -----------------------------------------------------------------------------------------


def _eigen(a: sp.Matrix) -> LinearAlgebraResult:
    if (refused := _square("eigen", a)) is not None:
        return refused
    lam = sp.Symbol("lambda")
    poly = sp.factor(a.charpoly(lam).as_expr())
    rows = [row("Characteristic polynomial det(lambda I - A)", poly)]
    checks: list[FieldToolCheck] = []
    eig = a.eigenvects(simplify=True)
    values: list[sp.Expr] = []
    residual_ok = True
    geometric_total = 0
    for value, algebraic, vectors in eig:
        values += [value] * algebraic
        geometric_total += len(vectors)
        rows.append(
            row(
                f"Eigenvalue (algebraic multiplicity {algebraic}, geometric {len(vectors)})",
                f"\\lambda = {sp.latex(value)}",
            )
        )
        for vec in vectors:
            residual_ok &= is_zero_matrix(sp.simplify(a * vec - value * vec))
            rows.append(row(f"Eigenvector for lambda = {sp.latex(value)}", vec))
    checks.append(check("A v = lambda v exactly for every eigenvector", residual_ok))
    checks.append(
        check(
            "Eigenvalues agree with an independent mpmath eigenvalue solver at 60 digits",
            matches_multiset(values, _numeric_eigenvalues(a)),
        )
    )
    checks.append(
        check(
            "Product of eigenvalues = det A and sum = trace A",
            sp.simplify(sp.Mul(*values) - a.det()) == 0
            and sp.simplify(sp.Add(*values) - a.trace()) == 0,
        )
    )
    diagonalizable = geometric_total == a.rows
    conditions = [
        "Diagonalisable: every eigenvalue has as many independent eigenvectors as its multiplicity."
        if diagonalizable
        else "Not diagonalisable: some eigenvalue has fewer independent eigenvectors than its multiplicity."
    ]
    if not diagonalizable:
        p, j = a.jordan_form()
        rows.append(row("Jordan form J (A = P J P^{-1})", j))
        rows.append(row("P", p))
        checks.append(
            check("P J P^{-1} = A exactly", is_zero_matrix(sp.simplify(p * j * p.inv() - a)))
        )
    return _finish("eigen", rows, checks, "Eigen-decomposition of A.", conditions)


def _spectral(a: sp.Matrix) -> LinearAlgebraResult:
    if (refused := _symmetric("spectral", a)) is not None:
        return refused
    values, vectors = _orthonormal_eigenbasis(a)
    q = sp.Matrix.hstack(*vectors)
    lam = sp.diag(*values)
    rows = [
        row("Eigenvalues (descending)", sp.Matrix([values])),
        row("Q (orthonormal eigenvectors as columns)", q),
    ]
    rows.append(row("A = Q Lambda Q^T with Lambda", lam))
    checks = [
        check("Q^T Q = I exactly", is_zero_matrix(sp.simplify(q.T * q - sp.eye(a.rows)))),
        check("Q Lambda Q^T = A exactly", is_zero_matrix(sp.simplify(q * lam * q.T - a))),
        check("Every eigenvalue is real (symmetric matrix)", all(v.is_real for v in values)),
        check(
            "Eigenvalues agree with an independent mpmath solver at 60 digits",
            matches_multiset(values, _numeric_eigenvalues(a)),
        ),
    ]
    signs = [sp.sign(v) for v in values]
    if all(s == 1 for s in signs):
        kind = "positive definite"
    elif all(s >= 0 for s in signs):
        kind = "positive semidefinite (singular)"
    elif all(s == -1 for s in signs):
        kind = "negative definite"
    elif all(s <= 0 for s in signs):
        kind = "negative semidefinite (singular)"
    else:
        kind = "indefinite"
    minors = [a[:k, :k].det() for k in range(1, a.rows + 1)]
    rows.append(row("Leading principal minors", sp.Matrix([minors])))
    sylvester_pd = all(m > 0 for m in minors)
    checks.append(
        check(
            "Sylvester's criterion (leading minors) agrees with the eigenvalue signs on positive definiteness",
            sylvester_pd == (kind == "positive definite"),
        )
    )
    conditions = [f"A is {kind}, read from the signs of its eigenvalues."]
    if kind == "positive definite":
        low = a.cholesky(hermitian=False)
        rows.append(row("Cholesky factor L (A = L L^T)", low))
        checks.append(check("L L^T = A exactly", is_zero_matrix(sp.simplify(low * low.T - a))))
    return _finish(
        "spectral", rows, checks, "Spectral decomposition of the symmetric matrix A.", conditions
    )


def _svd_parts(a: sp.Matrix) -> tuple[list[sp.Expr], list[sp.Matrix], list[sp.Matrix]]:
    """Positive singular values (descending), left and right singular vectors, from the eigenvectors of A^T A."""
    values, vectors = _orthonormal_eigenbasis(a.T * a)
    sigmas: list[sp.Expr] = []
    lefts: list[sp.Matrix] = []
    rights: list[sp.Matrix] = []
    for value, vec in zip(values, vectors, strict=True):
        if sp.simplify(value) == 0:
            continue
        sigma = sp.sqrt(sp.simplify(value))
        sigmas.append(sigma)
        rights.append(vec)
        lefts.append(sp.simplify(a * vec / sigma))
    return sigmas, lefts, rights


def _svd(a: sp.Matrix, k: int | None) -> LinearAlgebraResult:
    sigmas, lefts, rights = _svd_parts(a)
    r = len(sigmas)
    if r == 0:
        return _refuse(
            "svd",
            Status.UNSUPPORTED,
            "rank_deficient",
            "A is the zero matrix; it has no positive singular values.",
        )
    u = sp.Matrix.hstack(*lefts)
    v = sp.Matrix.hstack(*rights)
    s = sp.diag(*sigmas)
    rows = [
        row("Singular values (descending)", sp.Matrix([sigmas])),
        row("U (left singular vectors, thin)", u),
        row("V (right singular vectors, thin)", v),
        row("Rank", sp.Integer(r)),
    ]
    numeric = _numeric_singular_values(a)
    numeric_positive = [x for x in numeric if x > mp.mpf("1e-40")]
    checks = [
        check("U Sigma V^T = A exactly", is_zero_matrix(sp.simplify(u * s * v.T - a))),
        check(
            "U^T U = I and V^T V = I exactly",
            is_zero_matrix(sp.simplify(u.T * u - sp.eye(r)))
            and is_zero_matrix(sp.simplify(v.T * v - sp.eye(r))),
        ),
        check(
            "Singular values agree with an independent mpmath SVD at 60 digits",
            matches_multiset(sigmas, numeric_positive),
        ),
    ]
    pinv = sp.simplify(v * s.inv() * u.T)
    rows.append(row("Pseudoinverse A^+ = V Sigma^{-1} U^T", pinv))
    checks.append(
        check(
            "Moore-Penrose conditions A A^+ A = A and A^+ A A^+ = A^+, symmetric A A^+ and A^+ A",
            is_zero_matrix(sp.simplify(a * pinv * a - a))
            and is_zero_matrix(sp.simplify(pinv * a * pinv - pinv))
            and is_zero_matrix(sp.simplify((a * pinv).T - a * pinv))
            and is_zero_matrix(sp.simplify((pinv * a).T - pinv * a)),
        )
    )
    conditions: list[str] = []
    if r == min(a.rows, a.cols):
        rows.append(
            row(
                "Condition number sigma_max / sigma_min (2-norm)",
                sp.simplify(sigmas[0] / sigmas[-1]),
            )
        )
    if k is not None:
        if k >= r:
            conditions.append(
                f"Rank {k} is at least the rank {r} of A, so the best rank-{k} approximation is A itself."
            )
        else:
            ak = sp.simplify(
                sum(
                    (sigmas[i] * lefts[i] * rights[i].T for i in range(k)), sp.zeros(a.rows, a.cols)
                )
            )
            error_f2 = sp.simplify(sum(sigmas[i] ** 2 for i in range(k, r)))
            rows.append(row(f"Best rank-{k} approximation A_{k} (Eckart-Young)", ak))
            rows.append(row(f"||A - A_{k}||_F^2 = sum of the dropped sigma_i^2", error_f2))
            rows.append(row(f"||A - A_{k}||_2 = sigma_{k + 1}", sigmas[k]))
            diff = a - ak
            checks.append(
                check(
                    "Frobenius error of A_k computed directly equals the sum of the dropped squared singular values",
                    sp.simplify(sum(x**2 for x in diff) - error_f2) == 0,
                )
            )
            conditions.append(
                "Eckart-Young: no matrix of rank at most k is closer to A in the Frobenius or spectral norm (a theorem, not checked here over all matrices)."
            )
    return _finish("svd", rows, checks, "Singular value decomposition of A.", conditions)


def _qr(a: sp.Matrix) -> LinearAlgebraResult:
    if a.rank() < a.cols:
        return _refuse(
            "qr",
            Status.UNSUPPORTED,
            "rank_deficient",
            "The columns of A are linearly dependent; Gram-Schmidt QR needs full column rank.",
        )
    rows: list[FieldToolRow] = []
    qs: list[sp.Matrix] = []
    for j in range(a.cols):
        col = a[:, j]
        coeffs = [sp.simplify((q.T * col)[0]) for q in qs]
        w = col - sum((c * q for c, q in zip(coeffs, qs, strict=True)), sp.zeros(a.rows, 1))
        norm = sp.sqrt(sp.simplify((w.T * w)[0]))
        q = sp.simplify(w / norm)
        qs.append(q)
        proj = (
            ", ".join(f"r_{{{i + 1}{j + 1}}} = {sp.latex(c)}" for i, c in enumerate(coeffs))
            or "nothing to subtract"
        )
        rows.append(
            row(f"Gram-Schmidt step {j + 1}: projections removed ({proj}), then normalised", q)
        )
    q = sp.Matrix.hstack(*qs)
    r = sp.simplify(q.T * a)
    rows += [row("Q", q), row("R (upper triangular)", r)]
    checks = [
        check("Q R = A exactly", is_zero_matrix(sp.simplify(q * r - a))),
        check("Q^T Q = I exactly", is_zero_matrix(sp.simplify(q.T * q - sp.eye(a.cols)))),
        check(
            "R is upper triangular with a positive diagonal",
            all(sp.simplify(r[i, j]) == 0 for i in range(r.rows) for j in range(min(i, r.cols)))
            and all(r[i, i].is_positive for i in range(r.rows)),
        ),
        check(
            "Q R agrees with A at 60 digits (independent evaluation)", numeric_zero(q * r - a, a)
        ),
    ]
    return _finish(
        "qr",
        rows,
        checks,
        "QR decomposition of A by classical Gram-Schmidt.",
        [
            "In exact arithmetic classical and modified Gram-Schmidt give the same Q; in floating point the modified version loses less orthogonality."
        ],
    )


def _lu(a: sp.Matrix) -> LinearAlgebraResult:
    if (refused := _square("lu", a)) is not None:
        return refused
    low, up, perm = a.LUdecomposition()
    p = sp.eye(a.rows).permute_rows(perm)
    rows = [
        row("P (row permutation)", p),
        row("L (unit lower triangular)", low),
        row("U (upper triangular)", up),
    ]
    checks = [
        check("P A = L U exactly", is_zero_matrix(sp.simplify(p * a - low * up))),
        check(
            "L is unit lower triangular and U upper triangular",
            low.is_lower and all(low[i, i] == 1 for i in range(low.rows)) and up.is_upper,
        ),
    ]
    conditions = [
        "No row exchange was needed."
        if not perm
        else f"{len(perm)} row exchange(s) were needed for nonzero pivots."
    ]
    return _finish(
        "lu",
        rows,
        checks,
        "LU decomposition with partial pivoting order chosen by SymPy.",
        conditions,
    )


def _cholesky(a: sp.Matrix) -> LinearAlgebraResult:
    if (refused := _symmetric("cholesky", a)) is not None:
        return refused
    minors = [a[:k, :k].det() for k in range(1, a.rows + 1)]
    if not all(m > 0 for m in minors):
        return _refuse(
            "cholesky",
            Status.UNSUPPORTED,
            "not_positive_definite",
            "A is not positive definite (a leading principal minor is not positive), so A = L L^T with positive diagonal does not exist.",
        )
    low = a.cholesky(hermitian=False)
    rows = [row("Leading principal minors (all positive)", sp.Matrix([minors])), row("L", low)]
    checks = [
        check("L L^T = A exactly", is_zero_matrix(sp.simplify(low * low.T - a))),
        check(
            "L is lower triangular with a positive diagonal",
            low.is_lower and all(low[i, i].is_positive for i in range(low.rows)),
        ),
        check("L L^T agrees with A at 60 digits", numeric_zero(low * low.T - a, a)),
    ]
    return _finish("cholesky", rows, checks, "Cholesky decomposition A = L L^T.")


def _projection(a: sp.Matrix, b: sp.Matrix | None) -> LinearAlgebraResult:
    r = a.rank()
    if r == a.cols:
        p = sp.simplify(a * (a.T * a).inv() * a.T)
        formula = "P = A (A^T A)^{-1} A^T"
    else:
        p = sp.simplify(a * a.pinv())
        formula = "P = A A^+ (the columns of A are dependent)"
    rows = [row(f"Projector onto the column space, {formula}", p)]
    col_space = a.columnspace()
    null_space = a.nullspace()
    row_space = a.T.columnspace()
    left_null = a.T.nullspace()

    def basis(vs: list[sp.Matrix]) -> sp.Basic | str:
        return sp.Matrix.hstack(*vs) if vs else "\\{0\\}"

    rows += [
        row(f"Column space C(A), dimension {len(col_space)}", basis(col_space)),
        row(f"Null space N(A), dimension {len(null_space)}", basis(null_space)),
        row(f"Row space C(A^T), dimension {len(row_space)}", basis(row_space)),
        row(f"Left null space N(A^T), dimension {len(left_null)}", basis(left_null)),
    ]
    checks = [
        check(
            "P^2 = P and P^T = P exactly",
            is_zero_matrix(sp.simplify(p * p - p)) and is_zero_matrix(sp.simplify(p.T - p)),
        ),
        check(
            "P A = A exactly (the columns are already in the space)",
            is_zero_matrix(sp.simplify(p * a - a)),
        ),
        check(
            "Dimensions: rank + nullity = number of columns, and rank + left nullity = number of rows",
            len(col_space) + len(null_space) == a.cols
            and len(row_space) + len(left_null) == a.rows
            and len(col_space) == r,
        ),
        check("trace P = rank A", sp.simplify(p.trace() - r) == 0),
    ]
    if b is not None:
        if b.rows != a.rows:
            return _refuse(
                "projection",
                Status.PARSE_ERROR,
                "shape_mismatch",
                f"b needs {a.rows} entries, one per row of A.",
            )
        proj = sp.simplify(p * b)
        resid = sp.simplify(b - proj)
        rows += [row("Projection p = P b", proj), row("Residual b - p", resid)]
        checks.append(
            check(
                "A^T (b - p) = 0: the residual is orthogonal to the column space",
                is_zero_matrix(sp.simplify(a.T * resid)),
            )
        )
    return _finish("projection", rows, checks, "Orthogonal projection onto the column space of A.")


def _least_squares(a: sp.Matrix, b: sp.Matrix, ridge: sp.Rational | None) -> LinearAlgebraResult:
    if b.rows != a.rows:
        return _refuse(
            "least_squares",
            Status.PARSE_ERROR,
            "shape_mismatch",
            f"b needs {a.rows} entries, one per row of A.",
        )
    ata, atb = a.T * a, a.T * b
    rows = [row("Normal equations: A^T A", ata), row("A^T b", atb)]
    conditions: list[str] = []
    checks: list[FieldToolCheck] = []
    if ridge is not None:
        if not ridge > 0:
            return _refuse(
                "least_squares",
                Status.PARSE_ERROR,
                "parse_error",
                "The ridge penalty must be positive.",
            )
        x = sp.simplify((ata + ridge * sp.eye(a.cols)).inv() * atb)
        rows.append(row(f"Ridge solution x = (A^T A + {sp.latex(ridge)} I)^{{-1}} A^T b", x))
        checks.append(
            check(
                "Gradient of |A x - b|^2 + lambda |x|^2 vanishes at x exactly",
                is_zero_matrix(sp.simplify(2 * a.T * (a * x - b) + 2 * ridge * x)),
            )
        )
        sigmas, lefts, rights = _svd_parts(a)
        via_svd = sum(
            (
                (s / (s**2 + ridge)) * (u.T * b)[0] * v
                for s, u, v in zip(sigmas, lefts, rights, strict=True)
            ),
            sp.zeros(a.cols, 1),
        )
        checks.append(
            check(
                "Same x from the SVD: sum of sigma_i / (sigma_i^2 + lambda) (u_i^T b) v_i",
                is_zero_matrix(sp.simplify(via_svd - x)),
            )
        )
        conditions.append(
            "Ridge shrinks each singular direction by sigma_i^2 / (sigma_i^2 + lambda)."
        )
    else:
        if a.rank() == a.cols:
            x = sp.simplify(ata.inv() * atb)
            rows.append(row("Least-squares solution x = (A^T A)^{-1} A^T b", x))
            q, r = a.QRdecomposition()
            via_qr = sp.simplify(r.inv() * q.T * b)
            checks.append(
                check("Same x from QR: R x = Q^T b", is_zero_matrix(sp.simplify(via_qr - x)))
            )
        else:
            x = sp.simplify(a.pinv() * b)
            rows.append(row("Minimum-norm least-squares solution x = A^+ b (columns dependent)", x))
            conditions.append(
                "A has dependent columns, so every x + (null space of A) fits equally well; this is the one of least length."
            )
            checks.append(
                check(
                    "x is orthogonal to the null space of A (minimum norm)",
                    all(sp.simplify((n.T * x)[0]) == 0 for n in a.nullspace()),
                )
            )
        resid = sp.simplify(b - a * x)
        checks.append(
            check(
                "Residual orthogonal to the columns: A^T (b - A x) = 0",
                is_zero_matrix(sp.simplify(a.T * resid)),
            )
        )
        rows.append(row("Residual b - A x", resid))
        rows.append(row("Residual sum of squares", sp.simplify((resid.T * resid)[0])))
    rows.append(row("Fitted values A x", sp.simplify(a * x)))
    return _finish("least_squares", rows, checks, "Least squares for A x close to b.", conditions)


def _pca(data: sp.Matrix, divisor: Literal["n", "n-1"] | None) -> LinearAlgebraResult:
    if divisor is None:
        return _refuse(
            "pca",
            Status.CONDITIONS_NOT_SATISFIED,
            "convention_missing",
            "Say whether the covariance divides by n or by n - 1; the directions are the same, the variances differ.",
        )
    n = data.rows
    if n < 2:
        return _refuse(
            "pca",
            Status.PARSE_ERROR,
            "shape_mismatch",
            "PCA needs at least two observations (rows).",
        )
    mean = sp.Matrix([[sum(data[:, j]) / n for j in range(data.cols)]])
    centred = data - sp.ones(n, 1) * mean
    d = n if divisor == "n" else n - 1
    cov = sp.simplify(centred.T * centred / d)
    values, vectors = _orthonormal_eigenbasis(cov)
    total = sp.simplify(sum(values))
    rows = [row("Column means", mean), row(f"Covariance (divisor {divisor})", cov)]
    for i, (value, vec) in enumerate(zip(values, vectors, strict=True)):
        share = sp.simplify(value / total) if total != 0 else sp.Integer(0)
        rows.append(
            row(
                f"Component {i + 1}: variance {sp.latex(value)}, share of total {sp.latex(share)}",
                vec,
            )
        )
    v = sp.Matrix.hstack(*vectors)
    rows.append(row("Scores (centred data times the components)", sp.simplify(centred * v)))
    sigmas, _, _ = _svd_parts(centred)
    nonzero = [val for val in values if sp.simplify(val) != 0]
    from_svd = sorted(
        (sp.simplify(s**2 / d) for s in sigmas), key=lambda x: float(sp.N(x)), reverse=True
    )
    checks = [
        check(
            "Covariance times each component = its variance times the component, exactly",
            all(
                is_zero_matrix(sp.simplify(cov * vec - val * vec))
                for val, vec in zip(values, vectors, strict=True)
            ),
        ),
        check(
            "Second route: squared singular values of the centred data divided by the divisor equal the nonzero variances",
            len(from_svd) == len(nonzero)
            and all(sp.simplify(x - y) == 0 for x, y in zip(from_svd, nonzero, strict=True)),
        ),
        check("Total variance = trace of the covariance", sp.simplify(total - cov.trace()) == 0),
    ]
    conditions = [
        "Each component is defined only up to sign; with a repeated variance only the subspace is defined.",
        "Reconstruction from the first k components leaves a mean squared error equal to the dropped variances (times the divisor over n).",
    ]
    return _finish(
        "pca", rows, checks, "Principal component analysis of the data rows.", conditions
    )


def _inverse(a: sp.Matrix) -> LinearAlgebraResult:
    if (refused := _square("inverse", a)) is not None:
        return refused
    if a.det() == 0:
        return _refuse("inverse", Status.UNSUPPORTED, "singular", "det A = 0, so A has no inverse.")
    inverse = a.inv()
    with mp.workdps(DIGITS):
        # Elimination in floating point at 60 digits shares nothing with the exact inverse.
        numeric = to_mp(a) ** -1
        size = max(abs(x) for x in numeric)
        agrees = all(
            abs(numeric[i, j] - mp.mpmathify(sp.N(inverse[i, j], DIGITS + 10)))
            <= mp.mpf("1e-40") * size
            for i in range(a.rows)
            for j in range(a.cols)
        )
    return _finish(
        "inverse",
        [
            row("A^{-1}", inverse),
            row("A^{-1} in decimals", inverse.evalf(DECIMALS)),
            row("Determinant of A", a.det()),
        ],
        [
            check("A A^{-1} = I exactly", is_zero_matrix(a * inverse - sp.eye(a.rows))),
            check("Agrees with an independent mpmath inverse at 60 digits", agrees),
        ],
        "Inverse of A.",
    )


def _inverse_update(
    a: sp.Matrix, u: sp.Matrix, v: sp.Matrix, c: sp.Matrix | None
) -> LinearAlgebraResult:
    if (refused := _square("inverse_update", a)) is not None:
        return refused
    if u.rows != a.rows or v.rows != a.rows or u.cols != v.cols:
        return _refuse(
            "inverse_update",
            Status.PARSE_ERROR,
            "shape_mismatch",
            "U and V must both be n x k with n the size of A.",
        )
    k = u.cols
    c = sp.eye(k) if c is None else c
    if c.shape != (k, k):
        return _refuse(
            "inverse_update", Status.PARSE_ERROR, "shape_mismatch", f"C must be {k} x {k}."
        )
    if a.det() == 0 or c.det() == 0:
        return _refuse(
            "inverse_update",
            Status.UNSUPPORTED,
            "singular",
            "A and C must be invertible for the Woodbury formula.",
        )
    a_inv = a.inv()
    capacitance = c.inv() + v.T * a_inv * u
    if capacitance.det() == 0:
        return _refuse(
            "inverse_update",
            Status.UNSUPPORTED,
            "singular",
            "C^{-1} + V^T A^{-1} U is singular, so A + U C V^T is not invertible.",
        )
    woodbury = sp.simplify(a_inv - a_inv * u * capacitance.inv() * v.T * a_inv)
    rows = [
        row("A^{-1}", a_inv),
        row("Capacitance matrix C^{-1} + V^T A^{-1} U", capacitance),
        row("(A + U C V^T)^{-1} by Woodbury", woodbury),
    ]
    if k == 1 and c == sp.eye(1):
        rows.append(
            row(
                "Sherman-Morrison denominator 1 + v^T A^{-1} u",
                sp.simplify(1 + (v.T * a_inv * u)[0]),
            )
        )
    direct = (a + u * c * v.T).inv()
    checks = [
        check(
            "Agrees with inverting A + U C V^T directly",
            is_zero_matrix(sp.simplify(woodbury - direct)),
        ),
        check(
            "(A + U C V^T) times the result = I exactly",
            is_zero_matrix(sp.simplify((a + u * c * v.T) * woodbury - sp.eye(a.rows))),
        ),
    ]
    return _finish(
        "inverse_update",
        rows,
        checks,
        "Inverse of a low-rank update by the Woodbury identity.",
        ["Updating a known A^{-1} this way costs O(n^2 k) instead of O(n^3) for a fresh inverse."],
    )


def _norms(a: sp.Matrix) -> LinearAlgebraResult:
    sigmas, _, _ = _svd_parts(a)
    frob2 = sp.simplify(sum(x**2 for x in a))
    rows = [
        row("Rank", sp.Integer(a.rank())),
        row("Frobenius norm ||A||_F", sp.sqrt(frob2)),
        row("Spectral norm ||A||_2 = sigma_max", sigmas[0] if sigmas else sp.Integer(0)),
        row(
            "1-norm (largest column sum of |entries|)",
            max(sum(abs(x) for x in a[:, j]) for j in range(a.cols)),
        ),
        row(
            "infinity-norm (largest row sum of |entries|)",
            max(sum(abs(x) for x in a[i, :]) for i in range(a.rows)),
        ),
    ]
    checks = [
        check(
            "||A||_F^2 = trace(A^T A) = sum of squared singular values",
            sp.simplify(frob2 - (a.T * a).trace()) == 0
            and sp.simplify(frob2 - sum(s**2 for s in sigmas)) == 0,
        ),
        check(
            "Spectral norm agrees with an independent mpmath SVD at 60 digits",
            not sigmas or matches_multiset(sigmas[:1], [max(_numeric_singular_values(a))]),
        ),
    ]
    if a.rows == a.cols:
        rows += [row("Trace", a.trace()), row("Determinant", a.det())]
        with mp.workdps(DIGITS):
            det_numeric = mp.det(to_mp(a))
            det_ok = bool(
                abs(det_numeric - mp.mpf(sp.N(a.det(), DIGITS + 10)))
                <= mp.mpf("1e-40") * (1 + abs(det_numeric))
            )
        checks.append(
            check("Determinant agrees with an independent mpmath determinant at 60 digits", det_ok)
        )
    return _finish("norms", rows, checks, "Norms and invariants of A.")


def linear_algebra(data: LinearAlgebraInput) -> LinearAlgebraResult:
    try:
        a = matrix(data.matrix, "the matrix")
        b = column(data.vector, "the vector") if data.vector else None
        ridge = rational(data.ridge) if data.ridge is not None else None
        u = matrix(data.update_u, "U") if data.update_u else None
        v = matrix(data.update_v, "V") if data.update_v else None
        c = matrix(data.update_c, "C") if data.update_c else None
    except InputError as exc:
        return _refuse(data.action, Status.PARSE_ERROR, "parse_error", str(exc))
    if max(a.rows, a.cols) > MAX_SIZE and data.action != "pca":
        return _refuse(
            data.action,
            Status.UNSUPPORTED,
            "too_large",
            f"Matrices up to {MAX_SIZE} x {MAX_SIZE} are supported here.",
        )
    if a.cols > MAX_SIZE:
        return _refuse(
            data.action,
            Status.UNSUPPORTED,
            "too_large",
            f"At most {MAX_SIZE} variables (columns) are supported.",
        )
    runners: dict[str, Callable[[], LinearAlgebraResult]] = {
        "eigen": lambda: _eigen(a),
        "spectral": lambda: _spectral(a),
        "svd": lambda: _svd(a, data.rank),
        "qr": lambda: _qr(a),
        "lu": lambda: _lu(a),
        "cholesky": lambda: _cholesky(a),
        "projection": lambda: _projection(a, b),
        "least_squares": lambda: (
            _least_squares(a, b, ridge)
            if b is not None
            else _refuse(
                "least_squares",
                Status.PARSE_ERROR,
                "shape_mismatch",
                "Give b, the right-hand side vector.",
            )
        ),
        "pca": lambda: _pca(a, data.covariance_divisor),
        "inverse": lambda: _inverse(a),
        "inverse_update": lambda: (
            _inverse_update(a, u, v, c)
            if u is not None and v is not None
            else _refuse(
                "inverse_update",
                Status.PARSE_ERROR,
                "shape_mismatch",
                "Give U and V for the update A + U C V^T.",
            )
        ),
        "norms": lambda: _norms(a),
    }
    return runners[data.action]()
