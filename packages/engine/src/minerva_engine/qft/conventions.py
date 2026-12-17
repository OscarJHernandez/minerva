"""The conventions of a calculation (all chosen by the user) and the explicit gamma matrices of each one."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
import sympy as sp

from ..models import Status
from ..notation.models import InputCode, InputDiagnostic
from ..quantum.common import Refusal

NP = np.ndarray
Rep = Literal["dirac", "weyl"]


class QftRefusal(Refusal):
    """A typed refusal that may carry an input diagnostic (a closed code and the spelling to use)."""

    def __init__(
        self,
        status: Status,
        reason: str,
        message: str,
        diagnostic: InputDiagnostic | None = None,
    ) -> None:
        super().__init__(status, reason, message)
        self.diagnostic = diagnostic


def refuse_q(
    reason: str,
    message: str,
    status: Status = Status.UNSUPPORTED,
    *,
    code: InputCode | None = None,
    field: str = "",
    symbols: list[str] | None = None,
    suggestions: list[str] | None = None,
    recoverable: bool = False,
) -> QftRefusal:
    diag = None
    if code is not None:
        diag = InputDiagnostic(
            code=code,
            field=field,
            symbols=symbols or [],
            suggestions=suggestions or [],
            recoverable=recoverable,
        )
    return QftRefusal(status, reason, f"{message} (reason: {reason})", diag)


# Arguments that are the USER's choice (a convention): a call missing one of these is a question for the user and is
# never recoverable by the model. Every other missing argument (masses, invariants, momentum_squared, process ...) is
# data the model can supply from the user's own text, so its refusal is recoverable.
CONVENTION_FIELDS = frozenset(
    {
        "signature",
        "clifford",
        "epsilon_convention",
        "spin_average",
        "loop_dimension",
        "dimension",
        "fierz_statistics",
        "tensor_rank",
        "loop_kind",
    }
)
_NAME_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_NOT_NAMES = frozenset({"d", "i", "I", "e", "E", "pi"})


def refuse_missing(
    action: str,
    missing: list[str],
    *,
    detail: str = "",
    suggestions: dict[str, list[str]] | None = None,
    hint: str = "",
) -> QftRefusal:
    """ONE refusal naming every argument a call lacks. A convention among them makes it a question (not
    recoverable); otherwise the model may supply the data and call again (recoverable, code missing_argument)."""
    conv = [m for m in missing if m in CONVENTION_FIELDS]
    first = conv[0] if conv else missing[0]
    sug = (suggestions or {}).get(first, [])
    text = f"{action} needs {', '.join(missing)}" + (f" ({detail})" if detail else "")
    if hint:
        text += f"; {hint}"
    if not conv and "electron_mass" in missing:
        text += (
            "; set `electron_mass` to the mass the user specified, for example "
            '`{"electron_mass":"m"}` if the user named it m; otherwise ask for the mass'
        )
    return refuse_q(
        "missing_argument",
        text,
        Status.PARSE_ERROR,
        code=InputCode.CONVENTION_MISSING if conv else InputCode.MISSING_ARGUMENT,
        field=first,
        symbols=list(missing),
        suggestions=sug,
        recoverable=not conv,
    )


def refuse_undeclared(entries: list[tuple[str, str | None]], declared: set[str]) -> None:
    """Raise ONE recoverable refusal listing every scalar name used in the call and missing from ``scalars``."""
    names: list[str] = []
    field = ""
    for fld, text in entries:
        for tok in _NAME_TOKEN.findall(text or ""):
            if tok in _NOT_NAMES or tok in declared or tok in names:
                continue
            names.append(tok)
            field = field or fld
    if names:
        raise refuse_q(
            "undeclared_scalar",
            f"{', '.join(repr(n) for n in names)} {'is' if len(names) == 1 else 'are'} not in scalars; declare every "
            "symbol you use (add them to `scalars`)",
            Status.PARSE_ERROR,
            code=InputCode.UNDECLARED_SYMBOL,
            field=field,
            symbols=names,
            recoverable=True,
        )


@dataclass(frozen=True)
class Convention:
    """Metric signature, Clifford sign and Levi-Civita sign. ``sigma`` is +1 for +--- and -1 for -+++.

    ``c`` is the sign in {gamma^mu, gamma^nu} = 2 c g^{mu nu}. ``eps0123`` is the value of epsilon^{0123}
    (or None when the calculation has no gamma5).
    """

    signature: Literal["+---", "-+++"]
    clifford: Literal["+", "-"]
    eps0123: int | None = None

    @property
    def sigma(self) -> int:
        return 1 if self.signature == "+---" else -1

    @property
    def c(self) -> int:
        return 1 if self.clifford == "+" else -1

    @property
    def kappa(self) -> int:
        """+1 when p-slash squared is +m^2 on shell (the Dirac equation (c p-slash - m) u = 0 is real)."""
        return self.c * self.sigma

    def metric(self, dim: int = 4) -> NP:
        eta = np.diag([1.0] + [-1.0] * (dim - 1))
        return eta * self.sigma

    def clifford_text(self) -> str:
        sign = "+" if self.c == 1 else "-"
        return (
            rf"\{{\gamma^\mu,\gamma^\nu\}} = {sign}2 g^{{\mu\nu}}"
            rf",\quad g = \mathrm{{diag}}{'(+,-,-,-)' if self.sigma == 1 else '(-,+,+,+)'}"
        )


def need_conventions(
    signature: str | None, clifford: str | None, fields: tuple[str, ...] = ()
) -> Convention:
    missing = []
    if signature is None:
        missing.append("signature")
    if clifford is None:
        missing.append("clifford")
    if missing:
        raise refuse_q(
            "convention_missing",
            "the metric signature (+--- or -+++) and the sign of the Clifford relation "
            "({gamma^mu, gamma^nu} = +2 g or -2 g; Peskin and Schroeder use +2 g with +---, Srednicki -2 g with -+++) "
            "are your choice and have no default; missing: " + ", ".join(missing),
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field=missing[0],
            symbols=missing,
            suggestions=["+---", "-+++"] if "signature" in missing else ["+", "-"],
        )
    if not (signature in ("+---", "-+++") and clifford in ("+", "-")):
        raise TypeError("internal: an input that was validated earlier is missing")
    return Convention(signature, clifford)  # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------ explicit matrices

_S = (
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
)
_I2 = np.eye(2, dtype=complex)
_Z2 = np.zeros((2, 2), dtype=complex)


def _blk(a: NP, b: NP, c: NP, d: NP) -> NP:
    return np.block([[a, b], [c, d]])


def _base_matrices(rep: Rep) -> list[NP]:
    """gamma^mu with {gamma^mu, gamma^nu} = 2 diag(1,-1,-1,-1)^{mu nu} (the Peskin-Schroeder matrices)."""
    if rep == "dirac":
        g0 = _blk(_I2, _Z2, _Z2, -_I2)
        gs = [_blk(_Z2, s, -s, _Z2) for s in _S]
    else:
        g0 = _blk(_Z2, _I2, _I2, _Z2)
        gs = [_blk(_Z2, s, -s, _Z2) for s in _S]
        # Weyl (chiral) representation: gamma^0 = [[0,1],[1,0]], gamma^i = [[0,sigma_i],[-sigma_i,0]]
    return [g0, *gs]


@lru_cache(maxsize=16)
def _gammas_cached(sigma: int, c: int, rep: str) -> tuple[NP, ...]:
    base = _base_matrices("dirac" if rep == "dirac" else "weyl")
    # base satisfies {G, G} = 2 eta_PS; we need 2 c sigma eta_PS
    kappa = c * sigma
    scale = 1.0 if kappa == 1 else 1j
    return tuple(scale * b for b in base)


def gammas4(conv: Convention, rep: Rep) -> list[NP]:
    """The explicit 4x4 matrices gamma^mu (upper index) for the user's conventions."""
    return list(_gammas_cached(conv.sigma, conv.c, rep))


def _jordan_wigner(n_pairs: int) -> list[NP]:
    """2 n_pairs anticommuting Hermitian matrices squaring to 1, of size 2**n_pairs."""
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.array([[1, 0], [0, -1]], dtype=complex)
    i2 = np.eye(2, dtype=complex)
    out: list[NP] = []
    for k in range(n_pairs):
        for pauli in (x, y):
            mats = [z] * k + [pauli] + [i2] * (n_pairs - k - 1)
            m = mats[0]
            for nxt in mats[1:]:
                m = np.kron(m, nxt)
            out.append(m)
    return out


@lru_cache(maxsize=16)
def _gammas_even_dim(dim: int, sigma: int, c: int) -> tuple[NP, ...]:
    es = _jordan_wigner(dim // 2)
    gam = []
    for mu in range(dim):
        eta = (1 if mu == 0 else -1) * sigma
        lam = np.sqrt(complex(c * eta))
        gam.append(lam * es[mu])
    return tuple(gam)


def gammas_dim(conv: Convention, dim: int) -> list[NP]:
    """Gamma matrices in an even dimension (Jordan-Wigner), {G^mu, G^nu} = 2 c g^{mu nu}, g the user's metric."""
    return list(_gammas_even_dim(dim, conv.sigma, conv.c))


def gamma5(gam: list[NP]) -> NP:
    return np.asarray(1j * gam[0] @ gam[1] @ gam[2] @ gam[3])


def levi_civita(e0123: int) -> NP:
    lc = np.zeros((4, 4, 4, 4))
    for perm in itertools.permutations(range(4)):
        sign = np.linalg.det(np.eye(4)[list(perm)])
        lc[perm] = e0123 * round(sign)
    return lc


def sym(name: str) -> sp.Symbol:
    return sp.Symbol(name)


D_SYM = sp.Symbol("d")
