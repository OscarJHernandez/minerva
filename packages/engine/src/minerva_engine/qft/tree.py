"""Tree-level QED: spin-summed |M|^2 in Mandelstam variables, crossing and the Ward identity.

The exact route (the trace recursion of ``algebra.py``, then the on-shell Mandelstam substitution) only proposes a
formula. It is shown only if explicit amplitudes agree: explicit 4x4 matrices in the Dirac and Weyl representations,
explicit spinors from the free Dirac equation, explicit transverse polarisation vectors, every spin and polarisation
configuration summed, at random on-shell kinematics (boosted, so no frame is special). Nothing here is shared with
the symbolic route except the user's conventions.
"""

from __future__ import annotations

import functools
import re
from typing import Any

import numpy as np
import sympy as sp

from ..field_report import FieldToolCheck, FieldToolRow
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from ..report_numbers import small_error
from . import algebra
from .conventions import NP, Convention, Rep, gammas4, refuse_missing, refuse_q
from .notation import read_dirac
from .render import lt_name
from .spinors import solution_basis

S, T, U = sp.symbols("s t u", real=True)
E_COUP = sp.Symbol("e", positive=True)
REL = 1e-9
_RESERVED = {"s", "t", "u", "e", "d", "i", "I"}
_MASS_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,15}$")


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _mass(text: str | None, what: str) -> tuple[sp.Expr, str]:
    if text is None:
        raise refuse_q(
            "missing_argument",
            f"{what} is required: a declared scalar name (a positive mass) or 0",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field=what,
            symbols=[what],
        )
    t = text.strip()
    if t == "0":
        return sp.Integer(0), "0"
    if not _MASS_NAME.match(t) or t in _RESERVED:
        raise refuse_q(
            "mass_not_readable",
            f"{what} must be 0 or a plain name that is not s, t, u, e, d or i",
            Status.PARSE_ERROR,
        )
    return sp.Symbol(t, positive=True), t


def _mass_latex(name: str) -> str:
    return "0" if name == "0" else lt_name(name)


# ------------------------------------------------------------------------------------------ symbolic route


def _tmul(a: algebra.TPoly, b: algebra.TPoly) -> algebra.TPoly:
    out: algebra.TPoly = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            key = tuple(sorted((*ka, *kb)))
            out[key] = out.get(key, sp.S.Zero) + va * vb
    return out


def _cs(conv: Convention) -> str:
    return "-" if conv.c == -1 else ""


def _trace(conv: Convention, text: str, moms: list[str], sc: dict[str, sp.Symbol]) -> algebra.TPoly:
    return algebra.trace_poly(read_dirac(text, moms, sc), conv, sp.Integer(4), True)


def _dots_to_scalar(t: algebra.TPoly, table: dict[tuple[str, str], sp.Expr]) -> sp.Expr:
    total = sp.S.Zero
    for atoms, coef in t.items():
        term = coef
        for a in atoms:
            if a[0] != "dot" or (a[1], a[2]) not in table:
                raise refuse_q(
                    "internal", "an index remained in a fully contracted trace", Status.NOT_VERIFIED
                )
            term = term * table[(a[1], a[2])]
        total += term
    return sp.expand(total)


def _table(
    names_masses: dict[str, sp.Expr], pairs: dict[tuple[str, str], sp.Expr], sigma: int
) -> dict[tuple[str, str], sp.Expr]:
    """User-signature dot products: sigma times the physical ones; p.p = sigma m^2."""
    tab: dict[tuple[str, str], sp.Expr] = {}
    for n, m in names_masses.items():
        tab[(n, n)] = sigma * m**2
    for key, val in pairs.items():
        a, b = sorted(key)
        tab[(a, b)] = sigma * val
    return tab


def _sum_ee_mumu(conv: Convention, me: sp.Expr, mm: sp.Expr, names: tuple[str, str]) -> sp.Expr:
    """Sum over spins of |M|^2 / (e^4 / s^2) for e-(p) e+(q) -> mu-(k) mu+(l)."""
    cs = _cs(conv)
    sc = {"me": sp.Symbol("me"), "mm": sp.Symbol("mm")}
    moms = ["p", "q", "k", "l"]
    t1 = _trace(
        conv, rf"({cs}\slashed{{q}} - me)\gamma^\mu({cs}\slashed{{p}} + me)\gamma^\nu", moms, sc
    )
    t2 = _trace(
        conv, rf"({cs}\slashed{{k}} + mm)\gamma^\mu({cs}\slashed{{l}} - mm)\gamma^\nu", moms, sc
    )
    prod = algebra.simplify_tensor(_tmul(t1, t2), sp.Integer(4))
    s_, t_, u_ = S, T, U
    pairs = {
        ("p", "q"): (s_ - 2 * me**2) / 2,
        ("k", "l"): (s_ - 2 * mm**2) / 2,
        ("p", "k"): (me**2 + mm**2 - t_) / 2,
        ("q", "l"): (me**2 + mm**2 - t_) / 2,
        ("p", "l"): (me**2 + mm**2 - u_) / 2,
        ("q", "k"): (me**2 + mm**2 - u_) / 2,
    }
    tab = _table({"p": me, "q": me, "k": mm, "l": mm}, pairs, conv.sigma)
    val = _dots_to_scalar(prod, tab)
    return sp.expand(val.subs({sc["me"]: me, sc["mm"]: mm}))


def _compton_ab(conv: Convention, m: sp.Expr) -> sp.Expr:
    """Sum over spins and photon polarisations of |M|^2 / e^4 for e(p) gamma(k) -> e(q) gamma(l)."""
    cs = _cs(conv)
    sc = {"me": sp.Symbol("me")}
    moms = ["p", "q", "k", "l"]
    xs = rf"({cs}(\slashed{{p}} + \slashed{{k}}) + me)"
    xu = rf"({cs}(\slashed{{p}} - \slashed{{l}}) + me)"
    lead = rf"({cs}\slashed{{q}} + me)"
    mid = rf"({cs}\slashed{{p}} + me)"
    gs = rf"\gamma^\nu {xs}\gamma^\mu"
    gsb = rf"\gamma_\mu {xs}\gamma_\nu"
    gu = rf"\gamma^\mu {xu}\gamma^\nu"
    gub = rf"\gamma_\nu {xu}\gamma_\mu"
    s_, u_ = S, U
    pairs = {
        ("p", "k"): (s_ - m**2) / 2,
        ("q", "l"): (s_ - m**2) / 2,
        ("p", "q"): (2 * m**2 - T) / 2,
        ("k", "l"): -T / 2,
        ("p", "l"): (m**2 - u_) / 2,
        ("q", "k"): (m**2 - u_) / 2,
    }
    tab = _table({"p": m, "q": m, "k": sp.Integer(0), "l": sp.Integer(0)}, pairs, conv.sigma)
    ds, du = s_ - m**2, u_ - m**2
    total = sp.S.Zero
    for ga, da in ((gs, ds), (gu, du)):
        for gb, db in ((gsb, ds), (gub, du)):
            tr = _trace(conv, f"{lead} {ga} {mid} {gb}", moms, sc)
            total += _dots_to_scalar(tr, tab) / (da * db)
    # photon polarisation sums: (-sigma g)(-sigma g) = +g g, already used by the lowered indices
    return sp.expand(total.subs(sc["me"], m)) if total != 0 else total


# ------------------------------------------------------------------------------------------ numerical route


def _boost(vec: NP, beta: NP) -> NP:
    b2 = float(beta @ beta)
    g = 1.0 / np.sqrt(1.0 - b2)
    e, p = vec[0], vec[1:]
    bp = float(beta @ p)
    e2 = g * (e + bp)
    p2 = p + ((g - 1.0) * bp / b2 + g * e) * beta if b2 > 0 else p
    return np.array([e2, *p2])


def _dotp(conv: Convention, a: NP, b: NP) -> float:
    eta = conv.metric(4).diagonal()
    return float(np.sum(eta * a * b))


def _phys(conv: Convention, a: NP, b: NP) -> float:
    return conv.sigma * _dotp(conv, a, b)


def _slash(conv: Convention, gam: list[NP], v: NP) -> NP:
    low = conv.metric(4).diagonal() * v
    return sum((low[mu] * gam[mu] for mu in range(4)), np.zeros((4, 4), dtype=complex))


def _spinors(conv: Convention, gam: list[NP], p: NP, m: float, kind: str) -> list[NP]:
    """Explicit solutions: orthonormal ones for m > 0; for m = 0 the vectors pslash e_i / sqrt(2E), i = 0..3
    (a spanning set with sum_i w_i wbar_i = pslash, which is all the spin sum needs)."""
    eta = conv.metric(4)
    if m > 0:
        w = solution_basis(gam, eta, conv.c, p, m, +1 if kind == "u" else -1)
        return [w[:, i] for i in range(w.shape[1])]
    ps = _slash(conv, gam, p)
    return [ps[:, i] / np.sqrt(2.0 * p[0]) for i in range(4)]


def _bar(gam: list[NP], w: NP) -> NP:
    return np.asarray(w.conj() @ gam[0])


def _transverse(k: NP, rng: np.random.Generator) -> list[NP]:
    n = k[1:] / np.linalg.norm(k[1:])
    a = rng.normal(size=3)
    a = a - (a @ n) * n
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    return [np.array([0.0, *a]), np.array([0.0, *b])]


def _momenta_cm(conv: Convention, kind: str, ms: tuple[float, float], seed: int) -> dict[str, NP]:
    """Random on-shell momenta of a 2 -> 2 process, rotated and boosted (physical momenta, contravariant)."""
    rng = np.random.default_rng(seed)
    m1, m2 = ms
    if kind == "ee_mumu":  # p q -> k l ; in: m1 m1, out: m2 m2
        e_ = max(m1, m2) + float(rng.uniform(0.6, 2.0))
        pin, pout = np.sqrt(e_**2 - m1**2), np.sqrt(e_**2 - m2**2)
        n_in = rng.normal(size=3)
        n_in /= np.linalg.norm(n_in)
        n_out = rng.normal(size=3)
        n_out /= np.linalg.norm(n_out)
        mom = {
            "p": np.array([e_, *(pin * n_in)]),
            "q": np.array([e_, *(-pin * n_in)]),
            "k": np.array([e_, *(pout * n_out)]),
            "l": np.array([e_, *(-pout * n_out)]),
        }
    elif kind == "emu_emu":  # p(e) q(mu) -> k(e) l(mu)
        e1 = m1 + float(rng.uniform(0.5, 1.5))
        pc = float(np.sqrt(e1**2 - m1**2))
        e2 = float(np.sqrt(pc**2 + m2**2))
        n_in = rng.normal(size=3)
        n_in /= np.linalg.norm(n_in)
        n_out = rng.normal(size=3)
        n_out /= np.linalg.norm(n_out)
        mom = {
            "p": np.array([e1, *(pc * n_in)]),
            "q": np.array([e2, *(-pc * n_in)]),
            "k": np.array([e1, *(pc * n_out)]),
            "l": np.array([e2, *(-pc * n_out)]),
        }
    elif kind == "compton":  # p(e) k(photon) -> q(e) l(photon), masses m1
        e1 = m1 + float(rng.uniform(0.5, 1.5))
        pc = float(np.sqrt(e1**2 - m1**2)) + 0.3
        e1 = float(np.sqrt(pc**2 + m1**2))
        n_in = rng.normal(size=3)
        n_in /= np.linalg.norm(n_in)
        n_out = rng.normal(size=3)
        n_out /= np.linalg.norm(n_out)
        mom = {
            "p": np.array([e1, *(pc * n_in)]),
            "k": np.array([pc, *(-pc * n_in)]),
            "q": np.array([e1, *(pc * n_out)]),
            "l": np.array([pc, *(-pc * n_out)]),
        }
    else:  # ee_gammagamma: p(e-) q(e+) -> k(photon) l(photon)
        e_ = m1 + float(rng.uniform(0.5, 2.0))
        pin = float(np.sqrt(e_**2 - m1**2))
        n_in = rng.normal(size=3)
        n_in /= np.linalg.norm(n_in)
        n_out = rng.normal(size=3)
        n_out /= np.linalg.norm(n_out)
        mom = {
            "p": np.array([e_, *(pin * n_in)]),
            "q": np.array([e_, *(-pin * n_in)]),
            "k": np.array([e_, *(e_ * n_out)]),
            "l": np.array([e_, *(-e_ * n_out)]),
        }
    beta = rng.normal(size=3)
    beta = beta / np.linalg.norm(beta) * float(rng.uniform(0.1, 0.6))
    return {k: _boost(v, beta) for k, v in mom.items()}


def _mandelstam(conv: Convention, kind: str, mom: dict[str, NP]) -> tuple[float, float, float]:

    def ph(a: NP, b: NP) -> float:
        return _phys(conv, a, b)

    p, q, k, l_ = mom["p"], mom["q"], mom["k"], mom["l"]
    if kind == "ee_mumu" or kind == "ee_gammagamma":
        sv = p + q
        return ph(sv, sv), ph(p - k, p - k), ph(p - l_, p - l_)
    if kind == "emu_emu":
        sv = p + q
        return ph(sv, sv), ph(p - k, p - k), ph(p - l_, p - l_)
    sv = p + k
    return ph(sv, sv), ph(p - q, p - q), ph(p - l_, p - l_)


def _amp_sq_numeric(
    conv: Convention, rep: Rep, process: str, mass: dict[str, float], e: float, seed: int
) -> tuple[float, tuple[float, float, float], float]:
    """Sum over all spin and polarisation configurations of |M|^2, the Mandelstam variables, and the largest
    relative violation of momentum conservation / on-shell conditions."""
    gam = gammas4(conv, rep)
    eta = conv.metric(4).diagonal()
    c = conv.c
    me, mm = mass["me"], mass["mm"]
    kind = {
        "ee_to_mumu": "ee_mumu",
        "emu_to_emu": "emu_emu",
        "compton": "compton",
        "ee_to_gammagamma": "ee_gammagamma",
    }[process]
    mom = _momenta_cm(conv, kind, (me, mm) if kind in ("ee_mumu", "emu_emu") else (me, me), seed)
    s, t, u = _mandelstam(conv, kind, mom)
    rng = np.random.default_rng(seed + 1000)
    sl = functools.partial(_slash, conv, gam)
    p, q, k, l_ = mom["p"], mom["q"], mom["k"], mom["l"]
    tot = 0.0
    eye = np.eye(4)

    def cur(bra: NP, ket: NP) -> NP:  # bra-bar gamma^mu ket, contravariant components
        return np.array([bra @ gam[mu] @ ket for mu in range(4)])

    if process == "ee_to_mumu":
        for up in _spinors(conv, gam, p, me, "u"):
            for vq in _spinors(conv, gam, q, me, "v"):
                j1 = cur(_bar(gam, vq), up)
                for uk in _spinors(conv, gam, k, mm, "u"):
                    for vl in _spinors(conv, gam, l_, mm, "v"):
                        j2 = cur(_bar(gam, uk), vl)
                        m_ = e**2 / s * np.sum(eta * j1 * j2)
                        tot += abs(m_) ** 2
    elif process == "emu_to_emu":
        for up in _spinors(conv, gam, p, me, "u"):
            for uq in _spinors(conv, gam, q, mm, "u"):
                j2 = cur(_bar(gam, uq), uq) * 0
                for uk in _spinors(conv, gam, k, me, "u"):
                    j1 = cur(_bar(gam, uk), up)
                    for ul in _spinors(conv, gam, l_, mm, "u"):
                        j2 = cur(_bar(gam, ul), uq)
                        m_ = e**2 / t * np.sum(eta * j1 * j2)
                        tot += abs(m_) ** 2
    elif process == "compton":
        ds, du = s - me**2, u - me**2
        ek, el = _transverse(k, rng), _transverse(l_, rng)
        xs = c * (sl(p) + sl(k)) + me * eye
        xu = c * (sl(p) - sl(l_)) + me * eye
        for up in _spinors(conv, gam, p, me, "u"):
            for uq in _spinors(conv, gam, q, me, "u"):
                bar = _bar(gam, uq)
                for a in ek:
                    for b in el:
                        mat = sl(b) @ xs @ sl(a) / ds + sl(a) @ xu @ sl(b) / du
                        tot += abs(e**2 * (bar @ mat @ up)) ** 2
    else:  # ee_to_gammagamma
        dt, du = t - me**2, u - me**2
        e1, e2 = _transverse(k, rng), _transverse(l_, rng)
        x1 = c * (sl(p) - sl(k)) + me * eye
        x2 = c * (sl(p) - sl(l_)) + me * eye
        for up in _spinors(conv, gam, p, me, "u"):
            for vq in _spinors(conv, gam, q, me, "v"):
                bar = _bar(gam, vq)
                for a in e1:
                    for b in e2:
                        mat = sl(b) @ x1 @ sl(a) / dt + sl(a) @ x2 @ sl(b) / du
                        tot += abs(e**2 * (bar @ mat @ up)) ** 2
    cons = (
        np.abs(p + q - k - l_)
        if kind in ("ee_mumu", "emu_emu", "ee_gammagamma")
        else np.abs(p + k - q - l_)
    )
    if kind == "emu_emu":
        cons = np.abs(p + q - k - l_)
    return float(tot), (s, t, u), float(cons.max())


def _mass_values(me_name: str, mm_name: str) -> dict[str, float]:
    return {
        "me": 0.0 if me_name == "0" else 0.37,
        "mm": 0.0 if mm_name == "0" else 0.83,
    }


def _eval(expr: sp.Expr, subs: dict[sp.Symbol, float]) -> float:
    return float(sp.N(expr.subs(subs), 25))


def _check_numeric(
    conv: Convention,
    process: str,
    sym: sp.Expr,
    me: sp.Expr,
    mm: sp.Expr,
    me_name: str,
    mm_name: str,
    sum_over: bool,
) -> list[FieldToolCheck]:
    """``sym`` is the spin-summed |M|^2 with the coupling e left as a symbol. Compare with explicit amplitudes."""
    mv = _mass_values(me_name, mm_name)
    e = 0.9
    subs: dict[sp.Symbol, float] = {E_COUP: e}
    pairs = (
        ((me, mv["me"]), (mm, mv["mm"]))
        if process in ("ee_to_mumu", "emu_to_emu")
        else ((me, mv["me"]),)
    )
    for expr, val in pairs:
        if isinstance(expr, sp.Symbol):
            subs[expr] = val
    worst = 0.0
    ok = True
    worst_cons = 0.0
    worst_sum = 0.0
    n = 0
    for rep in ("dirac", "weyl"):
        for seed in (4, 9):
            amp, (s, t, u), cons = _amp_sq_numeric(conv, rep, process, mv, e, seed)
            subs2 = {**subs, S: s, T: t, U: u}
            want = _eval(sym, subs2)
            rel = abs(amp - want) / max(abs(amp), abs(want), 1e-300)
            worst = max(worst, rel)
            ok = ok and rel < REL
            tot_m = 2 * mv["me"] ** 2 + (
                2 * mv["mm"] ** 2 if process in ("ee_to_mumu", "emu_to_emu") else 0.0
            )
            rs = abs(s + t + u - tot_m) / max(abs(s) + abs(t) + abs(u), 1e-300)
            worst_sum = max(worst_sum, rs)
            worst_cons = max(worst_cons, cons)
            n += 1
    return [
        FieldToolCheck(
            name=(
                "numerical: explicit amplitudes (4x4 matrices in the Dirac and Weyl representations, explicit spinors from "
                "the free Dirac equation, explicit transverse photon polarisations, every spin and polarisation "
                f"configuration summed) at {n} random on-shell, boosted kinematic points agree with the formula "
                f"evaluated at the s, t, u of those momenta (worst relative difference {small_error(worst)})"
            ),
            passed=ok,
        ),
        FieldToolCheck(
            name=(
                "numerical: s + t + u equals the sum of the squared masses at every explicit point "
                f"(worst relative violation {small_error(worst_sum)}; momentum conservation to {small_error(worst_cons)})"
            ),
            passed=worst_sum < 1e-9 and worst_cons < 1e-9,
        ),
    ]


# ------------------------------------------------------------------------------------------ actions


def _latex_result(sym: sp.Expr) -> str:
    from ..latexprint import to_latex

    return to_latex(sp.factor(sp.together(sym)) if sym.free_symbols else sym)


def _prefactor_text(avg: str) -> str:
    return r"\frac{1}{4}" if avg == "initial_states" else ""


def _avg(args_avg: str | None) -> str:
    if args_avg is None:
        raise refuse_q(
            "convention_missing",
            "say whether to average over the initial spins (spin_average = initial_states, a factor 1/4 for two "
            "spin-1/2 particles or a spin-1/2 particle and a photon) or to leave the sum (none); no default",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="spin_average",
            symbols=["spin_average"],
            suggestions=["initial_states", "none"],
        )
    return args_avg


def _on_shell_form(
    expr: sp.Expr, var: sp.Symbol, others: tuple[sp.Symbol, sp.Symbol], total: sp.Expr
) -> sp.Expr:
    """Remove the redundant variable from the numerator using s + t + u = sum of the squared masses (which holds on
    shell and is checked on every explicit point); the denominator is kept as the diagrams give it."""
    num, den = sp.fraction(sp.together(expr))
    num = sp.expand(num.subs(var, total - others[0] - others[1]))
    return sp.factor(sp.cancel(num / den))


def source_sum(conv: Convention, process: str, me: sp.Expr, mm: sp.Expr) -> sp.Expr:
    """Spin-summed |M|^2 with e left as a symbol (Mandelstam form on the mass shell)."""
    m2 = 2 * me**2 + 2 * mm**2
    if process == "ee_to_mumu":
        raw = E_COUP**4 / S**2 * _sum_ee_mumu(conv, me, mm, ("p", "q"))
        return _on_shell_form(raw, S, (T, U), m2)
    if process == "compton":
        return _on_shell_form(E_COUP**4 * _compton_ab(conv, me), T, (S, U), 2 * me**2)
    if process == "emu_to_emu":  # crossed from ee -> mumu: s_b = t_n, t_b = u_n, u_b = s_n, sign +
        raw = E_COUP**4 / S**2 * _sum_ee_mumu(conv, me, mm, ("p", "q"))
        return _on_shell_form(_swap(raw, {S: T, T: U, U: S}), T, (S, U), m2)
    if (
        process == "ee_to_gammagamma"
    ):  # crossed from Compton: s_c = t_a, t_c = s_a, u_c = u_a, sign -1
        raw = E_COUP**4 * _compton_ab(conv, me)
        return _on_shell_form(-_swap(raw, {S: T, T: S, U: U}), S, (T, U), 2 * me**2)
    raise refuse_q("unknown_process", "unknown process", Status.UNSUPPORTED)


def _swap(expr: sp.Expr, mapping: dict[sp.Symbol, sp.Symbol]) -> sp.Expr:
    return expr.subs(mapping, simultaneous=True)


def _kappa(conv: Convention) -> None:
    from .spinors import _require_kappa

    _require_kappa(conv, "tree-level amplitudes with explicit spinors")


def _masses_for(args: Any, process: str) -> tuple[sp.Expr, sp.Expr, str, str]:
    me, me_n = _mass(args.electron_mass, "electron_mass")
    if process in ("ee_to_mumu", "emu_to_emu"):
        mm, mm_n = _mass(args.muon_mass, "muon_mass")
    else:
        mm, mm_n = me, me_n
    return me, mm, me_n, mm_n


def _result_rows(
    process: str, avg: str, sym: sp.Expr, me_n: str, mm_n: str, crossing_note: str | None
) -> list[FieldToolRow]:
    title = {
        "ee_to_mumu": r"e^-(p)\,e^+(q) \to \mu^-(k)\,\mu^+(l)",
        "compton": r"e^-(p)\,\gamma(k) \to e^-(q)\,\gamma(l)",
        "emu_to_emu": r"e^-(p)\,\mu^-(q) \to e^-(k)\,\mu^-(l)",
        "ee_to_gammagamma": r"e^-(p)\,e^+(q) \to \gamma(k)\,\gamma(l)",
    }[process]
    fac = 4 if avg == "initial_states" else 1
    val = sp.together(sym / fac)
    label = r"\overline{\sum}|\mathcal{M}|^2" if avg == "initial_states" else r"\sum|\mathcal{M}|^2"
    rows = [
        _row("Process", title),
        _row(
            "Spin-summed squared amplitude" if avg == "none" else "Spin-averaged squared amplitude",
            rf"{label} = {_latex_result(val)}",
            "s, t, u are the physical Mandelstam variables (s = (p+q)^2 or (p+k)^2 with the physical signature, t = (p-k)^2 or (p-q)^2, u = (p-l)^2), no relation among them is used: s + t + u = sum of the squared masses holds on shell",
        ),
    ]
    if crossing_note:
        rows.append(_row("Crossing", crossing_note))
    return rows


def amplitude_squared(args: Any, conv: Convention, crossing_of: str | None = None) -> Outcome:
    _kappa(conv)
    _need_process(
        args, "amplitude_squared", ["ee_to_mumu", "compton", "emu_to_emu", "ee_to_gammagamma"]
    )
    process = args.process
    avg = _avg(args.spin_average)
    me, mm, me_n, mm_n = _masses_for(args, process)
    sym = source_sum(conv, process, me, mm)
    out = Outcome(exact=False)
    note = None
    if process in ("emu_to_emu", "ee_to_gammagamma"):
        note = (
            r"obtained from e^-e^+ \to \mu^-\mu^+ with (s,t,u) \to (t,u,s), sign +, two fermion lines crossed"
            if process == "emu_to_emu"
            else r"obtained from Compton scattering with (s,t,u) \to (t,s,u) and an overall sign -1, one fermion crossed"
        )
    out.rows += _result_rows(process, avg, sym, me_n, mm_n, note)
    out.checks += _check_numeric(conv, process, sym, me, mm, me_n, mm_n, True)
    if not sym.has(S) and not sym.has(T) and not sym.has(U):
        out.checks.append(FieldToolCheck(name="the result depends on the kinematics", passed=False))
    out.conditions += [
        f"Metric {conv.signature}, {{gamma,gamma}} = {'+' if conv.c == 1 else '-'}2g. Tree level, one-photon (or two-diagram) QED amplitude, coupling e, "
        "photon polarisations summed with -sigma g (checked against explicit transverse polarisations); fermion masses "
        f"{_mass_latex(me_n)}" + (f" and {_mass_latex(mm_n)}" if mm_n != me_n else "") + ".",
        "The exact formula is the trace recursion followed by the on-shell substitution; it is shown only because the explicit-amplitude route agrees.",
        "The numerical route is a finite set of random on-shell kinematic points: strong evidence, not a proof for all s, t, u.",
    ]
    return out


# ------------------------------------------------------------------------------------------ Ward identity


def _ward_compton_symbolic(conv: Convention, m: sp.Expr) -> list[sp.Expr]:
    """Coefficients of the tensor T^{nu nu'} = sum_spins M^nu(k) M^nu'(k)* with the polarisation of one photon replaced
    by its momentum; all must vanish on shell."""
    cs = _cs(conv)
    sc = {"me": sp.Symbol("me")}
    lq = rf"{cs}\slashed{{q}}"
    xs = rf"({cs}(\slashed{{p}} + \slashed{{k}}) + me)"
    xu = rf"({cs}(\slashed{{q}} - \slashed{{k}}) + me)"
    lead = rf"({lq} + me)"
    mid = rf"({cs}\slashed{{p}} + me)"
    ks = r"\slashed{k}"
    gs = rf"\gamma^\nu {xs} {ks}"
    gsb = rf"{ks} {xs} \gamma^\sigma"
    gu = rf"{ks} {xu} \gamma^\nu"
    gub = rf"\gamma^\sigma {xu} {ks}"
    p_ = ("p", "k", "q")  # l = p + k - q is eliminated
    sig = conv.sigma
    s_, t_ = S, T
    u_ = 2 * m**2 - S - T
    tab = {
        ("p", "p"): sig * m**2,
        ("q", "q"): sig * m**2,
        ("k", "k"): sp.Integer(0),
        ("k", "p"): sig * (s_ - m**2) / 2,
        ("p", "q"): sig * (2 * m**2 - t_) / 2,
        ("k", "q"): sig * (m**2 - u_) / 2,
    }
    ds, du = s_ - m**2, u_ - m**2
    total: algebra.TPoly = {}
    for ga, da in ((gs, ds), (gu, du)):
        for gb, db in ((gsb, ds), (gub, du)):
            tr = algebra.trace_poly(
                read_dirac(f"{lead} {ga} {mid} {gb}", [*p_], sc), conv, sp.Integer(4), True
            )
            for atoms, coef in tr.items():
                total[atoms] = total.get(atoms, sp.S.Zero) + coef / (da * db)
    # evaluate each tensor structure's coefficient with momentum dots replaced
    coeffs: dict[tuple[tuple[str, ...], ...], sp.Expr] = {}
    for atoms, coef in total.items():
        keep: list[tuple[str, ...]] = []
        for a in atoms:
            if a[0] == "dot" and not algebra.is_index(a[1]) and not algebra.is_index(a[2]):
                coef = coef * tab[(a[1], a[2])] if (a[1], a[2]) in tab else coef * tab[(a[2], a[1])]
            else:
                keep.append(a)
        key = tuple(sorted(keep))
        coeffs[key] = coeffs.get(key, sp.S.Zero) + coef
    return [sp.simplify(sp.together(v.subs(sc["me"], m))) for v in coeffs.values()]


def _need_process(args: Any, action: str, supported: list[str]) -> None:
    if args.process is None:
        raise refuse_missing(
            action,
            ["process"],
            detail="the supported values are " + ", ".join(supported),
            suggestions={"process": supported},
        )


def ward_identity(args: Any, conv: Convention) -> Outcome:
    _kappa(conv)
    _need_process(args, "ward_identity", ["compton", "ee_to_mumu"])
    process = args.process
    if process not in ("compton", "ee_to_mumu"):
        raise refuse_q(
            "unsupported_process",
            "the Ward identity is checked for compton and ee_to_mumu",
            Status.UNSUPPORTED,
        )
    me, _mm, me_n, mm_n = _masses_for(args, process)
    out = Outcome(exact=False)
    worst = 0.0
    n = 0
    for rep in ("dirac", "weyl"):
        gam = gammas4(conv, rep)
        mv = _mass_values(me_n, mm_n)
        for seed in (2, 7):
            if process == "compton":
                mom = _momenta_cm(conv, "compton", (mv["me"], mv["me"]), seed)
                p, q, k, l_ = mom["p"], mom["q"], mom["k"], mom["l"]
                s, _t, u = _mandelstam(conv, "compton", mom)
                rng = np.random.default_rng(seed)
                el = _transverse(l_, rng)
                eye = np.eye(4)
                sl = functools.partial(_slash, conv, gam)
                xs = conv.c * (sl(p) + sl(k)) + mv["me"] * eye
                xu = conv.c * (sl(p) - sl(l_)) + mv["me"] * eye
                for up in _spinors(conv, gam, p, mv["me"], "u"):
                    for uq in _spinors(conv, gam, q, mv["me"], "u"):
                        bar = _bar(gam, uq)
                        for b in el:
                            mat = sl(b) @ xs @ sl(k) / (s - mv["me"] ** 2) + sl(k) @ xu @ sl(b) / (
                                u - mv["me"] ** 2
                            )
                            val = abs(bar @ mat @ up)
                            worst = max(worst, val)
                n += 1
            else:
                mom = _momenta_cm(conv, "ee_mumu", (mv["me"], mv["mm"]), seed)
                p, q = mom["p"], mom["q"]
                sl = functools.partial(_slash, conv, gam)
                for up in _spinors(conv, gam, p, mv["me"], "u"):
                    for vq in _spinors(conv, gam, q, mv["me"], "v"):
                        val = abs(_bar(gam, vq) @ sl(p + q) @ up)
                        worst = max(worst, val)
                k, l_ = mom["k"], mom["l"]
                for uk in _spinors(conv, gam, k, mv["mm"], "u"):
                    for vl in _spinors(conv, gam, l_, mv["mm"], "v"):
                        worst = max(worst, abs(_bar(gam, uk) @ sl(k + l_) @ vl))
                n += 1
    ok_num = worst < 1e-9
    out.checks.append(
        FieldToolCheck(
            name=(
                "numerical: the explicit amplitude with the polarisation (or photon propagator index) replaced by the photon momentum "
                f"vanishes for every spin configuration and transverse polarisation of the other photon, at {n} random on-shell boosted points "
                f"in the Dirac and Weyl representations (largest absolute value {small_error(worst)})"
            ),
            passed=ok_num,
        )
    )
    if process == "compton":
        coeffs = _ward_compton_symbolic(conv, me)
        out.checks.append(
            FieldToolCheck(
                name=(
                    "symbolic: the spin-summed tensor sum M^nu(k) M^nu'(k)* (polarisation of one photon replaced by k) has every "
                    "coefficient equal to zero after the on-shell substitution (u = 2 m^2 - s - t)"
                ),
                passed=all(c == 0 for c in coeffs),
            )
        )
        out.rows.append(
            _row(
                "Ward identity",
                r"k_\mu\,\mathcal{M}^{\mu\nu}(p,k\to q,l) = 0\quad\text{for both orderings of the two diagrams, } \epsilon^*_\nu\,\text{arbitrary}",
            )
        )
    else:
        out.checks.append(
            FieldToolCheck(
                name="symbolic: tr[(c q-slash - m)(p-slash + q-slash)(c p-slash + m)(p-slash + q-slash)] = 0 on shell",
                passed=_ward_ee_symbolic(conv, me),
            )
        )
        out.rows.append(
            _row(
                "Current conservation",
                r"\bar v(q)\,(\cancel{p}+\cancel{q})\,u(p) = 0,\qquad \bar u(k)\,(\cancel{k}+\cancel{l})\,v(l) = 0",
            )
        )
    out.conditions.append(
        "The identity is a property of the amplitude with the external fermions on shell and one photon line contracted with its own momentum."
    )
    return out


def _ward_ee_symbolic(conv: Convention, m: sp.Expr) -> bool:
    cs = _cs(conv)
    sc = {"me": sp.Symbol("me")}
    tr = algebra.trace_poly(
        read_dirac(
            rf"({cs}\slashed{{q}} - me)(\slashed{{p}}+\slashed{{q}})({cs}\slashed{{p}} + me)(\slashed{{p}}+\slashed{{q}})",
            ["p", "q"],
            sc,
        ),
        conv,
        sp.Integer(4),
        True,
    )
    sig = conv.sigma
    s_ = S
    tab = {("p", "p"): sig * m**2, ("q", "q"): sig * m**2, ("p", "q"): sig * (s_ - 2 * m**2) / 2}
    val = sp.S.Zero
    for atoms, coef in tr.items():
        term = coef
        for a in atoms:
            term = term * tab[(a[1], a[2])]
        val += term
    return bool(sp.simplify(val.subs(sc["me"], m)) == 0)


def crossing(args: Any, conv: Convention) -> Outcome:
    _need_process(args, "crossing", ["emu_to_emu", "ee_to_gammagamma"])
    if args.process not in ("emu_to_emu", "ee_to_gammagamma"):
        raise refuse_q(
            "unsupported_process",
            "crossing produces emu_to_emu (from ee_to_mumu) or ee_to_gammagamma (from compton)",
            Status.UNSUPPORTED,
        )
    out = amplitude_squared(args, conv)
    return out
