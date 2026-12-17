"""The ``dirac_algebra`` tool: gamma-matrix algebra, spinors, tree-level |M|^2 and one-loop integrals.

Every result is proposed by an exact algebraic route and is shown only if an independent numerical route (explicit
matrices, explicit spinors and amplitudes, numerical integration) agrees; the two are reported separately. The
conventions (metric signature, sign of the Clifford relation, sign of epsilon^{0123}, the dimension, the spin
statistics of a Fierz identity) are the user's and have no default. See ``docs/qft.md``.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

import sympy as sp
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..errors import LimitError, MinervaMathError
from ..field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from ..latexprint import to_latex
from ..models import Status
from ..notation.models import InputCode
from ..quantum.common import Outcome
from . import algebra, numeric, render
from .conventions import Convention, QftRefusal, need_conventions, refuse_q
from .notation import GREEK, canon_momentum, read_dirac

Text = Annotated[str, Field(min_length=1, max_length=400)]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,15}$")]
_TEX_PRIME = re.compile(r"\s*\^\s*(?:\{\s*\\prime\s*\\prime\s*\}|\{?\s*\\prime\s*\}?)\s*$")


def primed_name(raw: str) -> str:
    """A declared momentum with one or two trailing primes as its internal name (``p'`` is ``p_prime``,
    ``p_{f}''`` is ``p_f_prime_prime``); any other name is returned unchanged."""
    text = raw.strip()
    m = _TEX_PRIME.search(text)
    if m:
        text = text[: m.start()] + "'" * m.group(0).count("\\prime")
    base = text.rstrip("'")
    primes = len(text) - len(base)
    if primes == 0 or primes > 2:
        return raw
    base = re.sub(r"^([A-Za-z][A-Za-z0-9]*)_\{([A-Za-z0-9]+)\}$", r"\1_\2", base)
    return base + "_prime" * primes


Signature = Literal["+---", "-+++"]
Action = Literal[
    "trace",
    "contract",
    "spin_sum",
    "fierz",
    "amplitude_squared",
    "crossing",
    "ward_identity",
    "feynman_parameters",
    "loop_integral",
    "passarino_veltman",
    "three_point",
    "four_point",
    "triangle_reduction",
    "qed_vertex",
    "equivalent",
    "bilinear",
    "bilinear_decompose",
    "two_loop",
    "counterterm",
]


class DiracAlgebraInput(BaseModel):
    """Arguments of ``dirac_algebra``. The conventions are the user's; none has a default."""

    model_config = ConfigDict(extra="forbid")

    action: Action
    signature: Signature | None = Field(
        default=None,
        description="Metric signature, the user's choice: +--- or -+++. Required by every action. No default.",
    )
    clifford: Literal["+", "-"] | None = Field(
        default=None,
        description=(
            "Sign in {gamma^mu, gamma^nu} = +2 g^{mu nu} ('+', Peskin-Schroeder with +---) or -2 g^{mu nu} "
            "('-', Srednicki with -+++). Required for the gamma-matrix actions. No default."
        ),
    )
    epsilon_convention: Literal["+1", "-1"] | None = Field(
        default=None,
        description="The value of epsilon^{0123} (+1 or -1); required when gamma5 occurs. gamma5 = i g0 g1 g2 g3. No default.",
    )
    dimension: Literal["4", "d"] | None = Field(
        default=None,
        description=(
            "trace, contract: the dimension of the gamma algebra, 4 or d (symbolic, tr 1 = 4 kept). gamma5 needs 4. "
            "No default. The loop regulator 4-2eps is NOT a value of this field: it is `loop_dimension`."
        ),
    )

    @field_validator("dimension", mode="before")
    @classmethod
    def _dimension_names_the_loop_field(cls, v: Any) -> Any:
        if isinstance(v, str) and v not in ("4", "d"):
            raise ValueError(
                "`dimension` is the dimension of the gamma algebra and takes '4' or 'd' (symbolic) only; a "
                "regulator such as 4-2eps is the user's choice of the loop dimension and goes in `loop_dimension` "
                "('d' or '4-2eps') of the loop actions, not here"
            )
        return v

    momenta: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Declared momenta, e.g. p, q, p_f; a primed momentum may be written p' or p'' (also p^{\\prime}).",
    )

    @field_validator("momenta", mode="before")
    @classmethod
    def _primed_momenta(cls, v: Any) -> Any:
        """``p'`` (one or two primes, or ``p^{\\prime}``) is the momentum ``p_prime`` (``p_prime_prime``): the
        name the gamma-expression and bilinear readers give ``p'`` in an expression."""
        if not isinstance(v, list):
            return v
        return [primed_name(x) if isinstance(x, str) else x for x in v]

    scalars: list[Name] = Field(
        default_factory=list,
        max_length=8,
        description="Positive real scalar symbols the call uses (masses, couplings, invariants such as s).",
    )
    expression: Text | None = Field(
        default=None,
        description=(
            r"trace, contract: a Dirac string in LaTeX syntax, e.g. \gamma^\mu \slashed{p} \gamma^\nu \slashed{q}; free indices upper, "
            r"a summed index once upper and once lower (\gamma^\mu ... \gamma_\mu); \slashed{p}, pslash, \gamma^5."
        ),
    )
    fierz_statistics: Literal["commuting", "anticommuting"] | None = Field(
        default=None,
        description="fierz: whether the spinors commute (c-number) or anticommute (field operators). Required.",
    )
    structure: Literal["S", "V", "T", "A", "P"] | None = Field(
        default=None, description="fierz: one structure to rearrange; omit for the full table."
    )
    process: Literal["ee_to_mumu", "compton", "emu_to_emu", "ee_to_gammagamma"] | None = None
    electron_mass: Text | None = Field(
        default=None,
        description="a declared scalar name, or 0; required for the tree-level actions",
    )
    muon_mass: Text | None = Field(
        default=None, description="ee_to_mumu, emu_to_emu: a declared scalar name, or 0"
    )
    spin_average: Literal["initial_states", "none"] | None = Field(
        default=None,
        description="amplitude_squared, crossing: average over initial spins (1/4 for two spin-1/2 or spin-1/2 + photon) or none",
    )
    # loops
    loop_kind: Literal["master", "tadpole", "bubble"] | None = None
    shifts: list[Text] = Field(default_factory=list, max_length=4)
    masses: list[Text] = Field(default_factory=list, max_length=4)
    numerator_power: int | None = Field(default=None, ge=0, le=3)
    denominator_power: int | None = Field(default=None, ge=1, le=8)
    delta: Text | None = None
    momentum_squared: Text | None = Field(
        default=None,
        description="loop_integral (bubble) and passarino_veltman only: p^2 in the user's signature, a declared "
        "scalar name or a number. The C_0 / D_0 / vertex actions take `invariants` instead.",
    )
    loop_dimension: Literal["d", "4-2eps"] | None = None
    invariants: list[Text] = Field(
        default_factory=list,
        max_length=6,
        description="External invariants in the user's signature, Denner's order: C_0 takes p1^2, (p2-p1)^2, p2^2; "
        "D_0 takes p1^2, (p2-p1)^2, (p3-p2)^2, p3^2, p2^2, (p3-p1)^2. A number, a declared name or k times a declared "
        "name squared (-2, s, 4 m^2). qed_vertex takes one: q^2. The bubble and passarino_veltman take "
        "`momentum_squared` instead.",
    )
    tensor_rank: Literal[1, 2] | None = Field(
        default=None, description="triangle_reduction: 1 or 2"
    )
    other: Text | None = Field(
        default=None,
        description=(
            r"equivalent: the second gamma-matrix expression (gamma^0..gamma^3 may be written; same free indices as "
            r"`expression`). bilinear: the right side of the stated identity, `expression` being the left side."
        ),
    )
    definitions: list[Text] = Field(
        default_factory=list,
        max_length=4,
        description="bilinear: user combinations of declared momenta, e.g. 'q = p_f - p_i'.",
    )
    scheme: Literal["MS", "MSbar"] | None = Field(
        default=None,
        description="counterterm: MS (the pole in epsilon only) or MSbar (the pole with -gamma_E + ln 4 pi). The user's choice; no default.",
    )
    interaction: Text | None = Field(
        default=None,
        description=r"counterterm: the interaction term of the real scalar Lagrangian as the user wrote it, e.g. -\frac{\lambda}{4!}\phi^4 (normalisation required; the coupling and the mass in scalars, the mass in masses, loop_dimension 4-2eps).",
    )
    structures: list[Text] = Field(
        default_factory=list,
        max_length=6,
        description=(
            r"bilinear_decompose: the allowed structures, each a full bilinear with the spinors of `expression`, "
            r"e.g. \bar{u}(p_f)\gamma^\mu\gamma^5 u(p_i); the coefficient factors such as 1/(2m) are written in "
            "them and the fitted coefficients are constants."
        ),
    )
    two_loop_kind: Literal["sunset", "vacuum", "tadpole_product", "bubble_product"] | None = Field(
        default=None,
        description=(
            "two_loop (loop_dimension d or 4-2eps, Euclidean measure d^dk d^dl/(2pi)^2d): sunset (massless, "
            "momentum_squared spacelike), vacuum (3 masses, one nonzero), tadpole_product (2 masses), "
            "bubble_product (massless, momentum_squared)."
        ),
    )


# ------------------------------------------------------------------------------------------ helpers


def _row(label: str, latex: str, condition: str | None = None) -> FieldToolRow:
    return FieldToolRow(label=label, latex=latex, condition=condition)


def _scalars(names: list[str]) -> dict[str, sp.Symbol]:
    out: dict[str, sp.Symbol] = {}
    for n in names:
        if n in ("d", "i", "I"):
            raise refuse_q(
                "reserved_scalar_name",
                f"'{n}' is reserved (dimension or imaginary unit)",
                Status.PARSE_ERROR,
            )
        out[n] = sp.Symbol(n, positive=True)
    return out


def _momenta(args: DiracAlgebraInput) -> list[str]:
    out = []
    for m in args.momenta:
        c = canon_momentum(m)
        if c in GREEK or c.startswith("_"):
            raise refuse_q(
                "momentum_name_is_index",
                f"'{m}' is a Lorentz index name, choose another",
                Status.PARSE_ERROR,
            )
        out.append(c)
    return out


def _conventions(args: DiracAlgebraInput, needs_eps: bool) -> Convention:
    conv = need_conventions(args.signature, args.clifford)
    if needs_eps:
        if args.epsilon_convention is None:
            raise refuse_q(
                "convention_missing",
                "gamma5 traces carry the sign of the Levi-Civita symbol: say whether epsilon^{0123} = +1 or -1 "
                "(gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3 in both); no default",
                Status.PARSE_ERROR,
                code=InputCode.CONVENTION_MISSING,
                field="epsilon_convention",
                symbols=["epsilon_convention"],
                suggestions=["+1", "-1"],
            )
        conv = Convention(conv.signature, conv.clifford, int(args.epsilon_convention))
    return conv


def _need(args: DiracAlgebraInput, *names: str) -> None:
    missing = [n for n in names if getattr(args, n) in (None, [])]
    if missing:
        raise refuse_q(
            "missing_argument",
            "required argument(s) not given: " + ", ".join(missing),
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field=missing[0],
            symbols=missing,
        )


def _conv_rows(conv: Convention, dim: str | None = None) -> list[str]:
    out = [
        f"Metric signature {conv.signature}; {{gamma^mu, gamma^nu}} = {'+' if conv.c == 1 else '-'}2 g^(mu nu); "
        "p-slash = gamma^mu p_mu; tr 1 = 4."
    ]
    if conv.eps0123 is not None:
        out.append(
            f"gamma5 = i gamma^0 gamma^1 gamma^2 gamma^3 and epsilon^(0123) = {conv.eps0123:+d}; a momentum "
            "in an epsilon slot is contracted with its lowered components, epsilon(a,b,c,d) = epsilon^(mu nu rho sigma) a_mu b_nu c_rho d_sigma."
        )
    if dim:
        out.append(f"Dimension {dim}.")
    return out


def _numeric_check(res: numeric.CheckResult, what: str) -> FieldToolCheck:
    return FieldToolCheck(
        name=f"{what}: {res.detail}"
        + (f" (worst relative difference {res.worst:.1e})" if res.passed else ""),
        passed=res.passed,
    )


# ------------------------------------------------------------------------------------------ trace / contract


def _scalar_symbols(args: DiracAlgebraInput) -> tuple[dict[str, sp.Symbol], list[sp.Symbol]]:
    sc = _scalars(args.scalars)
    return sc, list(sc.values())


def _read(
    args: DiracAlgebraInput,
) -> tuple[dict[tuple[tuple[str, ...], ...], sp.Expr], bool, list[str], dict[str, sp.Symbol]]:
    _need(args, "expression")
    sc, _ = _scalar_symbols(args)
    moms = _momenta(args)
    poly = read_dirac(args.expression or "", moms, sc)
    has5 = any(it[0] == "5" for w in poly for it in w)
    return poly, has5, moms, sc


def _trace(args: DiracAlgebraInput) -> Outcome:
    poly, has5, moms, sc = _read(args)
    _need(args, "dimension")
    dim = args.dimension or "4"
    d, four = algebra.dim_symbol(dim)
    if has5 and not four:
        raise algebra.gamma5_refusal()
    conv = _conventions(args, has5)
    result = algebra.trace_poly(poly, conv, d, four)
    out = Outcome(exact=False)
    out.rows.append(
        _row(
            "Trace",
            rf"\mathrm{{tr}}\left[{render.lt_wpoly(poly)}\right] = {render.lt_tpoly(result)}",
        )
    )
    # route 1 (exact, second ordering): the trace of the reversed words, recursed from the other end
    if not has5:
        rev = {tuple(reversed(w)): c for w, c in poly.items()}
        again = algebra.trace_poly(rev, conv, d, four)
        same = _tzero(result, again)
        out.checks.append(
            FieldToolCheck(
                name="symbolic: tr(a1 ... an) = tr(an ... a1) (the reversed product, recursed from the other end, "
                "gives the same expression exactly)",
                passed=same,
            )
        )
    # route 2: explicit matrices
    dims = (4,) if four else (2, 4, 6, 8)
    res = numeric.compare_wpoly(
        conv, poly, {}, moms, list(sc.values()), dims, trace=True, rhs_tensor=result, need_g5=has5
    )
    label = (
        "numerical: explicit 4x4 matrices in the Dirac and Weyl representations, complex random momenta, every "
        "component of free indices, sums over summed indices written out"
        if four
        else "numerical: explicit matrices in the Dirac and Weyl representations (d = 4) and in dimensions 2, 6, 8 "
        "(Jordan-Wigner matrices, normalised to tr 1 = 4); a polynomial in d of degree at most the number of "
        "summed indices is fixed by its values at 4 dimensions"
    )
    out.checks.append(_numeric_check(res, label))
    out.conditions += _conv_rows(conv, dim)
    if not four:
        out.conditions.append(
            "d symbolic: the numerical route covers d = 2, 4, 6, 8 only; the formula in d is the recursion's, "
            "pinned by those values (at most 3 summed pairs are accepted so that the polynomial is determined)."
        )
    return out


def _tzero(a: algebra.TPoly, b: algebra.TPoly) -> bool:
    keys = set(a) | set(b)
    return all(sp.expand(a.get(k, 0) - b.get(k, 0)) == 0 for k in keys)


def _contract(args: DiracAlgebraInput) -> Outcome:
    poly, has5, moms, sc = _read(args)
    _need(args, "dimension")
    dim = args.dimension or "4"
    d, four = algebra.dim_symbol(dim)
    if has5 and not four:
        raise algebra.gamma5_refusal()
    conv = _conventions(args, False)
    if has5:
        conv = _conventions(args, has5)
    pairs = max(len(_pairs(w)) for w in poly)
    if pairs == 0:
        raise refuse_q(
            "nothing_to_contract", "the expression has no summed index pair", Status.UNCHANGED
        )
    if not four and pairs > 3:
        raise refuse_q(
            "too_many_summed_pairs",
            "at most 3 summed index pairs are reduced in dimension d (so that the numerical check fixes the "
            "polynomial in d)",
            Status.RESOURCE_LIMIT,
        )
    result = algebra.eliminate_contractions(poly, conv, d, four)
    out = Outcome(exact=False)
    out.rows.append(_row("Reduced", f"{render.lt_wpoly(poly)} = {render.lt_wpoly(result)}"))
    if not has5:
        t1 = algebra.trace_poly(poly, conv, d, four)
        t2 = algebra.trace_poly(result, conv, d, four)
        out.checks.append(
            FieldToolCheck(
                name="symbolic: the trace of the original product (summed indices contracted by the trace recursion, "
                "g^mu_mu = d) equals the trace of the reduced one, exactly",
                passed=_tzero(t1, t2),
            )
        )
    dims = (4,) if four else (2, 4, 6, 8)
    res = numeric.compare_wpoly(
        conv, poly, result, moms, list(sc.values()), dims, trace=False, need_g5=has5
    )
    out.checks.append(
        _numeric_check(
            res,
            "numerical: both sides as explicit matrices (Dirac and Weyl representations"
            + ("" if four else "; dimensions 2, 6, 8 with Jordan-Wigner matrices")
            + "), summed indices written out",
        )
    )
    out.conditions += _conv_rows(conv, dim)
    return out


def _pairs(word: tuple[tuple[str, ...], ...]) -> list[str]:
    from collections import Counter

    cnt = Counter(it[1] for it in word if it[0] == "i")
    return [k for k, n in cnt.items() if n == 2]


# ------------------------------------------------------------------------------------------ entry point


def _spin_sum(args: DiracAlgebraInput) -> Outcome:
    from . import spinors

    return spinors.spin_sum(need_conventions(args.signature, args.clifford))


def _fierz(args: DiracAlgebraInput) -> Outcome:
    from . import spinors

    conv = need_conventions(args.signature, args.clifford)
    if args.fierz_statistics is None:
        raise refuse_q(
            "convention_missing",
            "say whether the spinors commute (c-numbers) or anticommute (field operators): the Fierz identity "
            "differs by an overall sign, and there is no default",
            Status.PARSE_ERROR,
            code=InputCode.CONVENTION_MISSING,
            field="fierz_statistics",
            symbols=["fierz_statistics"],
            suggestions=["commuting", "anticommuting"],
        )
    return spinors.fierz(conv, args.fierz_statistics, args.structure)


def _tree_conv(args: DiracAlgebraInput) -> Convention:
    return need_conventions(args.signature, args.clifford)


def _amplitude_squared(args: DiracAlgebraInput) -> Outcome:
    from . import tree

    return tree.amplitude_squared(args, _tree_conv(args))


def _crossing(args: DiracAlgebraInput) -> Outcome:
    from . import tree

    return tree.crossing(args, _tree_conv(args))


def _ward(args: DiracAlgebraInput) -> Outcome:
    from . import tree

    return tree.ward_identity(args, _tree_conv(args))


def _loop(name: str) -> Any:
    def run(args: DiracAlgebraInput) -> Outcome:
        from . import loops

        out: Outcome = getattr(loops, name)(args)
        return out

    return run


def _module(module: str, name: str) -> Any:
    def run(args: DiracAlgebraInput) -> Outcome:
        import importlib

        mod = importlib.import_module(f"{__package__}.{module}")
        out: Outcome = getattr(mod, name)(args)
        return out

    return run


def _actions() -> dict[str, Any]:
    acts: dict[str, Any] = {
        "trace": _trace,
        "contract": _contract,
        "spin_sum": _spin_sum,
        "fierz": _fierz,
        "amplitude_squared": _amplitude_squared,
        "crossing": _crossing,
        "ward_identity": _ward,
        "feynman_parameters": _loop("feynman_parameters"),
        "loop_integral": _loop("loop_integral"),
        "passarino_veltman": _loop("passarino_veltman"),
        "three_point": _module("triangle", "three_point"),
        "four_point": _module("triangle", "four_point"),
        "triangle_reduction": _module("triangle", "triangle_reduction"),
        "qed_vertex": _module("vertex", "qed_vertex"),
        "equivalent": _module("equivalence", "equivalent"),
        "bilinear": _module("bilinear", "bilinear"),
        "bilinear_decompose": _module("bilinear", "bilinear_decompose"),
        "two_loop": _module("twoloop", "two_loop"),
        "counterterm": _module("counterterm", "counterterm"),
    }
    return acts


def dirac_algebra(request: DiracAlgebraInput) -> FieldToolReport:
    try:
        acts = _actions()
        if request.action not in acts:
            raise refuse_q("not_implemented", "this action is not available", Status.UNSUPPORTED)
        outcome = acts[request.action](request)
    except QftRefusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message, diagnostic=exc.diagnostic)
    except LimitError as exc:
        return FieldToolReport(status=Status.RESOURCE_LIMIT, message=str(exc))
    except MinervaMathError as exc:
        return FieldToolReport(status=Status.PARSE_ERROR, message=str(exc))
    failed = [c for c in outcome.checks if not c.passed]
    if failed:
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="A candidate was produced but an independent check did not pass, so nothing is shown.",
            checks=outcome.checks,
        )
    return FieldToolReport(
        status=Status.OK,
        message=outcome.message
        or "Computed by an exact route and checked by an independent numerical route.",
        rows=outcome.rows,
        checks=outcome.checks,
        conditions=outcome.conditions,
    )


def op_dirac_algebra(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = DiracAlgebraInput.model_validate(payload.get("input", payload))
    except ValidationError:
        return FieldToolReport(
            status=Status.PARSE_ERROR,
            message="The request does not match the dirac_algebra arguments (check the action and the field names).",
        ).model_dump(mode="json")
    return dirac_algebra(request).model_dump(mode="json")


__all__ = ["DiracAlgebraInput", "dirac_algebra", "op_dirac_algebra", "to_latex"]
