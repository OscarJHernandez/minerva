"""Total-J multiplets of a system of distinguishable spins (operation `spin_multiplets`).

Input: either the sites (each a direct sum of spin species, repeated `copies` times) or the weight multiplicities
N(m) of the total J_z. The proposal is n_J = N(J) - N(J + 1). The second route does not use N(m): it couples the
sites one at a time with the Clebsch-Gordan rule |j1 - j2|, ..., j1 + j2. A third number, the trace of J_z^2, is
taken from the single sites alone (the cross terms of different sites are traceless). Nothing is shown unless the
routes agree. Spins are handled as doubled integers (twice the value), so half-integers are exact.

The sites are distinguishable: restricting to symmetric or antisymmetric states of identical particles is not
done here and is refused.
"""

from __future__ import annotations

import re
import time
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field

from .field_report import FieldToolCheck, FieldToolReport, FieldToolRow
from .models import Status

MAX_TWICE_SPIN = 40  # spin 20
MAX_SITES = 100
MAX_TWICE_TOTAL = 400
MAX_STATES_DIGITS = 60
MAX_WEIGHTS = 401

_SPIN = re.compile(r"(\d{1,3})(?:/(2))?")


class SpinSpecies(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spin: str = Field(
        max_length=8, description="The spin j as an integer or a half: '0', '1/2', '1', '3/2'."
    )
    multiplicity: int = Field(
        default=1,
        ge=1,
        le=1000,
        description="How many independent copies of this spin one site's states contain (a site with one "
        "spin-1/2 doublet and two singlets: spin 1/2 once, spin 0 twice).",
    )


class SpinSite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spins: list[SpinSpecies] = Field(
        min_length=1,
        max_length=16,
        description="The states of ONE site as a direct sum of spins. A plain spin-1 particle is [{spin: '1'}].",
    )
    copies: int = Field(
        default=1,
        ge=1,
        le=MAX_SITES,
        description="Number of identical but distinguishable sites of this kind.",
    )


class WeightCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    m: str = Field(max_length=8, description="A value of the total J_z: '-1', '0', '3/2'.")
    count: int = Field(ge=0, description="N(m), the number of states with that value.")


class SpinMultipletsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sites: list[SpinSite] = Field(
        default_factory=list,
        max_length=20,
        description="The system, from the user's words ('4 spin-1/2 and 2 spin-1' is two entries). Give either "
        "`sites` or `weights`, never both; never invent a spin or a count.",
    )
    weights: list[WeightCount] = Field(
        default_factory=list,
        max_length=MAX_WEIGHTS,
        description="Instead of `sites`: the user's multiplicities N(m) of the total J_z.",
    )
    identical_particles: bool = Field(
        default=False,
        description="Set true only if the user asks for the symmetric or antisymmetric states of identical "
        "particles: this is not computed and the tool says so.",
    )


class _Refusal(Exception):
    def __init__(self, status: Status, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _twice(text: str, signed: bool = False) -> int:
    source = text.strip()
    sign = 1
    if signed and source[:1] in "+-":
        sign, source = (-1 if source[0] == "-" else 1), source[1:]
    found = _SPIN.fullmatch(source)
    if not found:
        raise _Refusal(Status.PARSE_ERROR, f"a spin is an integer or n/2 (got {text[:12]!r})")
    value = int(found.group(1)) * (1 if found.group(2) else 2)
    if value > MAX_TWICE_TOTAL:
        raise _Refusal(Status.RESOURCE_LIMIT, f"the spin {text[:12]} is too large")
    return sign * value


def _label(twice: int) -> str:
    return str(Fraction(twice, 2))


def _content(sites: list[SpinSite]) -> list[tuple[dict[int, int], int]]:
    out: list[tuple[dict[int, int], int]] = []
    total_sites = 0
    total_twice = 0
    for site in sites:
        content: dict[int, int] = {}
        for species in site.spins:
            tj = _twice(species.spin)
            if tj > MAX_TWICE_SPIN:
                raise _Refusal(
                    Status.RESOURCE_LIMIT, f"a site spin may be at most {MAX_TWICE_SPIN // 2}"
                )
            content[tj] = content.get(tj, 0) + species.multiplicity
        out.append((content, site.copies))
        total_sites += site.copies
        total_twice += site.copies * max(content)
    if total_sites > MAX_SITES or total_twice > MAX_TWICE_TOTAL:
        raise _Refusal(
            Status.RESOURCE_LIMIT,
            f"at most {MAX_SITES} sites and a largest total spin of {MAX_TWICE_TOTAL // 2}",
        )
    return out


def weight_counts(content: list[tuple[dict[int, int], int]]) -> dict[int, int]:
    """N(2m) of the product, by multiplying the single-site J_z generating functions."""
    total = {0: 1}
    for site, copies in content:
        single: dict[int, int] = {}
        for tj, mult in site.items():
            for tm in range(-tj, tj + 1, 2):
                single[tm] = single.get(tm, 0) + mult
        for _ in range(copies):
            nxt: dict[int, int] = {}
            for a, na in total.items():
                for b, nb in single.items():
                    nxt[a + b] = nxt.get(a + b, 0) + na * nb
            total = nxt
    return total


def differences(weights: dict[int, int]) -> dict[int, int]:
    """n_J (keyed by 2J) as N(J) - N(J + 1)."""
    out = {}
    for tm, count in weights.items():
        if tm >= 0:
            n = count - weights.get(tm + 2, 0)
            if n:
                out[tm] = n
    return out


def coupled(content: list[tuple[dict[int, int], int]]) -> dict[int, int]:
    """The same n_J by repeated Clebsch-Gordan coupling; J_z is never counted."""
    total: dict[int, int] = {}
    started = False
    for site, copies in content:
        for _ in range(copies):
            if not started:
                total, started = dict(site), True
                continue
            nxt: dict[int, int] = {}
            for tj1, n1 in total.items():
                for tj2, n2 in site.items():
                    for tj in range(abs(tj1 - tj2), tj1 + tj2 + 1, 2):
                        nxt[tj] = nxt.get(tj, 0) + n1 * n2
            total = nxt
    return total


def _site_trace(content: list[tuple[dict[int, int], int]]) -> tuple[int, Fraction]:
    """Dimension D and Tr(J_z^2) = D * sum over sites of the single-site mean of m^2."""
    dimension = 1
    mean = Fraction(0)
    for site, copies in content:
        d = sum(mult * (tj + 1) for tj, mult in site.items())
        squares = sum(
            (mult * Fraction(tj * (tj + 2) * (tj + 1), 12) for tj, mult in site.items()),
            Fraction(0),
        )  # sum of m^2 over a spin-j multiplet is j(j+1)(2j+1)/3
        dimension *= d**copies
        mean += copies * squares / d
    return dimension, dimension * mean


def _from_multiplets(n: dict[int, int]) -> tuple[int, Fraction]:
    dimension = sum((tj + 1) * count for tj, count in n.items())
    squares = sum(
        (count * Fraction(tj * (tj + 2) * (tj + 1), 12) for tj, count in n.items()), Fraction(0)
    )
    return dimension, squares


def _number(value: int) -> str:
    text = str(value)
    if len(text) > MAX_STATES_DIGITS:
        raise _Refusal(Status.RESOURCE_LIMIT, "the counts are too large to show")
    return text


def _given_weights(entries: list[WeightCount]) -> dict[int, int]:
    weights: dict[int, int] = {}
    for entry in entries:
        tm = _twice(entry.m, signed=True)
        if tm in weights:
            raise _Refusal(Status.PARSE_ERROR, f"N({entry.m}) is given twice")
        _number(entry.count)
        weights[tm] = entry.count
    for tm, count in list(weights.items()):
        if weights.setdefault(-tm, count) != count:
            raise _Refusal(
                Status.PARSE_ERROR,
                f"N(m) must equal N(-m): the counts at m = {_label(abs(tm))} and -{_label(abs(tm))} differ",
            )
    for parity in (0, 1):
        ms = [tm for tm in weights if tm % 2 == parity and tm >= 0 and weights[tm]]
        for tm in range(parity, max(ms, default=-2) + 1, 2):
            if tm not in weights:
                raise _Refusal(
                    Status.PARSE_ERROR, f"N({_label(tm)}) is missing: give every value of m"
                )
            if weights.get(tm + 2, 0) > weights[tm]:
                raise _Refusal(
                    Status.PARSE_ERROR,
                    f"N({_label(tm + 2)}) exceeds N({_label(tm)}): these are not the weights of any set of multiplets",
                )
    if not any(weights.values()):
        raise _Refusal(Status.PARSE_ERROR, "every count is zero")
    return weights


def spin_multiplets(args: SpinMultipletsInput) -> FieldToolReport:
    started = time.monotonic()
    try:
        report = _run(args)
    except _Refusal as exc:
        return FieldToolReport(status=exc.status, message=exc.message)
    report.duration_ms = int((time.monotonic() - started) * 1000)
    return report


def _run(args: SpinMultipletsInput) -> FieldToolReport:
    if args.identical_particles:
        raise _Refusal(
            Status.UNSUPPORTED,
            "Only distinguishable sites are counted: the symmetric or antisymmetric states of identical particles "
            "are out of scope here. Say so; do not derive them by hand as if this tool had checked them.",
        )
    if bool(args.sites) == bool(args.weights):
        raise _Refusal(
            Status.PARSE_ERROR, "give the system as `sites` or as `weights`, exactly one of the two"
        )
    if args.sites:
        content = _content(args.sites)
        weights = weight_counts(content)
    else:
        content = []
        weights = _given_weights(args.weights)
    n = differences(weights)
    states = sum(weights.values())
    dim_n, squares_n = _from_multiplets(n)
    squares_w = sum((Fraction(tm * tm, 4) * c for tm, c in weights.items()), Fraction(0))
    checks = [
        FieldToolCheck(
            name="sum of (2J+1) n_J equals the number of states", passed=dim_n == states
        ),
        FieldToolCheck(
            name="trace of J_z^2 from the multiplets equals the sum of m^2 N(m)",
            passed=squares_n == squares_w,
        ),
    ]
    if content:
        dimension, trace = _site_trace(content)
        checks += [
            FieldToolCheck(
                name="repeated Clebsch-Gordan coupling gives the same n_J",
                passed=coupled(content) == n,
            ),
            FieldToolCheck(
                name="number of states equals the product of the site dimensions",
                passed=dimension == states,
            ),
            FieldToolCheck(
                name="sum of m^2 equals the value from the single sites", passed=trace == squares_w
            ),
        ]
    else:
        rebuilt = {
            tm: sum(c for tj, c in n.items() if tj >= abs(tm) and (tj - tm) % 2 == 0)
            for tm in weights
        }
        checks.append(
            FieldToolCheck(
                name="the multiplets reproduce every given N(m)", passed=rebuilt == weights
            )
        )
    if not all(c.passed for c in checks):
        return FieldToolReport(
            status=Status.NOT_VERIFIED,
            message="An independent check disagreed, so nothing is shown: "
            + "; ".join(c.name for c in checks if not c.passed),
            checks=list(checks),
        )
    order = sorted(n, reverse=True)
    rows = [
        FieldToolRow(
            label="Multiplets",
            latex=", ".join(f"n_{{{_label(tj)}}} = {_number(n[tj])}" for tj in order),
            condition="n_J multiplets of total spin J",
        )
    ]
    for tj in order[:60]:
        j, above = _label(tj), _label(tj + 2)
        rows.append(
            FieldToolRow(
                label=f"J = {j}",
                latex=f"n_{{{j}}} = N({j}) - N({above}) = {_number(weights[tj])} - "
                f"{_number(weights.get(tj + 2, 0))} = {_number(n[tj])}",
            )
        )
    rows.append(
        FieldToolRow(
            label="Dimension bookkeeping",
            latex="\\sum_J (2J+1)\\,n_J = "
            + " + ".join(f"{tj + 1} \\cdot {_number(n[tj])}" for tj in order[:60])
            + (" + \\dots" if len(order) > 60 else "")
            + f" = {_number(states)}",
        )
    )
    conditions = [
        "The sites are distinguishable (full tensor product); no exchange symmetry is imposed."
    ]
    if len(order) > 60:
        conditions.append("Only the 60 largest J have their own row; the Multiplets row lists all.")
    return FieldToolReport(
        status=Status.OK,
        message="Total-spin multiplets, counted exactly",
        rows=rows,
        checks=list(checks),
        conditions=conditions,
    )
