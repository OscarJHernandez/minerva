"""Oriented SI components in four closed geometries. Only algebra is checked, never a premise."""

import sympy as sp

from ..models import Status
from .context import Refused
from .models import EMComputation, EMItem, IntegralLawProblem, VectorResult

# Positive directions are radial out, right hand around +z, CCW seen from +z,
# and normal from side 1 to 2. Source signs ALWAYS use the positive convention.
LAWS = {
    "gauss": (
        "isolated_vacuum_point",
        "Gauss law for a static isolated point charge in vacuum",
        "outward radial",
        "Q",
        "C",
        "N/C",
    ),
    "ampere": (
        "infinite_vacuum_wire",
        "Ampère law for an isolated infinite straight steady line current in vacuum along +z",
        "azimuthal around +z by the right hand rule",
        "I",
        "A",
        "T",
    ),
    "faraday": (
        "fixed_uniform_disk",
        "Faraday law for a fixed circular loop with spatially uniform axial field rate along +z",
        "counterclockwise seen from +z",
        r"\dot B_z",
        "T/s",
        "V",
    ),
    "gauss_d": (
        "regular_interface",
        "Gauss law for D at a regular interface with finite one-sided fields, bounded volume charge and a free charge sheet",
        "normal from side 1 to side 2",
        r"\sigma_f",
        "C/m²",
        "C/m²",
    ),
}


def compute_law(p: IntegralLawProblem, result: VectorResult) -> None:
    geometry, premise, direction, source, source_unit, unit = LAWS[p.law]
    if p.geometry != geometry or (p.radius_m is None) != (p.law == "gauss_d"):
        raise Refused(
            Status.CONDITIONS_NOT_SATISFIED,
            "Law and geometry must agree. Give a radius only for a sphere or circle.",
            "missing_geometry",
        )
    r = sp.Rational(p.radius_m) if p.radius_m is not None else None
    if r is not None and r <= 0:
        raise Refused(
            Status.CONDITIONS_NOT_SATISFIED,
            "A positive radius is required away from the singular source or degenerate loop.",
            "singular_in_domain",
        )
    x = sp.Rational(p.source_si)
    sign = 1 if p.orientation == "positive" else -1
    t = sp.Symbol("t", real=True)
    eps, mu = sp.symbols("epsilon_0 mu_0", positive=True)
    # First route solves the integral balance. Second uses a potential, the
    # Biot-Savart kernel, an induced azimuthal field, or a shrinking box.
    if p.law == "gauss" and r is not None:
        measure = 2 * sp.pi * r**2 * sp.integrate(sp.sin(t), (t, 0, sp.pi))
        rhs = x / eps
        check = -sp.diff(x / (4 * sp.pi * eps * t), t).subs(t, r)
        label, method, verification = (
            "E_r",
            "Spherical symmetry makes the radial field constant over the sphere",
            "negative radial derivative of the Coulomb potential",
        )
    elif p.law == "ampere" and r is not None:
        measure = sp.integrate(r, (t, 0, 2 * sp.pi))
        rhs = mu * x
        # z = r tan(t) transforms r dz/(r²+z²)^(3/2) into cos(t) dt/r.
        check = mu * x * sp.integrate(sp.cos(t) / r, (t, -sp.pi / 2, sp.pi / 2)) / (4 * sp.pi)
        label, method, verification = (
            r"B_\phi",
            "Cylindrical symmetry makes the tangential field constant around the circle",
            "Biot-Savart line integral with z = r tan(t)",
        )
    elif p.law == "faraday" and r is not None:
        measure = sp.Integer(1)
        rhs = -sp.integrate(2 * sp.pi * t * x, (t, 0, r))
        check = sp.integrate(-r * x / 2 * r, (t, 0, 2 * sp.pi))
        label, method, verification = (
            r"\mathcal{E}",
            "Integrate the negative flux rate over concentric rings",
            "circulation of -∂A/∂t with A = cross(B, r) / 2",
        )
    else:
        measure = sp.Integer(1)
        rhs = x
        area = sp.Symbol("A", positive=True)
        d1, d2, rho, side = sp.symbols("D_1 D_2 rho S", real=True)
        balance = sp.limit(area * (d2 - d1) + side * t - x * area - rho * area * t, t, 0)
        check = sp.solve(balance, d2)[0] - d1
        if sp.simplify(balance - area * (d2 - d1 - check)) != 0:
            raise Refused(Status.NOT_VERIFIED, "Pillbox balance failed", "solver_disagreement")
        label, method, verification = (
            r"\hat n\cdot(\mathbf D_2-\mathbf D_1)",
            "Normal displacement jump with fixed side labels",
            "pillbox limit as the height tends to zero, side and bulk terms vanish",
        )
    value = sp.cancel(rhs / measure)
    if sp.simplify(value - check) != 0:
        raise Refused(Status.NOT_VERIFIED, "Independent routes disagree", "solver_disagreement")
    orientation = ("along " if sign == 1 else "opposite ") + direction
    given = source + "=" + sp.latex(x)
    if r is not None:
        given += r",\quad r=" + sp.latex(r)
    result.given = [premise]
    result.evidence = "conditional"
    result.em = EMComputation(
        kind="integral_law",
        units="SI",
        method=method,
        items=[
            EMItem(
                label="Signed source ("
                + source_unit
                + ")"
                + (" and radius (m)" if r is not None else ""),
                latex=given,
            ),
            EMItem(
                label="Balance in the positive convention",
                latex=sp.latex(measure) + r"\,(" + label + ")=" + sp.latex(rhs),
                note="Positive direction: " + direction,
            ),
            EMItem(
                label="Requested projection or circulation (" + unit + ")",
                latex=("-" if sign < 0 else "") + label + "=" + sp.latex(sign * value),
                note=orientation,
            ),
        ],
        checks=[
            "Exact agreement with " + verification + ". The physical premises remain conditional."
        ],
    )
    result.status = Status.OK
    result.message = "Conditional on " + premise + ". Result " + orientation + "."
