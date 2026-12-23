"""What the engine established for a tool result, read from the result itself.

One place turns the many verification shapes of the engine (`Verification`, quadrature, series checks,
...) into a single `Evidence` record. It only reads fields the engine already computed; it never decides
anything. A result that was not verified has `accepted=False` whatever the card holds.
"""

from __future__ import annotations

from typing import Any

from .events import CheckKind, Evidence, EvidenceReason

# The kind of check a tool's result rests on, when it carries no more specific sign.
_CHECK_BY_TOOL: dict[str, CheckKind] = {
    "simplify": "numeric",
    "check_identity": "numeric",  # sampled points and targeted probes; a symbolic zero is reported as such
    "check_equation_step": "numeric",  # only an exact route decides; see `evidence_for` (symbolic_zero)
    "check_inequality": "numeric",  # a witness or a dense sample; a symbolic proof of the sign is `symbolic_zero`
    "differentiate": "numeric",
    "time_derivative": "numeric",  # central difference of the input along random polynomial motions
    "integrate": "numeric",
    "series": "series_checks",
    "matrix_calculus": "numeric",
    "sums": "numeric",  # explicit instances at several sizes, never a proof for every n
    "expectation": "numeric",  # explicit finite joint distributions
    "statistical_model": "numeric",  # quadrature / direct log-likelihood / prior x likelihood
    "hypothesis_test": "numeric",  # finite statistic and independent reference under explicit premises
    "random_variable_transform": "numeric",  # candidate density compared with quadrature of the input density
    "optimisation": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "information_theory": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "bayesian_computation": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "time_series": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "causal_inference": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "ranking": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "classifier": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "tree_ensemble": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "neural_network": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "transformer": "numeric",  # exact rationals confirmed by an independent numerical or brute-force route
    "linear_algebra": "symbolic_zero",  # exact reconstruction (a symbolic zero) plus an independent mpmath route
    "logistic_regression": "numeric",  # exact Bernoulli forms confirmed by stable numerical finite differences
    "linear_gaussian": "numeric",  # exact entries confirmed by an independent numerical factorization
    "pde": "numeric",  # off-source residuals, flux, mass, boundary conditions, quadrature projections, ODE legs
    "green_function": "numeric",  # quadrature of u = int G f ds against L u = f, jump and symmetry checks
    "multivariate_normal": "numeric",  # SciPy quadrature of the printed result; never a symbolic zero
    "complex_plane": "numeric",  # a value: two routes (quadrature, residues checked by small-circle integrals); a picture or a contour alone: nothing checked (see `_sampled`)
    "quantum_perturbation": "numeric",  # numerical diagonalisation or integration of the full problem
    "nuclear_forces": "numeric",  # closed forms vs loop integrals of the derived diagrams, Hankel transforms, explicit states; spin_isospin is exact matrix algebra (symbolic_zero set by run_nuclear_forces)
    "dirac_algebra": "numeric",  # explicit matrices, spinors, amplitudes and quadrature confirm an exact proposal; never a symbolic zero
    "wkb": "numeric",  # quadrature, finite-difference spectrum and transfer matrix; only the wavefunction residual is a symbolic zero
    "plot": "none",  # samples of a curve; nothing is checked and nothing is a result a claim can be linked to
    "hamiltonian_mechanics": "numeric",  # a second numerical route per action; canonical maps and conservation also report an exact bracket / symbolic zero (see run_hamiltonian_mechanics)
    "quantum_operators": "numeric",  # a second route per action; exact ones also report a symbolic zero (see run_quantum_operators)
    "convert_units": "numeric",  # two routes agree at 60 digits; the factors are exact
    "check_formula": "numeric",  # a dimensional check plus verified numerical limits; never a proof
    "four_vectors": "symbolic_zero",  # exact algebra; the decay root solve is the numeric second route
    "spacetime_kinematics": "symbolic_zero",  # checked inverse, interval and simultaneous intersections
    "evaluate_numeric": "numeric",  # exact arithmetic confirmed by an independent mpmath / NumPy computation
    "spin_multiplets": "numeric",  # weight-count differences against repeated Clebsch-Gordan coupling and a trace identity
    "finite_probability": "numeric",  # exact fractions recomputed by a second route (odds form, recursion, enumeration)
    "solve_conditions": "numeric",  # every solution substituted back; completeness stated separately
    "lie_algebra": "numeric",  # Freudenthal weight multisets and the Weyl character formula, independent of the Klimyk proposer
    "group_theory": "numeric",  # exhaustive computation over every element, each claim recomputed by a second route (SymPy permutations, brute-force orbit counts); no symbolic zero
    "galois_group": "numeric",  # resolvents at two precisions, discriminant criterion and a second algorithm; no symbolic zero
    "minimal_polynomial": "numeric",  # 60- and 120-digit evaluation of the number, irreducibility by a second route; no symbolic zero
    "integral_transform": "numeric",  # the defining integral by quadrature at sampled points; with a candidate, only the user's result is checked; no symbolic zero
    "curve_motion": "numeric",  # a time rests on two legs that share no route (quadrature, integrated equation of motion); a formulation and an arc length are checked against the original input
    "limit": "numeric",  # the original expression at points approaching the target at two precisions; partial sums for a Riemann sum; no symbolic zero
    "solve_polynomial": "symbolic_zero",
    "analyze_lagrangian": "numeric",
    "effective_potential": "numeric",  # two numerical legs on the full geodesic equations; a symbolic leg is reported apart
    "solve_recurrence": "numeric",  # the recurrence iterated at sampled parameters; a symbolic zero is reported apart
    "routh_reduce": "numeric",  # Euler-Lagrange residual of R on motions of L; a symbolic zero is reported apart
    "expand_motion": "series_checks",
    "perturbation_solve": "numeric",
    "perturbation_series": "numeric",  # Cauchy integrals of the original equation, residual decay at 60 digits
    "check_trajectory": "numeric",  # residuals and energy against central differences of L or H, actions by two quadratures
    "search_invariants": "numeric",
    "find_conserved_quantities": "numeric",  # each constant: symbolic zero and numeric points on the flow
    "integrate_motion": "numeric",
    "ode_analyze": "numeric",  # the solved form is confirmed at sample points; the classes are not formulas
    "ode_solve_symbolic": "numeric",  # substituted back with numerical derivatives; a symbolic zero is separate
    "ode_solve_numerical": "numeric",  # independent integrator, refinement, defect, first integral
    "find_identities": "numeric",
    "distribution": "numeric",  # test-function pairings agree; conditions are established exactly
    "creative_telescoping": "symbolic_zero",  # the certificate is an exact identity; a value adds quadrature
    "vector_calculus": "numeric",
    "electromagnetism": "numeric",  # steps checked by comparing whole expressions; models are evidence only  # independent Cartesian finite differences; never a proof
    "approximation": "numeric",  # series coefficients, residual decay, quadrature or a second implementation; errors are sampled
    "variation": "numeric",  # finite differences of the action agree with the claimed variation
    "statistical_mechanics": "numeric",  # independent enumeration / quadrature; a symbolic zero is reported as such
    "geometry": "numeric",  # closed-form and independent checks; a symbolic proof is reported as such
    "substitute": "numeric",  # the replaced form reproduces the original (a congruence check, sampled)
    "rewrite_part": "numeric",  # the whole expression before and after, sampled
    "isolate_variable": "numeric",  # each solution substituted back, plus a separate completeness check
    "tensor_canonicalize": "structural",
    "dimensional_analysis": "dimensional",
    "check_units": "dimensional",
    "search_handbook": "lookup",
    "get_entry": "lookup",
    "load_tools": "lookup",  # not a result: a request for more tools
    "classic_problem": "lookup",  # a record of the collection: retrieved, never computed or verified here
}
_LOOKUPS = {"search_handbook", "get_entry", "load_tools", "classic_problem"}
# a picture of samples: never verified, never a result a claim or a later call can rest on
_SAMPLED = {"plot"}


def _sampled(tool: str, data: dict[str, Any]) -> bool:
    """A plot, and a complex-plane picture or contour with no integral or residue asked for."""
    return tool in _SAMPLED or (
        tool == "complex_plane" and data.get("action") in ("picture", "contour")
    )


_NESTED = ("report", "result")  # cards that wrap the engine result
_REASONS: dict[str, EvidenceReason] = {
    "unchanged": "unchanged",
    "not_verified": "not_verified",
    "conditions_not_satisfied": "conditions_not_satisfied",
    "unsupported": "unsupported",
    "parse_error": "parse_error",
    "resource_limit": "resource_limit",
    "internal_error": "internal_error",
    "no_results": "no_results",
    "error": "error",
}


def _inner(data: dict[str, Any]) -> dict[str, Any]:
    for key in _NESTED:
        inner = data.get(key)
        if isinstance(inner, dict):
            return inner
    return data


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _first_int(source: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = source.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def measured_verify_ms(card_data: dict[str, Any]) -> int | None:
    """The verification time the engine itself measured (`diagnostics.verify_ms` of a transformation
    step), or None when this result's operation reports none. Never derived from another duration.

    Read from the card for the trace event only: it is not part of the stored `Evidence` record (a stored
    trace and the context rebuilt from it stay exactly as before)."""
    for source in (_inner(card_data), card_data):
        diagnostics = source.get("diagnostics")
        if isinstance(diagnostics, dict) and diagnostics.get("verification_outcome") != "not_run":
            value = _first_int(diagnostics, "verify_ms")
            if value is not None:
                return value
    return None


def _certified_point(data: dict[str, Any]) -> bool:
    witness = _dict(data.get("counterexample"))
    certified = _dict(witness.get("certified"))
    return certified.get("status") == "certified" and certified.get("scope") == "point"


def evidence_for(tool: str, status: str, card_data: dict[str, Any]) -> Evidence:
    """The evidence record of one tool result; `status` is the tool's own status."""
    data = _inner(card_data)
    verification = _dict(data.get("verification")) or _dict(
        _dict(data.get("first")).get("verification")
    )
    quadrature = _dict(data.get("quadrature"))
    if tool == "creative_telescoping":
        # the certificate is proved exactly; a value, if any, rests on quadrature of the original
        verification = _dict(data.get("certificate_check"))
        values = _dict(data.get("value_verification"))
        if values:
            quadrature = {
                "points_checked": values.get("quadrature_points_checked"),
                "points_agreed": values.get("quadrature_points_agreed"),
            }
    lookup = tool in _LOOKUPS

    if status == "ok":
        reason: EvidenceReason = (
            "lookup" if lookup else "sampled" if _sampled(tool, data) else "verified"
        )
    else:
        reason = _REASONS.get(status, "error")

    check: CheckKind = "none" if _sampled(tool, data) else _CHECK_BY_TOOL.get(tool, "none")
    if status != "ok" and not lookup:
        check = "none" if status in ("unchanged", "unsupported", "parse_error", "error") else check
    symbolic_zero = verification.get("symbolic_zero")
    symbolic = symbolic_zero if isinstance(symbolic_zero, bool) else None
    if symbolic and not lookup:
        check = "symbolic_zero"
    elif (
        tool == "check_equation_step"
        and status == "ok"
        and data.get("verdict") in ("equivalent", "forward_only", "backward_only", "neither")
    ):
        check = "symbolic_zero"  # exact solution sets (irreducible factors, exact real-root isolation), never sampling
    elif tool == "check_inequality" and status == "ok" and data.get("verdict") == "proved":
        check = "symbolic_zero"  # a proof by a named symbolic method (exact roots, a sum of squares, ...)
    elif (
        tool in ("check_identity", "check_inequality")
        and status == "ok"
        and data.get("verdict") in ("holds_on_all", "fails_on_assignment")
    ):
        check = "symbolic_zero"  # exact substitution of every listed value (finite_domains), never sampling
    elif (
        tool in ("check_identity", "check_inequality")
        and status == "ok"
        and _certified_point(data)
        and check != "symbolic_zero"
    ):
        # A certified enclosure at the witness point (`certified.py`): stronger than a sampled check, scoped to the
        # point, and never `symbolic_zero`: the verdict itself is unchanged.
        check = "certified_enclosure"
    elif tool == "integrate" and data.get("definite") is True:
        check = "quadrature"
    if tool == "lda_collapsed" and status == "ok":
        check = "symbolic_zero"  # exact rational equality against independent Dirichlet integrals
    if tool == "markov_chain" and status == "ok":
        numeric_only = any(
            isinstance(c, str) and c.startswith("Numerical only") for c in data.get("checks", [])
        )
        check = "numeric" if numeric_only else "symbolic_zero"  # exact substitution unless exp(Qt)
    if tool == "poisson_counts" and status == "ok":
        check = "symbolic_zero"  # exact PGF and coefficient identities under the printed premises
    if tool == "creative_telescoping" and status == "ok":
        check = "quadrature" if data.get("outcome") == "evaluated" else "symbolic_zero"

    source = quadrature or verification
    checked = _first_int(
        source, "points_checked", "numeric_points_checked", "instances_checked", "models_checked"
    )
    agreed = _first_int(
        source, "points_agreed", "numeric_points_agreed", "instances_agreed", "models_agreed"
    )
    checks = [c for c in data.get("checks", []) if isinstance(c, dict)]
    if checks and checked is None and any("points_checked" in c for c in checks):
        # a statistical model: several independent checks
        checked = sum(c.get("points_checked", 0) for c in checks)
        agreed = sum(c.get("points_agreed", 0) for c in checks)

    restrictions = data.get("restrictions_latex")
    complete = data.get("restrictions_complete")
    return Evidence(
        check=check,
        accepted=status == "ok" and not _sampled(tool, data),
        reason=reason,
        points_checked=checked,
        points_agreed=agreed,
        symbolic_zero=symbolic,
        restrictions=len(restrictions) if isinstance(restrictions, list) else 0,
        restrictions_complete=complete if isinstance(complete, bool) else None,
    )
