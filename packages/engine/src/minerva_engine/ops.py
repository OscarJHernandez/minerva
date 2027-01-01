"""Operations that run *inside* the sandbox child process.

Each operation takes and returns plain JSON-compatible dicts so it can cross the process
boundary. `service.Engine` is the typed entry point; call these directly only in tests.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

import sympy as sp
from pydantic import ValidationError

from .build import MAX_NUMERIC_RANGE, NotationLog, RangedDenominator
from .claim_evidence import ClaimEvidence, SeriesEvidence
from .claims import check_claims, split_equation
from .distributions.guard import DISTRIBUTION_REFUSAL, contains_distribution
from .errors import LimitError, MinervaMathError, ParseError, UnsupportedInput, diagnostic_of
from .features import expression_features
from .indexed.guard import SUMS_REFUSAL, contains_indexed
from .latexparse import parse_latex
from .latexprint import to_latex
from .models import (
    Applicability,
    ExpressionInput,
    ExpressionInspection,
    FormulaReading,
    IdentitiesResult,
    Limits,
    Rule,
    RuleApplication,
    SimplifyResult,
    Status,
    TensorInput,
    TensorResult,
    UnmetCondition,
    Verification,
)
from .notation.models import InputReading, Normalization
from .operation_evidence import OperationEvidence
from .point_evidence import PointEvidence
from .restrictions import domain_restrictions
from .tensor import canonicalize
from .textparse import parse_text
from .verify import verify_equal

_REST = "__minerva_rest__"


def parse_expression(
    data: ExpressionInput,
    limits: Limits,
    denominators: list[sp.Expr] | None = None,
    noncommutative: Iterable[str] = (),
    functions: dict[str, tuple[str, ...]] | None = None,
    strict_calls: bool = False,
    *,
    allow_distributions: bool = False,
    notation: NotationLog | None = None,
    allow_noncommutative: bool = False,
    allow_sums: bool = False,
    random_variables: Iterable[str] = (),
    normalizations: list[Normalization] | None = None,
    special_functions: bool | frozenset[str] = False,
    max_numeric_range: int = MAX_NUMERIC_RANGE,
    allow_infinite_sums: bool = False,
    allow_piecewise: bool = False,
    ranged_denominators: list[RangedDenominator] | None = None,
) -> sp.Expr:
    """Read the input with the parser of its format. A real or imaginary part is written out and checked by the
    parser (`complex_parts.resolve`); pass `normalizations` to report that change on the result."""
    if len(data.input) > limits.max_input_chars:
        raise LimitError("input is too long")
    if data.format == "latex":
        expr = parse_latex(
            data.input,
            data.assumptions,
            limits,
            denominators,
            noncommutative,
            functions,
            strict_calls,
            notation,
            allow_noncommutative=allow_noncommutative,
            allow_sums=allow_sums,
            random_variables=random_variables,
            normalizations=normalizations,
            special_functions=special_functions,
            max_numeric_range=max_numeric_range,
            allow_infinite_sums=allow_infinite_sums,
            allow_piecewise=allow_piecewise,
            ranged_denominators=ranged_denominators,
        )
    else:
        expr = parse_text(
            data.input,
            data.assumptions,
            limits,
            denominators,
            noncommutative,
            functions,
            strict_calls,
            notation,
            allow_noncommutative=allow_noncommutative,
            allow_sums=allow_sums,
            random_variables=random_variables,
            normalizations=normalizations,
            special_functions=special_functions,
            max_numeric_range=max_numeric_range,
            allow_infinite_sums=allow_infinite_sums,
            allow_piecewise=allow_piecewise,
            ranged_denominators=ranged_denominators,
        )
    if not allow_sums and contains_indexed(expr):
        raise UnsupportedInput(SUMS_REFUSAL)  # the parsers refuse them already: belt and braces
    if not allow_distributions and contains_distribution(expr):
        # Pointwise sampling cannot tell distributions apart (a delta is 0 at every sample point),
        # so every other operation refuses them rather than "verify" a wrong identity.
        raise UnsupportedInput(DISTRIBUTION_REFUSAL)
    return expr


def _failure(exc: MinervaMathError) -> tuple[Status, str]:
    if isinstance(exc, LimitError):
        return Status.RESOURCE_LIMIT, str(exc)
    if isinstance(exc, UnsupportedInput):
        return Status.UNSUPPORTED, str(exc)
    return Status.PARSE_ERROR, str(exc)


def op_inspect(payload: dict[str, Any]) -> dict[str, Any]:
    data = ExpressionInput.model_validate(payload["expression"])
    limits = Limits(**payload["limits"])
    denominators: list[sp.Expr] = []
    try:
        expr = parse_expression(data, limits, denominators)
    except MinervaMathError as exc:
        status, message = _failure(exc)
        return ExpressionInspection(status=status, message=message).model_dump(mode="json")
    latex = to_latex(expr)
    result = ExpressionInspection(status=Status.OK, read_as=latex)
    target = payload.get("target")
    if target is not None:
        candidate = (
            data.input if target == data.format else latex if target == "latex" else str(expr)
        )
        recorded: list[sp.Expr] = []
        try:
            alternate = parse_expression(
                ExpressionInput(input=candidate, format=target, assumptions=data.assumptions),
                limits,
                recorded,
            )
            if alternate == expr and set(recorded) == set(denominators):
                result.converted = candidate
        except (MinervaMathError, ValidationError):
            pass
        if result.converted is None:
            result.message = "This expression cannot be safely converted. Keep its original syntax."
    return result.model_dump(mode="json")


def _restriction_note(restrictions: list[str], complete: bool) -> str:
    if not complete:
        return (
            " Where the result is valid could not be determined; do not assume it holds at poles."
        )
    if restrictions:
        return " The result is valid only where " + ", ".join(restrictions) + "."
    return ""


# --- simplify ---------------------------------------------------------------------------
def op_simplify(payload: dict[str, Any]) -> dict[str, Any]:
    limits = Limits(**payload["limits"])
    data = ExpressionInput(**payload["expression"])
    denominators: list[sp.Expr] = []
    changes: list[Normalization] = []
    try:
        expr = parse_expression(data, limits, denominators, normalizations=changes)
    except MinervaMathError as exc:
        status, message = _failure(exc)
        return SimplifyResult(
            status=status, message=message, diagnostic=diagnostic_of(exc)
        ).model_dump(mode="json")

    input_latex = to_latex(expr)
    reading = InputReading(format=data.format, normalizations=changes) if changes else None
    result = sp.simplify(expr)
    restrictions, complete = domain_restrictions(expr, result, denominators)
    note = _restriction_note(restrictions, complete)
    if result == expr:
        return SimplifyResult(
            reading=reading,
            status=Status.UNCHANGED,
            input_latex=input_latex,
            result_latex=input_latex,
            result_text=str(expr),
            restrictions_latex=restrictions,
            restrictions_complete=complete,
            message=(
                "No simpler form was found. The expression is returned unchanged"
                + (
                    " (as read: its real and imaginary parts were written out, see the input line)."
                    if changes
                    else "."
                )
                + note
            ),
        ).model_dump(mode="json")

    verification = verify_equal(expr, result)
    if not verification.passed:
        return SimplifyResult(
            reading=reading,
            status=Status.NOT_VERIFIED,
            input_latex=input_latex,
            verification=verification,
            message=(
                "A different form was produced but it could not be verified, "
                "so it is not shown. " + verification.note
            ),
        ).model_dump(mode="json")

    return SimplifyResult(
        reading=reading,
        status=Status.OK,
        input_latex=input_latex,
        result_latex=to_latex(result),
        result_text=str(result),
        verification=verification,
        restrictions_latex=restrictions,
        restrictions_complete=complete,
        message=(
            "Simplified with SymPy and verified"
            + (
                " (symbolic zero and numeric check)."
                if verification.symbolic_zero
                else " numerically."
            )
            + note
        ),
    ).model_dump(mode="json")


# --- solve ----------------------------------------------------------------------------
def op_solve(payload: dict[str, Any]) -> dict[str, Any]:
    from .solve import solve_polynomial

    limits = Limits(**payload["limits"])
    report = solve_polynomial(
        str(payload["equation"]),
        payload.get("variable"),
        payload.get("assumptions", {}),
        limits,
    )
    return report.model_dump(mode="json")


# --- algebraic numbers ------------------------------------------------------------------
def op_algebraic(payload: dict[str, Any]) -> dict[str, Any]:
    from .algebraic import minimal_polynomial_of, product_of

    limits = Limits(**payload["limits"])
    variable = str(payload.get("variable") or "x")
    if payload["action"] == "product":
        report = product_of([str(r) for r in payload.get("roots", [])], variable, limits)
    else:
        report = minimal_polynomial_of(str(payload.get("expression", "")), variable, limits)
    return report.model_dump(mode="json")


# --- Galois groups ------------------------------------------------------------------------
def op_galois(payload: dict[str, Any]) -> dict[str, Any]:
    from .galois import galois_group_of

    report = galois_group_of(
        str(payload.get("polynomial", "")),
        payload.get("variable"),
        payload.get("permutation"),
        Limits(**payload["limits"]),
        str(payload.get("view") or "group"),
    )
    return report.model_dump(mode="json")


# --- finite groups ------------------------------------------------------------------------
def op_groups(payload: dict[str, Any]) -> dict[str, Any]:
    from .groups import groups_of

    report = groups_of(payload.get("args", {}), Limits(**payload["limits"]))
    return report.model_dump(mode="json")


# --- Lie algebra irreps ---------------------------------------------------------------------
def op_lie_algebra(payload: dict[str, Any]) -> dict[str, Any]:
    from .lie import LieAlgebraInput, lie_algebra

    return lie_algebra(LieAlgebraInput(**payload["input"])).model_dump(mode="json")


# --- spin multiplets, finite probability, simultaneous conditions ---------------------------
def op_spin_multiplets(payload: dict[str, Any]) -> dict[str, Any]:
    from .spin_multiplets import SpinMultipletsInput, spin_multiplets

    return spin_multiplets(SpinMultipletsInput(**payload["input"])).model_dump(mode="json")


def op_finite_probability(payload: dict[str, Any]) -> dict[str, Any]:
    from .finite_probability import FiniteProbabilityInput, finite_probability

    return finite_probability(FiniteProbabilityInput(**payload["input"])).model_dump(mode="json")


def op_solve_conditions(payload: dict[str, Any]) -> dict[str, Any]:
    from .solve_conditions import SolveConditionsInput, solve_conditions

    return solve_conditions(SolveConditionsInput(**payload["input"])).model_dump(mode="json")


# --- integral transforms -----------------------------------------------------------------
def op_integral_transform(payload: dict[str, Any]) -> dict[str, Any]:
    from .integral_transform import IntegralTransformInput
    from .integral_transform import integral_transform as run

    return run(IntegralTransformInput(**payload["input"]), Limits(**payload["limits"])).model_dump(
        mode="json"
    )


# --- limits ------------------------------------------------------------------------------
def op_limit(payload: dict[str, Any]) -> dict[str, Any]:
    from .limit import LimitInput
    from .limit import limit as run

    return run(LimitInput(**payload["input"]), Limits(**payload["limits"])).model_dump(mode="json")


# --- motion along a curve ----------------------------------------------------------------
def op_curve_motion(payload: dict[str, Any]) -> dict[str, Any]:
    from .curve_motion import CurveMotionInput, curve_motion

    return curve_motion(
        CurveMotionInput(**payload["input"]), Limits(**payload["limits"])
    ).model_dump(mode="json")


# --- differentiate ---------------------------------------------------------------------
def op_differentiate(payload: dict[str, Any]) -> dict[str, Any]:
    from .differentiate import DiffVariable, differentiate

    result = differentiate(
        ExpressionInput(**payload["expression"]),
        [DiffVariable(**v) for v in payload["variables"]],
        Limits(**payload["limits"]),
    )
    return result.model_dump(mode="json")


def op_time_derivative(payload: dict[str, Any]) -> dict[str, Any]:
    from .time_derivative import time_derivative

    result = time_derivative(
        ExpressionInput(**payload["expression"]),
        [str(c) for c in payload["coordinates"]],
        str(payload.get("time", "t")),
        payload.get("lagrangian"),
        Limits(**payload["limits"]),
        payload.get("definitions") or None,
    )
    return result.model_dump(mode="json")


# --- series ----------------------------------------------------------------------------
def op_series(payload: dict[str, Any]) -> dict[str, Any]:
    from .series import series

    result = series(
        ExpressionInput(**payload["expression"]),
        str(payload["variable"]),
        str(payload.get("point", "0")),
        int(payload["order"]),
        Limits(**payload["limits"]),
    )
    return result.model_dump(mode="json")


def op_geometry(payload: dict[str, Any]) -> dict[str, Any]:
    from .geometry import MAX_DIMENSION, GeometryInput, geometry

    result = geometry(
        GeometryInput(**payload["input"]),
        Limits(**payload["limits"]),
        max_dimension=int(payload.get("max_dimension", MAX_DIMENSION)),
    )
    return result.model_dump(mode="json")


# --- integrate -------------------------------------------------------------------------
def op_variation(payload: dict[str, Any]) -> dict[str, Any]:
    from .variational import VariationInput, variation

    result = variation(VariationInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_matrix_calculus(payload: dict[str, Any]) -> dict[str, Any]:
    from .matrix import MatrixCalculusInput, matrix_calculus

    result = matrix_calculus(MatrixCalculusInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_vector_calculus(payload: dict[str, Any]) -> dict[str, Any]:
    from .vector import VectorInput, vector_calculus

    result = vector_calculus(VectorInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_distribution(payload: dict[str, Any]) -> dict[str, Any]:
    from .distributions.models import DistributionInput
    from .distributions.operation import distribution

    result = distribution(DistributionInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_ode_analyze(payload: dict[str, Any]) -> dict[str, Any]:
    from .ode import analyze
    from .ode.models import OdeAnalyzeInput

    result = analyze(
        OdeAnalyzeInput(**payload["input"]), Limits(**payload["limits"]), payload.get("trace_id")
    )
    return result.model_dump(mode="json")


def op_ode_solve_symbolic(payload: dict[str, Any]) -> dict[str, Any]:
    from .ode.models import OdeSolveInput
    from .ode.solve import solve_symbolic

    result = solve_symbolic(
        OdeSolveInput(**payload["input"]), Limits(**payload["limits"]), payload.get("trace_id")
    )
    return result.model_dump(mode="json")


def op_ode_solve_numerical(payload: dict[str, Any]) -> dict[str, Any]:
    from .ode.models import OdeNumericInput
    from .ode.numerical import solve_numerical

    result = solve_numerical(
        OdeNumericInput(**payload["input"]), Limits(**payload["limits"]), payload.get("trace_id")
    )
    return result.model_dump(mode="json")


def op_sums(payload: dict[str, Any]) -> dict[str, Any]:
    from .indexed.models import SumsInput
    from .indexed.operation import sums

    result = sums(SumsInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_expectation(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.models import ExpectationInput
    from .stats.operation import expectation

    result = expectation(ExpectationInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_statistical_model(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.models import StatModelInput
    from .stats.statmodel import stat_model

    result = stat_model(StatModelInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_lda_collapsed(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.lda import LdaInput, lda_collapsed

    return lda_collapsed(LdaInput(**payload["input"])).model_dump(mode="json")


def op_markov_chain(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.markov import op_markov_chain as run

    return run(payload)


def op_green_function(payload: dict[str, Any]) -> dict[str, Any]:
    from .ode.green import GreenFunctionInput, green_function

    result = green_function(GreenFunctionInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_pde(payload: dict[str, Any]) -> dict[str, Any]:
    from .pde import PdeInput, pde

    result = pde(PdeInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_poisson_counts(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.poisson_counts import PoissonCountsInput, poisson_counts

    result = poisson_counts(PoissonCountsInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_random_variable_transform(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.transform import op_random_variable_transform as run

    return run(payload)


def op_hypothesis_test(payload: dict[str, Any]) -> dict[str, Any]:
    from .hypothesis.common import HypothesisInput
    from .hypothesis.operation import hypothesis_test

    return hypothesis_test(HypothesisInput(**payload["input"])).model_dump(mode="json")


def op_logistic_regression(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.logistic_regression import logistic_regression
    from .stats.logistic_regression_models import LogisticRegressionInput

    return logistic_regression(LogisticRegressionInput(**payload["input"])).model_dump(mode="json")


def op_optimisation(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.optimisation import OptimisationInput, optimisation

    return optimisation(OptimisationInput(**payload["input"])).model_dump(mode="json")


def op_information_theory(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.information import InformationInput, information_theory

    return information_theory(InformationInput(**payload["input"])).model_dump(mode="json")


def op_bayesian_computation(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.bayes_computation import BayesianComputationInput, bayesian_computation

    return bayesian_computation(BayesianComputationInput(**payload["input"])).model_dump(
        mode="json"
    )


def op_time_series(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.time_series import TimeSeriesInput, time_series

    return time_series(TimeSeriesInput(**payload["input"])).model_dump(mode="json")


def op_causal_inference(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.causal import CausalInferenceInput, causal_inference

    return causal_inference(CausalInferenceInput(**payload["input"])).model_dump(mode="json")


def op_ranking(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.ranking import RankingInput, ranking

    return ranking(RankingInput(**payload["input"])).model_dump(mode="json")


def op_classifier(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.classifiers import ClassifierInput, classifier

    return classifier(ClassifierInput(**payload["input"])).model_dump(mode="json")


def op_tree_ensemble(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.trees import TreeEnsembleInput, tree_ensemble

    return tree_ensemble(TreeEnsembleInput(**payload["input"])).model_dump(mode="json")


def op_neural_network(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.neural import NeuralNetworkInput, neural_network

    return neural_network(NeuralNetworkInput(**payload["input"])).model_dump(mode="json")


def op_transformer(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.transformer import TransformerInput, transformer

    return transformer(TransformerInput(**payload["input"])).model_dump(mode="json")


def op_linear_algebra(payload: dict[str, Any]) -> dict[str, Any]:
    from .mlmath.linear_algebra import LinearAlgebraInput, linear_algebra

    return linear_algebra(LinearAlgebraInput(**payload["input"])).model_dump(mode="json")


def op_linear_gaussian(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.linear_gaussian import linear_gaussian
    from .stats.linear_gaussian_models import LinearGaussianInput

    return linear_gaussian(LinearGaussianInput(**payload["input"])).model_dump(mode="json")


def op_multivariate_normal(payload: dict[str, Any]) -> dict[str, Any]:
    from .stats.mvn import mvn
    from .stats.mvn_models import MvnInput

    result = mvn(MvnInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_plot(payload: dict[str, Any]) -> dict[str, Any]:
    from .plot import PlotInput, plot

    result = plot(PlotInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_complex_plane(payload: dict[str, Any]) -> dict[str, Any]:
    from .complex_plane import ComplexPlaneInput, complex_plane

    result = complex_plane(ComplexPlaneInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json", by_alias=True)


def op_numeric(payload: dict[str, Any]) -> dict[str, Any]:
    from .numeric import NumericInput, numeric

    result = numeric(NumericInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_statmech(payload: dict[str, Any]) -> dict[str, Any]:
    from .statmech.models import StatMechInput
    from .statmech.operation import statmech

    result = statmech(StatMechInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_creative_telescoping(payload: dict[str, Any]) -> dict[str, Any]:
    from .creative_telescoping import TelescopingInput, creative_telescoping

    result = creative_telescoping(TelescopingInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_approximation(payload: dict[str, Any]) -> dict[str, Any]:
    from .approx import ApproximationInput, approximation

    result = approximation(ApproximationInput(**payload["input"]), Limits(**payload["limits"]))
    return result.model_dump(mode="json")


def op_integrate(payload: dict[str, Any]) -> dict[str, Any]:
    from .integrate import integrate

    result = integrate(
        ExpressionInput(**payload["expression"]),
        str(payload["variable"]),
        Limits(**payload["limits"]),
        lower=payload.get("lower"),
        upper=payload.get("upper"),
        strategy=payload.get("strategy"),
        parameter=payload.get("parameter"),
        kind=payload.get("kind"),
        target=payload.get("target"),
        verdict_only=bool(payload.get("verdict_only", False)),
        bound_order=payload.get("bound_order"),
        parameter_bounds=payload.get("parameter_bounds"),
    )
    return result.model_dump(mode="json")


# --- lagrangian ------------------------------------------------------------------------
def _syntax(payload: dict[str, Any]) -> Literal["latex", "text"]:
    """The syntax a payload names; anything but "text" is LaTeX (the default)."""
    return "text" if payload.get("format") == "text" else "latex"


def op_lagrangian(payload: dict[str, Any]) -> dict[str, Any]:
    from .lagrangian import analyze_lagrangian

    report = analyze_lagrangian(
        str(payload["lagrangian"]),
        [str(c) for c in payload["coordinates"]],
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        Limits(**payload["limits"]),
        _syntax(payload),
    )
    return report.model_dump(mode="json")


def op_routh_reduce(payload: dict[str, Any]) -> dict[str, Any]:
    from .routh import routh_reduce

    report = routh_reduce(
        str(payload["lagrangian"]),
        [str(c) for c in payload["coordinates"]],
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        [str(c) for c in payload["cyclic"]],
        Limits(**payload["limits"]),
        _syntax(payload),
    )
    return report.model_dump(mode="json")


def op_effective_potential(payload: dict[str, Any]) -> dict[str, Any]:
    from .effective_potential import EffectivePotentialInput, effective_potential

    report = effective_potential(
        EffectivePotentialInput(**payload["input"]), Limits(**payload["limits"])
    )
    return report.model_dump(mode="json")


def op_solve_recurrence(payload: dict[str, Any]) -> dict[str, Any]:
    from .recurrence import op_solve_recurrence as run

    return run(payload)


# --- expansion about an equilibrium -------------------------------------------------------
def op_expand_motion(payload: dict[str, Any]) -> dict[str, Any]:
    from .expansion import expand_motion

    report = expand_motion(
        str(payload["lagrangian"]),
        [str(c) for c in payload["coordinates"]],
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        {str(k): str(v) for k, v in payload.get("equilibrium", {}).items()},
        int(payload["order"]),
        Limits(**payload["limits"]),
    )
    return report.model_dump(mode="json")


# --- perturbation series, order by order -----------------------------------------------------
def op_perturbation_series(payload: dict[str, Any]) -> dict[str, Any]:
    from .perturbation_series.models import PerturbationSeriesInput
    from .perturbation_series.run import perturbation_series

    return perturbation_series(
        PerturbationSeriesInput(**payload["input"]), Limits(**payload["limits"])
    ).model_dump(mode="json")


# --- a user's path in the equations of motion ------------------------------------------------
def op_check_trajectory(payload: dict[str, Any]) -> dict[str, Any]:
    from .trajectory import TrajectoryInput, check_trajectory

    return check_trajectory(
        TrajectoryInput(**payload["input"]), Limits(**payload["limits"])
    ).model_dump(mode="json")


# --- perturbation solution -------------------------------------------------------------------
def op_perturbation_solve(payload: dict[str, Any]) -> dict[str, Any]:
    from .perturbation import CompareRequest, perturbation_solve

    compare = payload.get("compare")
    small = payload.get("small_parameter")
    report = perturbation_solve(
        str(payload["lagrangian"]),
        [str(c) for c in payload["coordinates"]],
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        str(small) if small else None,
        str(payload.get("equilibrium", "0")),
        int(payload["order"]),
        CompareRequest(**compare) if compare else None,
        Limits(**payload["limits"]),
    )
    return report.model_dump(mode="json")


# --- search for constants of motion ---------------------------------------------------
def op_search_invariants(payload: dict[str, Any]) -> dict[str, Any]:
    from .invariants import search_invariants

    report = search_invariants(
        str(payload["lagrangian"]),
        [str(c) for c in payload["coordinates"]],
        [str(a) for a in payload.get("angles", [])],
        int(payload.get("degree", 2)),
        int(payload.get("power_bound", 3)),
        int(payload.get("harmonics", 1)),
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        Limits(**payload["limits"]),
        _syntax(payload),
    )
    return report.model_dump(mode="json")


def op_discover_invariants(payload: dict[str, Any]) -> dict[str, Any]:
    from .discovery import Pins, discover_invariants

    pins = payload.get("pins")
    report = discover_invariants(
        str(payload.get("system", "lagrangian")),
        str(payload["function"]),
        [str(c) for c in payload["coordinates"]],
        [str(m) for m in payload["momenta"]] if payload.get("momenta") else None,
        [str(a) for a in payload.get("angles", [])],
        str(payload.get("budget", "standard")),
        Pins(**pins) if pins else None,
        str(payload.get("time", "t")),
        payload.get("assumptions", {}),
        Limits(**payload["limits"]),
        _syntax(payload),
    )
    return report.model_dump(mode="json")


# --- dimensional analysis ------------------------------------------------------------------
def op_dimensional_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    from .pi_groups import ConstantCandidate, QuantitySpec, analyze_dimensions

    report = analyze_dimensions(
        [QuantitySpec(**q) for q in payload["quantities"]],
        payload.get("target"),
        [str(r) for r in payload.get("repeating", [])],
        [ConstantCandidate(**c) for c in payload.get("candidates", [])],
        Limits(**payload["limits"]),
    )
    return report.model_dump(mode="json")


def op_check_units(payload: dict[str, Any]) -> dict[str, Any]:
    from .pi_groups import QuantitySpec, check_units

    report = check_units(
        str(payload["equation"]),
        [QuantitySpec(**q) for q in payload["quantities"]],
        Limits(**payload["limits"]),
        [str(u) for u in payload.get("unknown", [])],
    )
    return report.model_dump(mode="json")


# --- numerical motion ------------------------------------------------------------------
def op_integrate_motion(payload: dict[str, Any]) -> dict[str, Any]:
    from .motion import MotionReport, integrate_motion, parse_request

    limits = Limits(**payload["limits"])
    parsed = parse_request({k: v for k, v in payload.items() if k != "limits"})
    report = parsed if isinstance(parsed, MotionReport) else integrate_motion(parsed, limits)
    return report.model_dump(mode="json")


# --- claims written by the language model --------------------------------------------
def op_check_claims(payload: dict[str, Any]) -> dict[str, Any]:
    limits = Limits(**payload["limits"])
    assumptions: dict[str, list[str]] = payload.get("assumptions", {})
    relations: list[str] = [str(r) for r in payload.get("relations", [])]
    formulas = [str(f) for f in payload["formulas"]]
    matrices = [str(m) for m in payload.get("matrices", [])]
    vectors = [str(v) for v in payload.get("vectors", [])]
    evidence = [ClaimEvidence(**e) for e in payload.get("evidence", [])]
    series = [SeriesEvidence(**s) for s in payload.get("series", [])]
    operations = [OperationEvidence(**o) for o in payload.get("operations", [])]
    places = [PointEvidence(**p) for p in payload.get("places", [])]
    results = check_claims(
        formulas,
        assumptions,
        relations,
        limits,
        matrices,
        vectors,
        evidence,
        series,
        operations,
        places,
    )
    return {"results": [r.model_dump() for r in results]}


# --- is a stated equation an identity? ------------------------------------------------
def op_check_identity(payload: dict[str, Any]) -> dict[str, Any]:
    from .identity_check import check_identity

    result = check_identity(
        str(payload["latex"]),
        payload.get("assumptions", {}),
        Limits(**payload["limits"]),
        [str(m) for m in payload.get("matrices", [])],
        payload.get("finite_domains") or None,
        payload.get("along"),
        [str(m) for m in payload.get("sample_means", [])],
    )
    return result.model_dump(mode="json")


# --- is a stated inequality true on the stated domain? --------------------------------
def op_check_inequality(payload: dict[str, Any]) -> dict[str, Any]:
    from .inequality_check import op_check_inequality as run

    return run(payload)


# --- is the step from one equation to another valid on the stated domain? -----------------
def op_check_equation_step(payload: dict[str, Any]) -> dict[str, Any]:
    from .equation_step import op_check_equation_step as run

    return run(payload)


# --- formulas transcribed from an image ----------------------------------------------
def op_read_formulas(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse each transcribed formula strictly and show how it was read. Never simplifies."""
    limits = Limits(**payload["limits"])
    results: list[dict[str, Any]] = []
    for latex in payload["formulas"]:
        text = str(latex)
        try:
            if len(text) > limits.max_input_chars:
                raise LimitError("input is too long")
            sides = split_equation(text) or [text]
            parsed = [parse_latex(side, {}, limits) for side in sides]
            read_as = " = ".join(to_latex(p) for p in parsed)
            reading = FormulaReading(status=Status.OK, read_as=read_as)
        except MinervaMathError as exc:
            status, message = _failure(exc)
            reading = FormulaReading(status=status, message=message)
        except Exception:
            reading = FormulaReading(status=Status.PARSE_ERROR, message="could not be read")
        results.append(reading.model_dump(mode="json"))
    return {"results": results}


# --- features --------------------------------------------------------------------------
def op_features(payload: dict[str, Any]) -> dict[str, Any]:
    limits = Limits(**payload["limits"])
    data = ExpressionInput(**payload["expression"])
    try:
        # Reading structure is not evaluating: features of a delta expression drive retrieval.
        expr = parse_expression(data, limits, allow_distributions=True)
    except MinervaMathError as exc:
        status, message = _failure(exc)
        return {"status": status.value, "message": message, "features": [], "input_latex": None}
    return {
        "status": Status.OK.value,
        "message": "",
        "features": sorted(expression_features(expr)),
        "input_latex": to_latex(expr),
    }


# --- identities -------------------------------------------------------------------------
def _pattern_parts(rule: Rule) -> tuple[sp.Expr, sp.Expr, dict[str, sp.Wild]]:
    wilds = {name: sp.Wild(name) for name in rule.variables}
    lhs = parse_text(rule.lhs)
    rhs = parse_text(rule.rhs)
    for expr in (lhs, rhs):
        unknown = {s.name for s in expr.free_symbols} - set(rule.variables)
        if unknown:
            raise ParseError(f"rule {rule.id} uses undeclared variable(s) {sorted(unknown)}")
    mapping = {sp.Symbol(name): wild for name, wild in wilds.items()}
    return lhs.xreplace(mapping), rhs.xreplace(mapping), wilds


def _unmet(
    rule: Rule, bindings: dict[sp.Basic, sp.Basic], wilds: dict[str, sp.Wild]
) -> list[UnmetCondition]:
    unmet: list[UnmetCondition] = []
    for cond in rule.conditions:
        value = bindings.get(wilds[cond.variable])
        if value is None or getattr(value, f"is_{cond.assumption}", None) is not True:
            unmet.append(
                UnmetCondition(
                    variable=cond.variable,
                    assumption=cond.assumption,
                    bound_latex=to_latex(value) if isinstance(value, sp.Expr) else None,
                    symbol=value.name if isinstance(value, sp.Symbol) else None,
                )
            )
    return unmet


def _invents_structure(bindings: dict[sp.Basic, sp.Basic], expr: sp.Expr) -> bool:
    """True if a match only works by binding variables to structure absent from `expr`.

    SymPy's matcher can solve `a**2 - b**2 = x + y` with `a = sqrt(y)`, `b = sqrt(-x)`, or
    `log(a/b) = log(x*y)` with `b = 1/y`, or `a**2 - b**2 = x**2 + y**2` with `b = I*y`.
    Those rewrites can be valid but are not what a reader means by "this identity applies",
    so matches that invent roots, reciprocals or the imaginary unit are discarded. A
    reciprocal or root that is already in the expression is of course allowed.
    """
    for value in bindings.values():
        for node in sp.preorder_traversal(value):
            if node == sp.I and not expr.has(sp.I):
                return True
            if (
                isinstance(node, sp.Pow)
                and not (node.exp.is_Integer and node.exp.is_positive)
                and not expr.has(node)
            ):
                return True
    return False


def _binds_fraction_of_multiple(
    lhs: sp.Expr, wilds: dict[str, sp.Wild], bindings: dict[sp.Basic, sp.Basic]
) -> bool:
    """True if a variable that the rule only uses as `n*w` (integer n >= 2) is bound to a fraction.

    `sin(2*a)` matches `sin(x)` with `a = x/2` and `sin(3*x)` with `a = 3*x/2`. Those rewrites
    are true, but nobody reading "double angle" means them, and every multiple-angle rule added to
    the handbook would multiply such matches. Variables that also occur bare in the pattern (the
    `a` in `sin(a + b)`) are not restricted, and integer multiples (`a = x`, `a = 3*x`,
    `a = x + y`) still match. Fractional arguments such as `sin(2*x/3)` are conservatively not
    offered as double angles.
    """
    nodes = list(sp.preorder_traversal(lhs))
    for wild in wilds.values():
        occurrences = sum(1 for node in nodes if node == wild)
        multiples = sum(
            1
            for node in nodes
            if node.is_Mul
            and len(node.args) == 2
            and node.args[1] == wild
            and node.args[0].is_Integer
            and node.args[0] >= 2
        )
        value = bindings.get(wild)
        if value is None or occurrences == 0 or occurrences != multiples:
            continue
        for term in sp.Add.make_args(value):
            coefficient = term.as_coeff_Mul()[0]
            if coefficient.is_Rational and not coefficient.is_Integer:
                return True
    return False


@dataclass(frozen=True)
class Rewrite:
    """One place where a rule matches: the matched node, the rewritten expression, unmet conditions."""

    node: sp.Expr
    rewritten: sp.Expr
    unmet: list[UnmetCondition]
    # Operations in what the pattern variables were bound to: when two rules give the same result,
    # the one that needed no negation or other work in its bindings is the one to cite.
    binding_cost: int = 0


def can_reverse(rule: Rule) -> bool:
    """A rule may also be read right to left only if its right side determines every variable.

    A right side that is a bare number or symbol (`1`, `a`) would match anything, and one that
    omits a variable (`sin(a)**2 + cos(a)**2 -> 1` read backwards) cannot bind it.
    """
    rhs = parse_text(rule.rhs)
    if rhs.is_Number or rhs.is_Symbol:
        return False
    return {s.name for s in rhs.free_symbols} >= set(rule.variables)


def rule_rewrites(
    expr: sp.Expr, rule: Rule, *, reverse: bool = False, strict: bool = False
) -> Iterator[Rewrite]:
    """Every place `rule` matches inside `expr`, after the match filters, in tree order.

    Conditions are checked here (`unmet` is empty when they are provable from the declared
    assumptions) but the rewrite is NOT verified: callers must call `verify_equal` before
    accepting one. With `reverse=True` the right side is the pattern. With `strict=True` a sum or
    product pattern matches only a sum or product node: without it `cos(y)**2` "matches"
    `sin(a)**2 + cos(a)**2` with the leftover term `-sin(y)**2` absorbed by `rest`, which is true but
    not what a chain of identities should be built from. `find_identities` keeps the lenient default.
    """
    if contains_indexed(expr):
        return  # a rule is matched against plain symbols, never against sums or random variables
    lhs, rhs, wilds = _pattern_parts(rule)
    if reverse:
        lhs, rhs = rhs, lhs
    rest = sp.Wild(_REST)
    if lhs.is_Add:
        pattern, replacement = lhs + rest, rhs + rest
    elif lhs.is_Mul:
        pattern, replacement = lhs * rest, rhs * rest
    else:
        pattern, replacement = lhs, rhs

    seen: set[sp.Basic] = set()
    for node in sp.preorder_traversal(expr):
        if not isinstance(node, sp.Expr) or node in seen:
            continue
        seen.add(node)
        if strict and ((lhs.is_Add and not node.is_Add) or (lhs.is_Mul and not node.is_Mul)):
            continue
        bindings = node.match(pattern)
        if (
            bindings is None
            or _invents_structure(bindings, expr)
            or _binds_fraction_of_multiple(lhs, wilds, bindings)
        ):
            continue
        if reverse and any(key != rest and value == 0 for key, value in bindings.items()):
            continue  # `2 sin x cos x` is not "sin a + sin b" with b = 0: that variable is invented
        instantiated = replacement.xreplace(bindings)
        if instantiated == node:
            continue  # the rewrite would be a no-op (e.g. a**1), not a real application
        unmet = _unmet(rule, bindings, wilds)
        rewritten = expr.xreplace({node: instantiated})
        if rewritten == expr and not unmet:
            continue
        binding_cost = sum(
            int(sp.count_ops(value)) for key, value in bindings.items() if key != rest
        )
        yield Rewrite(node=node, rewritten=rewritten, unmet=unmet, binding_cost=binding_cost)


def apply_rule(expr: sp.Expr, rule: Rule) -> RuleApplication:
    """Find where `rule` matches inside `expr`, check its conditions, apply, verify."""
    first_blocked: RuleApplication | None = None
    for rewrite in rule_rewrites(expr, rule):
        matched_latex = to_latex(rewrite.node)
        if rewrite.unmet:
            first_blocked = first_blocked or RuleApplication(
                rule_id=rule.id,
                applicability=Applicability.CONDITIONS_NOT_SATISFIED,
                matched_subexpression_latex=matched_latex,
                unmet_conditions=rewrite.unmet,
                message="The pattern matches, but the conditions are not provable "
                "from the declared assumptions, so the rule is not applied.",
            )
            continue
        verification = verify_equal(expr, rewrite.rewritten, symbolic=False)
        restrictions, complete = domain_restrictions(expr, rewrite.rewritten)
        if not verification.passed:
            return RuleApplication(
                rule_id=rule.id,
                applicability=Applicability.NOT_VERIFIED,
                matched_subexpression_latex=matched_latex,
                verification=verification,
                message="The rule matched but the rewrite could not be verified; not shown.",
            )
        return RuleApplication(
            rule_id=rule.id,
            applicability=Applicability.APPLICABLE,
            matched_subexpression_latex=matched_latex,
            rewritten_latex=to_latex(rewrite.rewritten),
            rewritten_text=str(rewrite.rewritten),
            verification=verification,
            restrictions_latex=restrictions,
            restrictions_complete=complete,
            message="Matched, conditions hold, and the rewrite was verified numerically."
            + _restriction_note(restrictions, complete),
        )
    if first_blocked is not None:
        return first_blocked
    return RuleApplication(
        rule_id=rule.id,
        applicability=Applicability.NO_MATCH,
        message="Related, but the pattern does not occur in this expression.",
    )


def op_identities(payload: dict[str, Any]) -> dict[str, Any]:
    limits = Limits(**payload["limits"])
    data = ExpressionInput(**payload["expression"])
    rules = [Rule(**r) for r in payload["rules"]]
    try:
        expr = parse_expression(data, limits)
    except MinervaMathError as exc:
        status, message = _failure(exc)
        return IdentitiesResult(
            status=status, message=message, diagnostic=diagnostic_of(exc)
        ).model_dump(mode="json")

    applications: list[RuleApplication] = []
    # One sandbox timeout covers every rule. Stop early and say so, instead of letting one slow
    # rule turn the whole request into `resource_limit` with no partial results.
    deadline = time.monotonic() + 0.7 * limits.timeout_seconds
    for rule in rules:
        if time.monotonic() > deadline:
            applications.append(
                RuleApplication(
                    rule_id=rule.id,
                    applicability=Applicability.NO_MATCH,
                    message="Skipped: the time budget for this request was used up.",
                )
            )
            continue
        try:
            applications.append(apply_rule(expr, rule))
        except MinervaMathError as exc:
            applications.append(
                RuleApplication(
                    rule_id=rule.id,
                    applicability=Applicability.NO_MATCH,
                    message=f"Rule could not be evaluated: {exc}",
                )
            )
    return IdentitiesResult(
        status=Status.OK,
        input_latex=to_latex(expr),
        applications=applications,
        message="",
    ).model_dump(mode="json")


# --- verified chains of rewrites ----------------------------------------------------------
def op_transform(payload: dict[str, Any]) -> dict[str, Any]:
    from .transform import transform

    result = transform(
        ExpressionInput(**payload["expression"]),
        [Rule(**r) for r in payload["rules"]],
        str(payload.get("goal", "simplify")),
        [str(t) for t in payload.get("target", [])],
        Limits(**payload["limits"]),
        width=int(payload.get("width", 4)),
        depth=int(payload.get("depth", 4)),
    )
    if result.status in (Status.OK, Status.UNCHANGED) and result.result_text:
        denominators: list[sp.Expr] = []
        try:
            limits = Limits(**payload["limits"])
            before = parse_expression(
                ExpressionInput(**payload["expression"]), limits, denominators
            )
            after = parse_text(
                result.result_text, ExpressionInput(**payload["expression"]).assumptions, limits
            )
            result.restrictions_latex, result.restrictions_complete = domain_restrictions(
                before, after, denominators
            )
        except Exception:  # undetermined is reported, never dropped
            result.restrictions_complete = False
        if not result.restrictions_complete:
            result.message += _restriction_note([], False)
        elif result.restrictions_latex:
            result.message += _restriction_note(result.restrictions_latex, True)
    return result.model_dump(mode="json")


# --- tensor canonicalization -------------------------------------------------------------
def op_tensor_canonicalize(payload: dict[str, Any]) -> dict[str, Any]:
    limits = Limits(**payload["limits"])
    try:
        data = TensorInput(**payload["tensor"])
        parsed, canonical = canonicalize(data, limits)
    except MinervaMathError as exc:
        status, message = _failure(exc)
        return TensorResult(status=status, message=message).model_dump(mode="json")
    changed = canonical != parsed
    return TensorResult(
        status=Status.OK if changed else Status.UNCHANGED,
        input_text=str(parsed),
        result_text=str(canonical),
        result_latex=to_latex(canonical),
        independent_verification=False,
        message=(
            "Canonical form from SymPy (Butler-Portugal), using only the declared monoterm "
            "symmetries. Multi-term identities (e.g. Bianchi) are not applied. "
            "Not independently verified."
        ),
    ).model_dump(mode="json")


# --- rule self-verification (used by the knowledge-base test suite and build) ----------
def verify_rule(rule: Rule) -> Verification:
    """Check `lhs == rhs` with variables carrying the rule's declared conditions."""
    assumptions: dict[str, list[str]] = {}
    for cond in rule.conditions:
        assumptions.setdefault(cond.variable, []).append(cond.assumption)
    lhs = parse_text(rule.lhs, assumptions)
    rhs = parse_text(rule.rhs, assumptions)
    return verify_equal(lhs, rhs)


# --- controlled steps (implemented in steps.py; imported on use, as `solve` is) -----------------------
def op_subterms(payload: dict[str, Any]) -> dict[str, Any]:
    from .steps import op_subterms as run

    return run(payload)


def op_rewrite_at(payload: dict[str, Any]) -> dict[str, Any]:
    from .steps import op_rewrite_at as run

    return run(payload)


def op_substitute(payload: dict[str, Any]) -> dict[str, Any]:
    from .substitute import op_substitute as run

    return run(payload)


def op_isolate(payload: dict[str, Any]) -> dict[str, Any]:
    from .isolate import op_isolate as run

    return run(payload)


def op_stochastic_process(payload: dict[str, Any]) -> dict[str, Any]:
    from .stochastic_process import op_stochastic_process as run

    return run(payload)


def op_field_quantization(payload: dict[str, Any]) -> dict[str, Any]:
    from .field_quantization import op_field_quantization as run

    return run(payload)


def op_gaussian_functional(payload: dict[str, Any]) -> dict[str, Any]:
    from .gaussian_functional import op_gaussian_functional as run

    return run(payload)


def op_nuclear_forces(payload: dict[str, Any]) -> dict[str, Any]:
    from .qft.nuclear import op_nuclear_forces as run

    return run(payload)


def op_feynman_diagrams(payload: dict[str, Any]) -> dict[str, Any]:
    from .qft.diagrams import op_feynman_diagrams as run

    return run(payload)


def op_free_field_kernel(payload: dict[str, Any]) -> dict[str, Any]:
    from .free_field_kernel import op_free_field_kernel as run

    return run(payload)


def op_spacetime_kinematics(payload: dict[str, Any]) -> dict[str, Any]:
    from .spacetime import SpacetimeInput, spacetime_kinematics

    return spacetime_kinematics(
        SpacetimeInput.model_validate(payload["input"]), Limits.model_validate(payload["limits"])
    ).model_dump(mode="json")


def op_quantum_operators(payload: dict[str, Any]) -> dict[str, Any]:
    from .quantum.operators import op_quantum_operators as run

    return run(payload)


def op_hamiltonian_mechanics(payload: dict[str, Any]) -> dict[str, Any]:
    from .hamiltonian import op_hamiltonian_mechanics as run

    return run(payload)


def op_convert_units(payload: dict[str, Any]) -> dict[str, Any]:
    from .unit_conversion import op_convert_units as run

    return run(payload)


def op_check_formula(payload: dict[str, Any]) -> dict[str, Any]:
    from .formula_check import op_check_formula as run

    return run(payload)


def op_four_vectors(payload: dict[str, Any]) -> dict[str, Any]:
    from .four_vectors import op_four_vectors as run

    return run(payload)


def op_quantum_perturbation(payload: dict[str, Any]) -> dict[str, Any]:
    from .quantum.perturbation import op_quantum_perturbation as run

    return run(payload)


def op_wkb(payload: dict[str, Any]) -> dict[str, Any]:
    from .quantum.wkb import op_wkb as run

    return run(payload)


def op_dirac_algebra(payload: dict[str, Any]) -> dict[str, Any]:
    from .qft.dirac_algebra import op_dirac_algebra as run

    return run(payload)


OPERATIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "inspect": op_inspect,
    "curve_motion": op_curve_motion,
    "simplify": op_simplify,
    "sums": op_sums,
    "expectation": op_expectation,
    "statistical_model": op_statistical_model,
    "lda_collapsed": op_lda_collapsed,
    "green_function": op_green_function,
    "pde": op_pde,
    "poisson_counts": op_poisson_counts,
    "random_variable_transform": op_random_variable_transform,
    "markov_chain": op_markov_chain,
    "linear_gaussian": op_linear_gaussian,
    "hypothesis_test": op_hypothesis_test,
    "logistic_regression": op_logistic_regression,
    "linear_algebra": op_linear_algebra,
    "optimisation": op_optimisation,
    "information_theory": op_information_theory,
    "bayesian_computation": op_bayesian_computation,
    "time_series": op_time_series,
    "causal_inference": op_causal_inference,
    "ranking": op_ranking,
    "classifier": op_classifier,
    "tree_ensemble": op_tree_ensemble,
    "neural_network": op_neural_network,
    "transformer": op_transformer,
    "multivariate_normal": op_multivariate_normal,
    "plot": op_plot,
    "complex_plane": op_complex_plane,
    "numeric": op_numeric,
    "spacetime_kinematics": op_spacetime_kinematics,
    "wkb": op_wkb,
    "dirac_algebra": op_dirac_algebra,
    "quantum_perturbation": op_quantum_perturbation,
    "quantum_operators": op_quantum_operators,
    "hamiltonian_mechanics": op_hamiltonian_mechanics,
    "convert_units": op_convert_units,
    "check_formula": op_check_formula,
    "four_vectors": op_four_vectors,
    "statmech": op_statmech,
    "identities": op_identities,
    "transform": op_transform,
    "features": op_features,
    "check_claims": op_check_claims,
    "check_identity": op_check_identity,
    "check_inequality": op_check_inequality,
    "check_equation_step": op_check_equation_step,
    "vector_calculus": op_vector_calculus,
    "read_formulas": op_read_formulas,
    "solve": op_solve,
    "algebraic": op_algebraic,
    "galois": op_galois,
    "groups": op_groups,
    "lie_algebra": op_lie_algebra,
    "spin_multiplets": op_spin_multiplets,
    "finite_probability": op_finite_probability,
    "solve_conditions": op_solve_conditions,
    "limit": op_limit,
    "integral_transform": op_integral_transform,
    "differentiate": op_differentiate,
    "time_derivative": op_time_derivative,
    "routh_reduce": op_routh_reduce,
    "effective_potential": op_effective_potential,
    "solve_recurrence": op_solve_recurrence,
    "series": op_series,
    "integrate": op_integrate,
    "creative_telescoping": op_creative_telescoping,
    "stochastic_process": op_stochastic_process,
    "field_quantization": op_field_quantization,
    "gaussian_functional": op_gaussian_functional,
    "feynman_diagrams": op_feynman_diagrams,
    "nuclear_forces": op_nuclear_forces,
    "free_field_kernel": op_free_field_kernel,
    "approximation": op_approximation,
    "distribution": op_distribution,
    "matrix_calculus": op_matrix_calculus,
    "ode_analyze": op_ode_analyze,
    "ode_solve_symbolic": op_ode_solve_symbolic,
    "ode_solve_numerical": op_ode_solve_numerical,
    "geometry": op_geometry,
    "variation": op_variation,
    "lagrangian": op_lagrangian,
    "expand_motion": op_expand_motion,
    "perturbation_solve": op_perturbation_solve,
    "perturbation_series": op_perturbation_series,
    "check_trajectory": op_check_trajectory,
    "search_invariants": op_search_invariants,
    "discover_invariants": op_discover_invariants,
    "integrate_motion": op_integrate_motion,
    "dimensional_analysis": op_dimensional_analysis,
    "check_units": op_check_units,
    "tensor_canonicalize": op_tensor_canonicalize,
    "subterms": op_subterms,
    "rewrite_at": op_rewrite_at,
    "substitute": op_substitute,
    "isolate": op_isolate,
}
