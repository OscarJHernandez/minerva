"""Typed public entry point of the engine."""

from __future__ import annotations

import contextlib
import re
import time
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from pydantic import BaseModel

from .algebraic import AlgebraicReport
from .approx.models import ApproximationInput, ApproximationReport
from .claim_evidence import ClaimEvidence, SeriesEvidence
from .claims import ClaimCheck, clean_assumptions
from .complex_plane.models import ComplexPlaneInput, ComplexPlaneResult
from .creative_telescoping.models import TelescopingInput, TelescopingResult
from .curve_motion import CurveMotionInput, CurveMotionResult
from .differentiate import DifferentiateResult, DiffVariable
from .discovery import BUDGETS, DiscoveryReport, Pins
from .distributions.models import DistributionInput, DistributionResult
from .effective_potential import EffectivePotentialInput, EffectivePotentialReport
from .equation_step import EquationStepResult
from .expansion import ExpansionReport
from .field_report import FieldToolReport
from .finite_probability import FiniteProbabilityInput
from .formula_check import FormulaCheckInput
from .four_vectors import FourVectorsInput
from .galois import GaloisReport
from .geometry import MAX_DIMENSION, GeometryInput, GeometryResult
from .groups import GroupsReport
from .hamiltonian import HamiltonianInput
from .hypothesis.common import HypothesisInput, HypothesisResult
from .identity_check import IdentityResult
from .indexed.models import SumsInput, SumsResult
from .inequality_check import DomainInterval, InequalityResult
from .integral_transform import IntegralTransformInput, IntegralTransformResult
from .integrate import IntegrateResult
from .invariants import InvariantReport
from .lagrangian import LagrangianReport
from .lie import LieAlgebraInput
from .limit import LimitInput, LimitResult
from .matrix import MatrixCalculusInput, MatrixCalculusResult, MatrixDiagnostics, MatrixStage
from .mlmath.bayes_computation import BayesianComputationInput, BayesianComputationResult
from .mlmath.causal import CausalInferenceInput, CausalInferenceResult
from .mlmath.classifiers import ClassifierInput, ClassifierResult
from .mlmath.information import InformationInput, InformationResult
from .mlmath.linear_algebra import LinearAlgebraInput, LinearAlgebraResult
from .mlmath.neural import NeuralNetworkInput, NeuralNetworkResult
from .mlmath.optimisation import OptimisationInput, OptimisationResult
from .mlmath.ranking import RankingInput, RankingResult
from .mlmath.time_series import TimeSeriesInput, TimeSeriesResult
from .mlmath.transformer import TransformerInput, TransformerResult
from .mlmath.trees import TreeEnsembleInput, TreeEnsembleResult
from .models import (
    ExpressionInput,
    ExpressionInspection,
    FormulaReading,
    IdentitiesResult,
    IsolateResult,
    Limits,
    Rule,
    SimplifyResult,
    Status,
    StepResult,
    TensorInput,
    TensorResult,
    TransformResult,
)
from .motion import MotionReport, MotionRequest
from .numeric.models import NumericInput, NumericResult
from .observe import Observer, SandboxCall, current_trace_id
from .ode import (
    OdeAnalysis,
    OdeAnalyzeInput,
    OdeDiagnostics,
    OdeInput,
    OdeSolution,
    OdeSolveInput,
    OdeStage,
)
from .ode.green import GreenFunctionInput, GreenFunctionResult
from .ode.models import OdeNumericInput, OdeNumericReport
from .operation_evidence import OperationEvidence
from .pde.models import PdeInput, PdeResult
from .perturbation import CompareRequest, PerturbationReport
from .perturbation_series.models import PerturbationSeriesInput
from .pi_groups import (
    ConstantCandidate,
    DimensionalReport,
    QuantitySpec,
    UnitsCheckReport,
)
from .plot.models import PlotInput, PlotResult
from .point_evidence import PointEvidence
from .qft.dirac_algebra import DiracAlgebraInput
from .quantum.operators import QuantumOperatorsInput
from .quantum.perturbation import QuantumPerturbationInput
from .quantum.wkb import WkbInput
from .recurrence import RecurrenceInput, RecurrenceReport
from .routh import RouthReport
from .sandbox import Outcome, Sandbox, SandboxResult
from .series import SeriesResult
from .solve import SolveReport
from .solve_conditions import SolveConditionsInput
from .spacetime import SpacetimeInput, SpacetimeReport
from .spin_multiplets import SpinMultipletsInput
from .statmech.models import StatMechInput, StatMechResult
from .stats.lda import LdaInput, LdaResult
from .stats.linear_gaussian_models import LinearGaussianInput, LinearGaussianResult
from .stats.logistic_regression_models import LogisticRegressionInput, LogisticRegressionResult
from .stats.markov import MarkovInput
from .stats.models import ExpectationInput, ExpectationResult, StatModelInput, StatModelResult
from .stats.mvn_models import MvnInput, MvnResult
from .stats.poisson_counts import PoissonCountsInput
from .stats.transform import TransformInput
from .trajectory.models import TrajectoryInput
from .unit_conversion import ConvertUnitsInput
from .variational import VariationInput, VariationReport
from .vector import VectorDiagnostics, VectorInput, VectorResult

_MlResult = TypeVar("_MlResult", bound=FieldToolReport)

if TYPE_CHECKING:
    from pydantic import BaseModel

    from .field_quantization import FieldQuantizationInput
    from .free_field_kernel import FreeFieldKernelInput
    from .gaussian_functional import GaussianFunctionalInput
    from .qft.diagrams import FeynmanDiagramsInput
    from .qft.nuclear import NuclearForcesInput
    from .stochastic_process import StochasticProcessInput

# Operations that read `noncommutative` declarations (polynomial expressions only; see ncverify.py).
NONCOMMUTATIVE_OPERATIONS = frozenset({"substitute", "rewrite_at", "subterms"})


def _declares_noncommutative(value: Any) -> bool:
    """True if any `assumptions` mapping anywhere in the payload declares a noncommutative symbol."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "assumptions" and isinstance(item, dict):
                if any(isinstance(v, list) and "noncommutative" in v for v in item.values()):
                    return True
            elif _declares_noncommutative(item):
                return True
    elif isinstance(value, list):
        return any(_declares_noncommutative(item) for item in value)
    return False


class Engine:
    """Runs operations in the sandbox and converts failures into explicit statuses."""

    def __init__(self, limits: Limits | None = None, sandbox: Sandbox | None = None) -> None:
        self.limits = limits or Limits()
        self.sandbox = sandbox or Sandbox(self.limits)
        # Told about every sandbox call (see observe.py); None by default, and never allowed to fail a call.
        self.observer: Observer | None = None

    def _run(
        self,
        op: str,
        payload: dict[str, Any],
        timeout: float | None = None,
        max_input_chars: int | None = None,
    ) -> tuple[SandboxResult, int]:
        # One place decides which operations accept noncommuting symbols. Everything else reports
        # `unsupported` rather than silently treating them as commuting (which would be wrong).
        if op not in NONCOMMUTATIVE_OPERATIONS and _declares_noncommutative(payload):
            return SandboxResult(Outcome.UNSUPPORTED), 0
        start = time.monotonic()
        update: dict[str, Any] = {}
        if timeout is not None:
            update["timeout_seconds"] = timeout
        if max_input_chars is not None and max_input_chars > self.limits.max_input_chars:
            update["max_input_chars"] = (
                max_input_chars  # a longer text for this call only; other caps stay
            )
        limits = self.limits.model_copy(update=update)
        result = self.sandbox.run(op, {**payload, "limits": limits.model_dump()}, timeout=timeout)
        ms = int((time.monotonic() - start) * 1000)
        observer = self.observer
        if observer is not None:
            # Observing must never change a computation: whatever the observer does, the result stands.
            with contextlib.suppress(Exception):
                observer(
                    SandboxCall(
                        op,
                        result.outcome.value,
                        result.ms,
                        current_trace_id(),
                        result.error_type,
                        result.error_module,
                        result.error_line,
                        result.wait_ms,
                        result.run_ms,
                    )
                )
        return result, ms

    @staticmethod
    def _failure_status(outcome: Outcome) -> tuple[Status, str]:
        if outcome is Outcome.TIMEOUT:
            return Status.RESOURCE_LIMIT, "The computation exceeded its time limit and was stopped."
        if outcome is Outcome.KILLED:
            return Status.RESOURCE_LIMIT, "The computation exceeded its resource limits."
        if outcome is Outcome.BUSY:
            return Status.RESOURCE_LIMIT, "The server is busy; try again shortly."
        if outcome is Outcome.UNSUPPORTED:
            return Status.UNSUPPORTED, (
                "Noncommutative symbols are supported only by substitute, collect and rewriting "
                "one part of an expression; this operation does not accept them."
            )
        return Status.INTERNAL_ERROR, "The computation failed unexpectedly."

    def _step(self, op: str, payload: dict[str, Any], operation: str) -> StepResult:
        outcome, ms = self._run(op, payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return StepResult(
                status=status,
                operation=operation,
                message=message,
                duration_ms=ms,
            )
        result = StepResult(**outcome.value)
        result.duration_ms = ms
        return result

    def subterms(
        self,
        expression: ExpressionInput,
        *,
        find: str | None = None,
        rule: Rule | None = None,
        reverse: bool = False,
        debug: bool = False,
    ) -> StepResult:
        """The parts of an expression that can be chosen: all, where `find` occurs, or where `rule` matches."""
        payload = {
            "expression": expression.model_dump(),
            "find": find,
            "rule": rule.model_dump() if rule else None,
            "reverse": reverse,
            "debug": debug,
        }
        return self._step("subterms", payload, "subterms")

    def rewrite_at(
        self,
        expression: ExpressionInput,
        action: str,
        *,
        selection: dict[str, Any] | None = None,
        part: str | None = None,
        occurrence: int | None = None,
        rule: Rule | None = None,
        reverse: bool = False,
        by: list[str] | None = None,
        target: str | None = None,
        debug: bool = False,
    ) -> StepResult:
        """Apply one move (`rule`, `replace`, `simplify`, `expand`, `factor`, `cancel`, `collect`) to one part.

        `replace` rewrites the part as the form in `target` (the user's); the whole expression is verified."""
        payload = {
            "expression": expression.model_dump(),
            "action": action,
            "selection": selection,
            "part": part,
            "occurrence": occurrence,
            "rule": rule.model_dump() if rule else None,
            "reverse": reverse,
            "by": by or [],
            "target": target,
            "debug": debug,
        }
        return self._step("rewrite_at", payload, "rewrite")

    def substitute(
        self,
        expression: ExpressionInput,
        relations: list[str],
        *,
        order: str | None = None,
        debug: bool = False,
        inherited_restrictions: list[str] | None = None,
    ) -> StepResult:
        """Replace the left side of each relation `l = r` by its right side, one relation at a time.

        The relations are premises (not verified by Minerva). If their order changes the result and
        `order` (`given` or `simultaneous`) is not stated, the request is refused.
        """
        payload = {
            "expression": expression.model_dump(),
            "relations": relations,
            "order": order,
            "debug": debug,
            "inherited_restrictions": inherited_restrictions or [],
        }
        return self._step("substitute", payload, "substitute")

    def isolate(
        self, equation: ExpressionInput, variable: str, *, debug: bool = False
    ) -> IsolateResult:
        """Solve `lhs = rhs` for one variable, listing every solution and the conditions it needs."""
        outcome, ms = self._run(
            "isolate", {"expression": equation.model_dump(), "variable": variable}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return IsolateResult(status=status, message=message, duration_ms=ms)
        result = IsolateResult(**outcome.value)
        result.duration_ms = ms
        return result

    def warm_up(self) -> None:
        """Start the sandbox's fork server and import SymPy so the first request is fast."""
        self.features(ExpressionInput(input="x", format="text"))

    def simplify(self, expression: ExpressionInput) -> SimplifyResult:
        outcome, ms = self._run("simplify", {"expression": expression.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return SimplifyResult(status=status, message=message, duration_ms=ms)
        result = SimplifyResult(**outcome.value)
        result.duration_ms = ms
        return result

    def integrate(
        self,
        expression: ExpressionInput,
        variable: str,
        lower: str | None = None,
        upper: str | None = None,
        strategy: str | None = None,
        parameter: str | None = None,
        kind: Literal["ordinary", "improper", "principal_value"] | None = None,
        target: str | None = None,
        verdict_only: bool = False,
        bound_order: Literal["lower_lt_upper", "upper_lt_lower"] | None = None,
        parameter_bounds: dict[str, list[str]] | None = None,
    ) -> IntegrateResult:
        """An antiderivative (verified by a numerical derivative) or, with both bounds, a definite
        integral (verified by independent quadrature). Where SymPy's route fails, or `strategy` asks
        for one (`auto` or a technique name), deterministic strategies are tried and the result says
        which one produced it. With `parameter` (and both bounds), the derivative of the definite
        integral with respect to that parameter by the Leibniz rule, verified by a finite difference
        of quadrature of the original integral. `parameter_bounds` (`{"a": [">1"]}`) are bounds the
        USER stated on parameters: the result then holds given them (`evidence="conditional"`)."""
        payload = {
            "expression": expression.model_dump(),
            "variable": variable,
            "lower": lower,
            "upper": upper,
            "strategy": strategy,
            "parameter": parameter,
            "kind": kind,
            "target": target,
            "verdict_only": verdict_only,
            "bound_order": bound_order,
            "parameter_bounds": parameter_bounds,
        }
        outcome, ms = self._run("integrate", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return IntegrateResult(status=status, message=message, duration_ms=ms)
        result = IntegrateResult(**outcome.value)
        result.duration_ms = ms
        return result

    def statistical_model(self, request: StatModelInput) -> StatModelResult:
        """Moments, likelihoods, estimators, Fisher information and posteriors of a probability
        family, derived from its density; each result is shown only if an independent check passed."""
        outcome, ms = self._run("statistical_model", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return StatModelResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = StatModelResult(**outcome.value)
        result.duration_ms = ms
        return result

    def lda_collapsed(self, request: LdaInput) -> LdaResult:
        """Dirichlet posteriors given supplied assignments and optional exact one-token conditional."""
        outcome, ms = self._run("lda_collapsed", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LdaResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = LdaResult(**outcome.value)
        result.duration_ms = ms
        return result

    def markov_chain(self, request: MarkovInput) -> FieldToolReport:
        """Classify a finite Markov chain or compute its stationary, absorption, hitting and n-step laws."""
        return self._field_report("markov_chain", request)

    def poisson_counts(self, request: PoissonCountsInput) -> StatModelResult:
        """Check the PGF and selected probabilities of a weighted sum of Poisson counts."""
        outcome, ms = self._run("poisson_counts", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return StatModelResult(
                status=status,
                action="pgf",
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = StatModelResult(**outcome.value)
        result.duration_ms = ms
        return result

    def hypothesis_test(self, request: HypothesisInput) -> HypothesisResult:
        """Derive a finite test statistic and check it against an independent reference."""
        outcome, ms = self._run("hypothesis_test", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return HypothesisResult(
                test=request.test,
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=int(ms),
            )
        result = HypothesisResult(**outcome.value)
        result.duration_ms = int(ms)
        return result

    def _ml_tool(
        self, operation: str, request: BaseModel, result_type: type[_MlResult]
    ) -> _MlResult:
        outcome, ms = self._run(operation, {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return result_type(
                status=status,
                action=getattr(request, "action", None),
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=int(ms),
            )
        result = result_type(**outcome.value)
        result.duration_ms = int(ms)
        return result

    def optimisation(self, request: OptimisationInput) -> OptimisationResult:
        """Optimisation: exact computations on explicit numbers, each independently checked (mlmath.optimisation)."""
        return self._ml_tool("optimisation", request, OptimisationResult)

    def information_theory(self, request: InformationInput) -> InformationResult:
        """Information theory: exact computations on explicit numbers, each independently checked (mlmath.information)."""
        return self._ml_tool("information_theory", request, InformationResult)

    def bayesian_computation(self, request: BayesianComputationInput) -> BayesianComputationResult:
        """Bayesian computation: exact computations on explicit numbers, each independently checked (mlmath.bayes_computation)."""
        return self._ml_tool("bayesian_computation", request, BayesianComputationResult)

    def time_series(self, request: TimeSeriesInput) -> TimeSeriesResult:
        """Time series: exact computations on explicit numbers, each independently checked (mlmath.time_series)."""
        return self._ml_tool("time_series", request, TimeSeriesResult)

    def causal_inference(self, request: CausalInferenceInput) -> CausalInferenceResult:
        """Causal inference: exact computations on explicit numbers, each independently checked (mlmath.causal)."""
        return self._ml_tool("causal_inference", request, CausalInferenceResult)

    def ranking(self, request: RankingInput) -> RankingResult:
        """Ranking and recommenders: exact computations on explicit numbers, each independently checked (mlmath.ranking)."""
        return self._ml_tool("ranking", request, RankingResult)

    def classifier(self, request: ClassifierInput) -> ClassifierResult:
        """Classifier: exact computations on explicit numbers, each independently checked (mlmath.classifiers)."""
        return self._ml_tool("classifier", request, ClassifierResult)

    def tree_ensemble(self, request: TreeEnsembleInput) -> TreeEnsembleResult:
        """Trees and ensembles: exact computations on explicit numbers, each independently checked (mlmath.trees)."""
        return self._ml_tool("tree_ensemble", request, TreeEnsembleResult)

    def neural_network(self, request: NeuralNetworkInput) -> NeuralNetworkResult:
        """Neural network: exact computations on explicit numbers, each independently checked (mlmath.neural)."""
        return self._ml_tool("neural_network", request, NeuralNetworkResult)

    def transformer(self, request: TransformerInput) -> TransformerResult:
        """Transformer: exact computations on explicit numbers, each independently checked (mlmath.transformer)."""
        return self._ml_tool("transformer", request, TransformerResult)

    def linear_algebra(self, request: LinearAlgebraInput) -> LinearAlgebraResult:
        """Decompositions, projections, least squares and PCA of explicit matrices, each independently checked."""
        outcome, ms = self._run("linear_algebra", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LinearAlgebraResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=int(ms),
            )
        result = LinearAlgebraResult(**outcome.value)
        result.duration_ms = int(ms)
        return result

    def logistic_regression(self, request: LogisticRegressionInput) -> LogisticRegressionResult:
        """Derive and check the log likelihood and score of a finite binary logistic model."""
        outcome, ms = self._run("logistic_regression", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LogisticRegressionResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=int(ms),
            )
        result = LogisticRegressionResult(**outcome.value)
        result.duration_ms = int(ms)
        return result

    def linear_gaussian(self, request: LinearGaussianInput) -> LinearGaussianResult:
        """One affine Gaussian prediction or observation update with independent verification."""
        outcome, ms = self._run("linear_gaussian", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LinearGaussianResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=int(ms),
            )
        result = LinearGaussianResult(**outcome.value)
        result.duration_ms = int(ms)
        return result

    def multivariate_normal(self, request: MvnInput) -> MvnResult:
        """Density, moments, marginal, conditional and affine image of a bivariate Normal, each shown
        only if quadrature of the printed result at sampled parameter values agrees."""
        outcome, ms = self._run("multivariate_normal", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return MvnResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = MvnResult(**outcome.value)
        result.duration_ms = ms
        return result

    def plot(self, request: PlotInput) -> PlotResult:
        """Sample expressions of one variable and probability families for a plot: gaps at poles, undefined
        and non-real points, every sample checked against a 30-digit evaluation. A plot is not a proof."""
        outcome, ms = self._run("plot", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return PlotResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = PlotResult(**outcome.value)
        result.duration_ms = ms
        return result

    def complex_plane(self, request: ComplexPlaneInput) -> ComplexPlaneResult:
        """A picture of a function of a complex variable, a contour, a contour integral or a residue. A value is
        shown only when two independent routes agree; a picture shows samples and is not a proof."""
        outcome, ms = self._run("complex_plane", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return ComplexPlaneResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = ComplexPlaneResult(**outcome.value)
        result.duration_ms = ms
        return result

    def numeric(self, request: NumericInput) -> NumericResult:
        """Exact evaluation of an expression at the user's numbers, and small data summaries (mean, variances,
        median, distances, precision/recall/F1), each confirmed by an independent second implementation."""
        outcome, ms = self._run("numeric", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return NumericResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = NumericResult(**outcome.value)
        result.duration_ms = ms
        return result

    def statmech(self, request: StatMechInput) -> StatMechResult:
        """Canonical-ensemble statistical mechanics of an explicit spectrum: partition function,
        thermodynamic derivations with a held-fixed set, and thermal averages. Every formula is
        shown only if an independent enumeration of the levels agrees."""
        outcome, ms = self._run("statmech", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return StatMechResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = StatMechResult(**outcome.value)
        result.duration_ms = ms
        return result

    def approximation(self, request: ApproximationInput) -> ApproximationReport:
        """Approximate an expression by the chosen method; shown only if an independent check agrees."""
        outcome, ms = self._run("approximation", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return ApproximationReport(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                method=request.method,
                message=message,
                duration_ms=ms,
            )
        report = ApproximationReport(**outcome.value)
        report.duration_ms = ms
        return report

    def _field_report(
        self,
        operation: str,
        request: BaseModel,
    ) -> FieldToolReport:
        outcome, ms = self._run(
            operation, {"input": request.model_dump(mode="json", exclude_unset=True)}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def perturbation_series(self, request: PerturbationSeriesInput) -> FieldToolReport:
        """The perturbation hierarchy of equations of motion: its equations, its solution, or a check of the user's terms."""
        return self._field_report("perturbation_series", request)

    def check_trajectory(self, request: TrajectoryInput) -> FieldToolReport:
        """The user's paths put into a Lagrangian or a Hamiltonian: equations of motion, energy, action, comparison."""
        return self._field_report("check_trajectory", request)

    def quantum_operators(self, request: QuantumOperatorsInput) -> FieldToolReport:
        """Commutators, ladder operators, angular momentum, spin and Clebsch-Gordan coefficients, checked."""
        return self._field_report("quantum_operators", request)

    def hamiltonian_mechanics(self, request: HamiltonianInput) -> FieldToolReport:
        """Hamilton's equations, Legendre transforms, Poisson brackets, canonical maps, action-angle."""
        return self._field_report("hamiltonian_mechanics", request)

    def convert_units(self, request: ConvertUnitsInput) -> FieldToolReport:
        """Convert a value between units (exact factors, natural units on request), checked by a second route."""
        return self._field_report("convert_units", request)

    def four_vectors(self, request: FourVectorsInput) -> FieldToolReport:
        """Three-dimensional special relativity: boosts, Wigner rotation, invariants, decays and thresholds."""
        return self._field_report("four_vectors", request)

    def check_formula(self, request: FormulaCheckInput) -> FieldToolReport:
        """Is a formula consistent with the stated units and limiting cases? Never says it is correct."""
        timeout = self.limits.timeout_seconds * (1 + len(request.limit_cases))
        outcome, ms = self._run(
            "check_formula",
            {"input": request.model_dump(mode="json", exclude_unset=True)},
            timeout=timeout,
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def quantum_perturbation(self, request: QuantumPerturbationInput) -> FieldToolReport:
        """Rayleigh-Schroedinger and first-order time-dependent perturbation theory, checked numerically."""
        return self._field_report("quantum_perturbation", request)

    def wkb(self, request: WkbInput) -> FieldToolReport:
        """WKB quantization, tunneling exponent and wavefunction in one dimension, checked."""
        return self._field_report("wkb", request)

    def dirac_algebra(self, request: DiracAlgebraInput) -> FieldToolReport:
        """Gamma-matrix algebra, spinors, tree-level |M|^2 and one-loop integrals, each checked by a second route."""
        return self._field_report("dirac_algebra", request)

    def spacetime_kinematics(self, request: SpacetimeInput) -> SpacetimeReport:
        """Check collinear boosts, clock intervals and worldline intersections in the sandbox."""
        outcome, ms = self._run("spacetime_kinematics", {"input": request.model_dump(mode="json")})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return SpacetimeReport(status=status, message=message, duration_ms=ms)
        report = SpacetimeReport.model_validate(outcome.value)
        report.duration_ms = ms
        return report

    def stochastic_process(self, request: StochasticProcessInput) -> FieldToolReport:
        """Analyze a one-dimensional linear Itô process in the sandbox."""
        return self._field_report("stochastic_process", request)

    def field_quantization(self, request: FieldQuantizationInput) -> FieldToolReport:
        """Analyze a finite quadratic mode system in the sandbox."""
        return self._field_report("field_quantization", request)

    def gaussian_functional(self, request: GaussianFunctionalInput) -> FieldToolReport:
        """Compute a finite Gaussian generating functional or its moments in the sandbox."""
        return self._field_report("gaussian_functional", request)

    def feynman_diagrams(self, request: FeynmanDiagramsInput) -> FieldToolReport:
        """Feynman rules and diagrams of a scalar or Yukawa theory, checked by a second route."""
        return self._field_report("feynman_diagrams", request)

    def nuclear_forces(self, request: NuclearForcesInput) -> FieldToolReport:
        """Two-nucleon spin-isospin algebra, chiral vertices, one- and two-pion exchange, checked by a second route.
        The two-pion exchange evaluates loop integrals numerically: it gets twice the default time."""
        outcome, ms = self._run(
            "nuclear_forces",
            {"input": request.model_dump(mode="json", exclude_unset=True)},
            timeout=2 * self.limits.timeout_seconds,
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def random_variable_transform(self, request: TransformInput) -> FieldToolReport:
        """Density of a transformed variable, a sum or an order statistic, checked numerically."""
        return self._field_report("random_variable_transform", request)

    def free_field_kernel(self, request: FreeFieldKernelInput) -> FieldToolReport:
        """Compute a supported free-field vacuum kernel in the sandbox."""
        return self._field_report("free_field_kernel", request)

    def creative_telescoping(self, request: TelescopingInput) -> TelescopingResult:
        """Find and prove a telescoping relation for a parameterised integral, derive the ODE of
        the integral, and evaluate it only if every condition and an independent check agree."""
        outcome, ms = self._run("creative_telescoping", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return TelescopingResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                variable=request.variable,
                parameter=request.parameter,
                duration_ms=ms,
            )
        result = TelescopingResult(**outcome.value)
        result.duration_ms = ms
        return result

    def expectation(self, request: ExpectationInput) -> ExpectationResult:
        """Expand E, Var and Cov of declared random variables by linearity; independence only where
        declared (the result is then conditional on it). Shown only if it agrees with the original on
        explicit finite joint distributions."""
        outcome, ms = self._run("expectation", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return ExpectationResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = ExpectationResult(**outcome.value)
        result.duration_ms = ms
        return result

    def sums(self, request: SumsInput) -> SumsResult:
        """Linearity, closed forms, factoring, log of a product and derivatives of finite sums; the
        result is shown only if it agrees with the original on explicit instances at several sizes."""
        outcome, ms = self._run("sums", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return SumsResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = SumsResult(**outcome.value)
        result.duration_ms = ms
        return result

    def distribution(self, request: DistributionInput) -> DistributionResult:
        """Simplify, integrate or differentiate an expression with Dirac deltas and step
        functions; shown only if the exact conditions hold and a test-function pairing agrees."""
        outcome, ms = self._run("distribution", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return DistributionResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = DistributionResult(**outcome.value)
        result.duration_ms = ms
        return result

    def matrix_calculus(self, request: MatrixCalculusInput) -> MatrixCalculusResult:
        """Evaluate, simplify, differentiate or integrate an expression in declared, noncommuting
        matrices and their exponentials; the method is chosen from the structure and the result is
        shown only if its own verification passed. The active trace id (see `observe.trace_scope`) is
        the diagnostics' trace id unless the request carries one."""
        active = current_trace_id()
        if (
            request.trace_id is None
            and active is not None
            and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active)
        ):
            request = request.model_copy(update={"trace_id": active})
        outcome, ms = self._run("matrix_calculus", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return MatrixCalculusResult(
                status=status,
                action=request.action,
                message=message,
                duration_ms=ms,
                diagnostics=MatrixDiagnostics(
                    trace_id=request.trace_id,
                    stages=[MatrixStage(name="total", ms=float(ms))],
                    failure_reason=f"sandbox_{outcome.outcome.value}",
                ),
            )
        result = MatrixCalculusResult(**outcome.value)
        result.duration_ms = ms
        return result

    def ode_analyze(self, request: OdeInput | OdeAnalyzeInput) -> OdeAnalysis:
        """Read a differential equation or system, describe its structure and rank the approaches that
        can be tried on it. Nothing is solved; the active trace id becomes the diagnostics' trace id."""
        active = current_trace_id()
        trace_id = active if active and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active) else None
        outcome, ms = self._run(
            "ode_analyze", {"input": request.model_dump(), "trace_id": trace_id}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return OdeAnalysis(
                status=status,
                message=message,
                duration_ms=ms,
                diagnostics=OdeDiagnostics(
                    trace_id=trace_id,
                    stages=[OdeStage(name="total", ms=float(ms))],
                    failure_reason=f"sandbox_{outcome.outcome.value}",
                ),
            )
        result = OdeAnalysis(**outcome.value)
        result.duration_ms = ms
        return result

    def ode_solve_symbolic(self, request: OdeInput | OdeSolveInput) -> OdeSolution:
        """Closed-form solutions through SymPy, each shown only after the equation as written holds
        for it at sampled points (derivatives taken numerically). Conditions are applied afterwards and
        checked separately. SymPy failing is `unsupported`, never "no solution exists"."""
        active = current_trace_id()
        trace_id = active if active and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active) else None
        outcome, ms = self._run(
            "ode_solve_symbolic", {"input": request.model_dump(), "trace_id": trace_id}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return OdeSolution(
                status=status,
                message=message,
                duration_ms=ms,
                diagnostics=OdeDiagnostics(
                    trace_id=trace_id,
                    stages=[OdeStage(name="total", ms=float(ms))],
                    failure_reason=f"sandbox_{outcome.outcome.value}",
                ),
            )
        result = OdeSolution(**outcome.value)
        result.duration_ms = ms
        return result

    def ode_solve_numerical(self, request: OdeNumericInput) -> OdeNumericReport:
        """Integrate an initial-value problem whose every number the user supplied. A trajectory is shown
        only if an independent integrator agrees, refining the tolerance converges, the integral form
        of the equation holds over the steps and any verified first integral is conserved; it is an
        approximation on the interval given, never exact. The sandbox limit applies to the whole run."""
        active = current_trace_id()
        trace_id = active if active and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active) else None
        outcome, ms = self._run(
            "ode_solve_numerical", {"input": request.model_dump(), "trace_id": trace_id}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return OdeNumericReport(
                status=status,
                message=message,
                method_requested=request.method,
                duration_ms=ms,
                diagnostics=OdeDiagnostics(
                    trace_id=trace_id,
                    stages=[OdeStage(name="total", ms=float(ms))],
                    failure_reason=f"sandbox_{outcome.outcome.value}",
                ),
            )
        result = OdeNumericReport(**outcome.value)
        result.duration_ms = ms
        return result

    def geometry(
        self, request: GeometryInput, *, max_dimension: int = MAX_DIMENSION
    ) -> GeometryResult:
        """Metric, connection, curvature, geodesics and tensor operations in explicit coordinates.

        Every quantity is shown only if its independent numerical check passed; conventions,
        assumptions, domain restrictions and per-stage diagnostics are part of the result."""
        outcome, ms = self._run(
            "geometry", {"input": request.model_dump(), "max_dimension": max_dimension}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return GeometryResult(status=status, message=message, duration_ms=ms)
        result = GeometryResult(**outcome.value)
        result.duration_ms = ms
        return result

    def vector_calculus(self, request: VectorInput) -> VectorResult:
        """Gradient, divergence, curl, Laplacian and products of declared scalar and vector fields in
        Cartesian, cylindrical or spherical coordinates; Jacobians and conversions between systems.

        A result is shown only if the independent Cartesian finite-difference reading agrees; one
        that needs mixed partial derivatives to commute is withheld unless the field was declared
        smooth. The active trace id is the diagnostics' trace id unless the request carries one."""
        active = current_trace_id()
        if (
            request.trace_id is None
            and active is not None
            and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active)
        ):
            request = request.model_copy(update={"trace_id": active})
        outcome, ms = self._run("vector_calculus", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return VectorResult(
                status=status,
                action=request.action,
                coordinates=request.coordinates,
                message=message,
                duration_ms=ms,
                diagnostics=VectorDiagnostics(
                    action=request.action,
                    coordinates=request.coordinates,
                    trace_id=request.trace_id,
                    reason="resource_limit"
                    if outcome.outcome is Outcome.TIMEOUT
                    else "sandbox_failure",
                ),
            )
        result = VectorResult(**outcome.value)
        result.duration_ms = ms
        return result

    def variation(self, request: VariationInput) -> VariationReport:
        """Functionals S[x] = ∫ L(t, x, x', ..., x^(n)) dt: variations, Euler-Lagrange equations,
        boundary terms, numerical action, stationary paths and second variations.

        A quantity is shown only if its independent numerical check passed."""
        outcome, ms = self._run("variation", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return VariationReport(
                status=status, message=message, action=request.action, duration_ms=ms
            )
        result = VariationReport(**outcome.value)
        result.duration_ms = ms
        return result

    def differentiate(
        self, expression: ExpressionInput, variables: list[DiffVariable]
    ) -> DifferentiateResult:
        """Derivative of `expression` (any mix of variables, total order up to 10), each step verified."""
        payload = {
            "expression": expression.model_dump(),
            "variables": [v.model_dump() for v in variables],
        }
        outcome, ms = self._run("differentiate", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return DifferentiateResult(status=status, message=message, duration_ms=ms)
        result = DifferentiateResult(**outcome.value)
        result.duration_ms = ms
        return result

    def time_derivative(
        self,
        expression: ExpressionInput,
        coordinates: list[str],
        time: str = "t",
        lagrangian: str | None = None,
        definitions: dict[str, str] | None = None,
    ) -> DifferentiateResult:
        """Total time derivative along a motion (chain rule over coordinates, velocities, time).
        `definitions` (name -> expression) are inserted for the names of the expression, exactly."""
        payload = {
            "expression": expression.model_dump(),
            "coordinates": coordinates,
            "time": time,
            "lagrangian": lagrangian,
            "definitions": definitions or {},
        }
        outcome, ms = self._run("time_derivative", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return DifferentiateResult(status=status, message=message, duration_ms=ms)
        result = DifferentiateResult(**outcome.value)
        result.duration_ms = ms
        return result

    def series(
        self, expression: ExpressionInput, variable: str, point: str = "0", order: int = 6
    ) -> SeriesResult:
        """Taylor polynomial about a finite real point; coefficients and remainder order verified."""
        payload = {
            "expression": expression.model_dump(),
            "variable": variable,
            "point": point,
            "order": order,
        }
        outcome, ms = self._run("series", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return SeriesResult(status=status, message=message, duration_ms=ms)
        result = SeriesResult(**outcome.value)
        result.duration_ms = ms
        return result

    def apply_rules(self, expression: ExpressionInput, rules: list[Rule]) -> IdentitiesResult:
        payload = {
            "expression": expression.model_dump(),
            "rules": [r.model_dump() for r in rules],
        }
        outcome, ms = self._run("identities", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return IdentitiesResult(status=status, message=message, duration_ms=ms)
        result = IdentitiesResult(**outcome.value)
        result.duration_ms = ms
        return result

    def transform(
        self,
        expression: ExpressionInput,
        rules: list[Rule],
        goal: str = "simplify",
        target: list[str] | None = None,
        width: int = 4,
        depth: int = 4,
    ) -> TransformResult:
        """A bounded search for a chain of verified rewrites (handbook rules, SymPy moves) toward `goal`."""
        payload = {
            "expression": expression.model_dump(),
            "rules": [r.model_dump() for r in rules],
            "goal": goal,
            "target": target or [],
            "width": width,
            "depth": depth,
        }
        outcome, ms = self._run("transform", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return TransformResult(status=status, message=message, duration_ms=ms)
        result = TransformResult(**outcome.value)
        result.duration_ms = ms
        return result

    def tensor_canonicalize(self, tensor: TensorInput) -> TensorResult:
        outcome, ms = self._run("tensor_canonicalize", {"tensor": tensor.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return TensorResult(status=status, message=message, duration_ms=ms)
        result = TensorResult(**outcome.value)
        result.duration_ms = ms
        return result

    def inspect_expression(
        self, expression: ExpressionInput, target: Literal["latex", "text"] | None = None
    ) -> ExpressionInspection:
        outcome, _ = self._run("inspect", {"expression": expression.model_dump(), "target": target})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return ExpressionInspection(status=status, message=message)
        return ExpressionInspection.model_validate(outcome.value)

    def features(self, expression: ExpressionInput) -> tuple[Status, str, list[str], str | None]:
        """Structural features of the expression (parsed inside the sandbox)."""
        outcome, _ = self._run("features", {"expression": expression.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return status, message, [], None
        v = outcome.value
        return Status(v["status"]), v["message"], list(v["features"]), v["input_latex"]

    def check_identity(
        self,
        latex: str,
        assumptions: dict[str, list[str]] | None = None,
        max_input_chars: int | None = None,
        finite_domains: dict[str, list[int | str]] | None = None,
        along: dict[str, Any] | None = None,
        sample_means: list[str] | None = None,
    ) -> IdentityResult:
        """Is the one stated equation an identity? A verdict with a witness when it is not (see `identity_check.py`)."""
        clean, noncommutative = clean_assumptions(assumptions or {})
        outcome, ms = self._run(
            "check_identity",
            {
                "latex": latex,
                "assumptions": clean,
                "matrices": sorted(noncommutative),
                "finite_domains": finite_domains or {},
                "along": along,
                "sample_means": sample_means or [],
            },
            max_input_chars=max_input_chars,
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return IdentityResult(status=status, message=message, duration_ms=ms)
        result = IdentityResult(**outcome.value)
        result.duration_ms = ms
        return result

    def check_inequality(
        self,
        latex: str,
        domain: list[DomainInterval] | None = None,
        assumptions: dict[str, list[str]] | None = None,
        finite_domains: dict[str, list[int | str]] | None = None,
    ) -> InequalityResult:
        """Is the one stated inequality true on the stated domain? Proved, a counterexample, or evidence only
        (see `inequality_check.py`); the domain is the caller's, never defaulted."""
        clean, noncommutative = clean_assumptions(assumptions or {})
        outcome, ms = self._run(
            "check_inequality",
            {
                "latex": latex,
                "domain": [d.model_dump() for d in domain or []],
                "assumptions": clean,
                "matrices": sorted(noncommutative),
                "finite_domains": finite_domains or {},
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return InequalityResult(status=status, message=message, duration_ms=ms)
        result = InequalityResult(**outcome.value)
        result.duration_ms = ms
        return result

    def check_equation_step(
        self,
        before: str,
        after: str,
        variable: str,
        domain: str | None = None,
        interval: DomainInterval | None = None,
        parameters: dict[str, list[str]] | None = None,
        multiplicity: bool = False,
        show_witness: bool = False,
    ) -> EquationStepResult:
        """Do two equations have the same solutions on the stated domain, and if not, which way does the step
        fail? Exact routes only (see `equation_step.py`); the domain is the caller's, never defaulted; the lost or
        extra solution values are returned only with `show_witness`."""
        outcome, ms = self._run(
            "check_equation_step",
            {
                "before": before,
                "after": after,
                "variable": variable,
                "domain": domain,
                "interval": interval.model_dump() if interval else None,
                "parameters": parameters or {},
                "multiplicity": multiplicity,
                "show_witness": show_witness,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            if outcome.outcome in (Outcome.TIMEOUT, Outcome.KILLED, Outcome.BUSY):
                return EquationStepResult(
                    status=Status.NOT_VERIFIED,
                    verdict="not_verified",
                    incomplete=True,
                    message="Not decided: the check was cut short (time or resource limit); nothing is "
                    "concluded about the step.",
                    duration_ms=ms,
                )
            return EquationStepResult(status=status, message=message, duration_ms=ms)
        result = EquationStepResult(**outcome.value)
        result.duration_ms = ms
        return result

    def check_claims(
        self,
        formulas: list[str],
        assumptions: dict[str, list[str]] | None = None,
        relations: list[str] | None = None,
        matrices: list[str] | None = None,
        vectors: list[str] | None = None,
        evidence: list[ClaimEvidence] | None = None,
        series: list[SeriesEvidence] | None = None,
        operations: list[OperationEvidence] | None = None,
        places: list[PointEvidence] | None = None,
    ) -> list[ClaimCheck]:
        """Numerically test equations written by the model. Failures leave claims unchecked.

        `relations` are formulas stated earlier in the conversation; definitions among them are used
        by substitution (see `claims.py`). `matrices` are names declared as matrices in the
        conversation: equations that mention them are never tested by sampling numbers. `vectors`
        are names declared as vector fields; vector notation is never sampled either way."""
        if not formulas:
            return []
        # A `noncommutative` declaration means "matrix" here; it must not reach the engine as an
        # assumption, where it would stop the whole check.
        clean, noncommutative = clean_assumptions(assumptions or {})
        outcome, _ = self._run(
            "check_claims",
            {
                "formulas": formulas,
                "assumptions": clean,
                "relations": relations or [],
                "matrices": sorted({*(matrices or []), *noncommutative}),
                "vectors": sorted(vectors or []),
                "evidence": [e.model_dump() for e in evidence or []],
                "series": [s.model_dump() for s in series or []],
                "operations": [o.model_dump() for o in operations or []],
                "places": [p.model_dump() for p in places or []],
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            return [
                ClaimCheck(status="unverified", detail="check did not complete") for _ in formulas
            ]
        return [ClaimCheck(**r) for r in outcome.value["results"]]

    def read_formulas(self, formulas: list[str]) -> list[FormulaReading]:
        """Show how the strict parser reads formulas transcribed from an image (sandboxed)."""
        if not formulas:
            return []
        outcome, _ = self._run("read_formulas", {"formulas": formulas})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return [FormulaReading(status=status, message=message) for _ in formulas]
        return [FormulaReading(**r) for r in outcome.value["results"]]

    def solve(
        self,
        equation: str,
        variable: str | None = None,
        assumptions: dict[str, list[str]] | None = None,
    ) -> SolveReport:
        """Solve a polynomial equation `lhs = rhs` (LaTeX) in the sandbox."""
        outcome, ms = self._run(
            "solve", {"equation": equation, "variable": variable, "assumptions": assumptions or {}}
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return SolveReport(status=status, message=message, duration_ms=ms)
        report = SolveReport(**outcome.value)
        report.duration_ms = ms
        return report

    def integral_transform(self, request: IntegralTransformInput) -> IntegralTransformResult:
        """An Abel, fractional-calculus, Laplace or convolution transform, shown only if an independent numerical
        check of the defining integral agrees; with a candidate it only checks the user's result; sandboxed."""
        outcome, ms = self._run("integral_transform", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return IntegralTransformResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = IntegralTransformResult(**outcome.value)
        result.duration_ms = ms
        return result

    def green_function(self, request: GreenFunctionInput) -> GreenFunctionResult:
        """The Green's function of a linear second-order operator with separated boundary conditions, or the
        causal one, built from verified homogeneous solutions and shown only if independent numerical checks
        (L u = f for quadratures, boundary conditions, the jump of dG/dx, symmetry) pass; sandboxed."""
        outcome, ms = self._run("green_function", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return GreenFunctionResult(
                status=status,
                kind=request.kind,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = GreenFunctionResult(**outcome.value)
        result.duration_ms = ms
        return result

    def pde(self, request: PdeInput) -> PdeResult:
        """A linear PDE: a Green's function (heat, wave, Laplace) with its convention, a separated series or a
        solution by characteristics, shown only if independent numerical checks pass; sandboxed."""
        outcome, ms = self._run("pde", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return PdeResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = PdeResult(**outcome.value)
        result.duration_ms = ms
        return result

    def limit(self, request: LimitInput) -> LimitResult:
        """The limit of an expression (or of a Riemann sum with symbolic size) at a point, shown only if an
        independent numerical check of the original expression agrees; sandboxed."""
        outcome, ms = self._run("limit", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LimitResult(
                status=status,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = LimitResult(**outcome.value)
        result.duration_ms = ms
        return result

    def curve_motion(self, request: CurveMotionInput) -> CurveMotionResult:
        """A point mass released from rest on the user's curve, in the user's potential and metric: arc length,
        the formulated (unevaluated) time integral, a verified time, isochrony on sampled starts, a comparison of
        candidate curves. A time is shown only if two independent legs agree; sandboxed."""
        outcome, ms = self._run("curve_motion", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return CurveMotionResult(
                status=status,
                action=request.action,
                reason="resource_limit" if status is Status.RESOURCE_LIMIT else None,
                message=message,
                duration_ms=ms,
            )
        result = CurveMotionResult(**outcome.value)
        result.duration_ms = ms
        return result

    def algebraic(
        self,
        action: Literal["minimal_polynomial", "product"],
        expression: str | None = None,
        roots: list[str] | None = None,
        variable: str = "x",
    ) -> AlgebraicReport:
        """Minimal polynomial of an exact algebraic number, or the expanded `prod (x - a_k)`, sandboxed."""
        outcome, ms = self._run(
            "algebraic",
            {
                "action": action,
                "expression": expression,
                "roots": roots or [],
                "variable": variable,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return AlgebraicReport(status=status, action=action, message=message, duration_ms=ms)
        report = AlgebraicReport(**outcome.value)
        report.duration_ms = ms
        return report

    def galois(
        self,
        polynomial: str,
        variable: str | None = None,
        permutation: str | None = None,
        view: str = "group",
    ) -> GaloisReport:
        """Galois group over Q of a polynomial of degree at most 5, with its roots, sandboxed."""
        outcome, ms = self._run(
            "galois",
            {
                "polynomial": polynomial,
                "variable": variable,
                "permutation": permutation,
                "view": view,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return GaloisReport(status=status, message=message, duration_ms=ms)
        report = GaloisReport(**outcome.value)
        report.duration_ms = ms
        return report

    def lie_algebra(self, request: LieAlgebraInput) -> FieldToolReport:
        """Irreps of a simple Lie algebra and tensor-product decompositions, sandboxed."""
        outcome, ms = self._run("lie_algebra", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def spin_multiplets(self, request: SpinMultipletsInput) -> FieldToolReport:
        """Total-J multiplets of distinguishable spins, sandboxed."""
        outcome, ms = self._run("spin_multiplets", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def finite_probability(self, request: FiniteProbabilityInput) -> FieldToolReport:
        """Exact finite probability (Bayes table, pairing, matching, enumeration), sandboxed."""
        outcome, ms = self._run("finite_probability", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def solve_conditions(self, request: SolveConditionsInput) -> FieldToolReport:
        """Simultaneous polynomial conditions, sandboxed."""
        outcome, ms = self._run("solve_conditions", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return FieldToolReport(status=status, message=message, duration_ms=ms)
        report = FieldToolReport(**outcome.value)
        report.duration_ms = ms
        return report

    def groups(self, **args: object) -> GroupsReport:
        """Explore a concrete finite group (describe, subgroups, tables, maps, actions, Sylow), sandboxed."""
        outcome, ms = self._run("groups", {"args": args})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return GroupsReport(status=status, message=message, duration_ms=ms)
        report = GroupsReport(**outcome.value)
        report.duration_ms = ms
        return report

    def analyze_lagrangian(
        self,
        lagrangian: str,
        coordinates: list[str],
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        format: Literal["latex", "text"] = "latex",
    ) -> LagrangianReport:
        """Equations of motion and verified constants of motion of a Lagrangian, sandboxed.

        LaTeX writes velocities `\\dot{q}`; in text they are `q_dot`."""
        outcome, ms = self._run(
            "lagrangian",
            {
                "lagrangian": lagrangian,
                "coordinates": coordinates,
                "time": time,
                "assumptions": assumptions or {},
                "format": format,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return LagrangianReport(status=status, message=message, duration_ms=ms)
        report = LagrangianReport(**outcome.value)
        report.duration_ms = ms
        return report

    def routh_reduce(
        self,
        lagrangian: str,
        coordinates: list[str],
        cyclic: list[str],
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        format: Literal["latex", "text"] = "latex",
    ) -> RouthReport:
        """Routh reduction of the named cyclic coordinates: each momentum is verified conserved and held
        fixed as the symbol `p_{c}`, and the Routhian is checked against the motion of L."""
        outcome, ms = self._run(
            "routh_reduce",
            {
                "lagrangian": lagrangian,
                "coordinates": coordinates,
                "cyclic": cyclic,
                "time": time,
                "assumptions": assumptions or {},
                "format": format,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return RouthReport(status=status, message=message, duration_ms=ms)
        report = RouthReport(**outcome.value)
        report.duration_ms = ms
        return report

    def effective_potential(self, request: EffectivePotentialInput) -> EffectivePotentialReport:
        """The radial effective potential of geodesics as one verified result: the restriction to a plane is
        shown consistent, the cyclic coordinates are Routh-reduced, and the user's normalisation g(v, v) = kappa
        gives `r_dot^2 + V_eff(r) = alpha p^2`, checked against the full geodesic equations."""
        outcome, ms = self._run("effective_potential", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return EffectivePotentialReport(status=status, message=message, duration_ms=ms)
        report = EffectivePotentialReport(**outcome.value)
        report.duration_ms = ms
        return report

    def solve_recurrence(self, request: RecurrenceInput) -> RecurrenceReport:
        """A linear recurrence with constant coefficients: rsolve proposes, the recurrence iterated at sampled
        parameters decides; restrictions and the cases where the characteristic roots coincide are reported."""
        outcome, ms = self._run("solve_recurrence", {"input": request.model_dump()})
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return RecurrenceReport(status=status, message=message, duration_ms=ms)
        report = RecurrenceReport(**outcome.value)
        report.duration_ms = ms
        return report

    def expand_motion(
        self,
        lagrangian: str,
        coordinates: list[str],
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        equilibrium: dict[str, str] | None = None,
        order: int = 3,
    ) -> ExpansionReport:
        """Expand the accelerations about an equilibrium and give the linear modes (sandboxed)."""
        payload = {
            "lagrangian": lagrangian,
            "coordinates": coordinates,
            "time": time,
            "assumptions": assumptions or {},
            "equilibrium": equilibrium or {},
            "order": order,
        }
        outcome, ms = self._run("expand_motion", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return ExpansionReport(status=status, message=message, duration_ms=ms)
        report = ExpansionReport(**outcome.value)
        report.duration_ms = ms
        return report

    def perturbation_solve(
        self,
        lagrangian: str,
        coordinates: list[str],
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        small_parameter: str | None = None,
        equilibrium: str = "0",
        order: int = 2,
        compare: CompareRequest | None = None,
    ) -> PerturbationReport:
        """Poincare-Lindstedt solution of a one-degree-of-freedom oscillator (sandboxed)."""
        payload = {
            "lagrangian": lagrangian,
            "coordinates": coordinates,
            "time": time,
            "assumptions": assumptions or {},
            "small_parameter": small_parameter,
            "equilibrium": equilibrium,
            "order": order,
            "compare": compare.model_dump() if compare else None,
        }
        outcome, ms = self._run("perturbation_solve", payload)
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return PerturbationReport(status=status, message=message, duration_ms=ms)
        report = PerturbationReport(**outcome.value)
        report.duration_ms = ms
        return report

    def search_invariants(
        self,
        lagrangian: str,
        coordinates: list[str],
        angles: list[str] | None = None,
        degree: int = 2,
        power_bound: int = 3,
        harmonics: int = 1,
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        format: Literal["latex", "text"] = "latex",
    ) -> InvariantReport:
        """Search a declared family for constants of motion beyond Noether's easy cases, sandboxed."""
        outcome, ms = self._run(
            "search_invariants",
            {
                "lagrangian": lagrangian,
                "coordinates": coordinates,
                "angles": angles or [],
                "degree": degree,
                "power_bound": power_bound,
                "harmonics": harmonics,
                "time": time,
                "assumptions": assumptions or {},
                "format": format,
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return InvariantReport(status=status, message=message, duration_ms=ms)
        report = InvariantReport(**outcome.value)
        report.duration_ms = ms
        return report

    def discover_invariants(
        self,
        function: str,
        coordinates: list[str],
        system: str = "lagrangian",
        momenta: list[str] | None = None,
        angles: list[str] | None = None,
        budget: str = "standard",
        pins: Pins | None = None,
        time: str = "t",
        assumptions: dict[str, list[str]] | None = None,
        format: Literal["latex", "text"] = "latex",
    ) -> DiscoveryReport:
        """Adaptive search for conserved quantities of a Lagrangian or Hamiltonian, sandboxed."""
        seconds = (
            BUDGETS[budget].seconds * self.limits.search_time_factor
            if budget in BUDGETS
            else self.limits.timeout_seconds
        )
        outcome, ms = self._run(
            "discover_invariants",
            {
                "system": system,
                "function": function,
                "coordinates": coordinates,
                "momenta": momenta,
                "angles": angles or [],
                "budget": budget,
                "pins": pins.model_dump() if pins else None,
                "time": time,
                "assumptions": assumptions or {},
                "format": format,
            },
            timeout=seconds,
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return DiscoveryReport(status=status, message=message, duration_ms=ms)
        report = DiscoveryReport(**outcome.value)
        report.duration_ms = ms
        return report

    def dimensional_analysis(
        self,
        quantities: list[QuantitySpec],
        target: str | None = None,
        repeating: list[str] | None = None,
        candidates: list[ConstantCandidate] | None = None,
    ) -> DimensionalReport:
        """Dimensionless groups, and what is missing for the unknown, in the sandbox."""
        outcome, ms = self._run(
            "dimensional_analysis",
            {
                "quantities": [q.model_dump() for q in quantities],
                "target": target,
                "repeating": repeating or [],
                "candidates": [c.model_dump() for c in candidates or []],
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return DimensionalReport(status=status, message=message, duration_ms=ms)
        report = DimensionalReport(**outcome.value)
        report.duration_ms = ms
        return report

    def check_units(
        self, equation: str, quantities: list[QuantitySpec], unknown: list[str] | None = None
    ) -> UnitsCheckReport:
        """Dimensional consistency of an equation (LaTeX) given units of its symbols, sandboxed. The
        names in `unknown` have their dimension found from the equation (and checked)."""
        outcome, ms = self._run(
            "check_units",
            {
                "equation": equation,
                "quantities": [q.model_dump() for q in quantities],
                "unknown": list(unknown or []),
            },
        )
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return UnitsCheckReport(status=status, message=message, duration_ms=ms)
        report = UnitsCheckReport(**outcome.value)
        report.duration_ms = ms
        return report

    def integrate_motion(self, request: MotionRequest) -> MotionReport:
        """Numerical solution of a Lagrangian system (optionally a one-parameter sweep), verified, sandboxed."""
        outcome, ms = self._run("integrate_motion", request.model_dump())
        if outcome.outcome is not Outcome.OK or outcome.value is None:
            status, message = self._failure_status(outcome.outcome)
            return MotionReport(status=status, message=message, duration_ms=ms)
        report = MotionReport(**outcome.value)
        report.duration_ms = ms
        return report
