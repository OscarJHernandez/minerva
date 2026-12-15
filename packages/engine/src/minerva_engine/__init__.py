"""Minerva symbolic computation engine."""

import os as _os

# SymPy picks its integer backend when it is first imported, and python-flint (the certified backend) being
# installed would switch it to `flint`, which changes factor/solve/poly code paths and every baseline. Pinned to
# the pure-Python types before any SymPy import in this package; the sandbox child and the API do the same.
_os.environ["SYMPY_GROUND_TYPES"] = "python"

from .algebraic import AlgebraicReport
from .approx import ApproximationInput, ApproximationReport
from .claim_evidence import ClaimEvidence, SeriesEvidence, SeriesTermEvidence
from .claims import ClaimCheck, check_claim, check_claims, split_equation
from .complex_plane.models import (
    ComplexPlaneInput,
    ComplexPlaneResult,
    ComplexWindow,
    ContourSpec,
    Indent,
)
from .creative_telescoping import TelescopingInput, TelescopingResult
from .curve_motion import (
    CurveMotionCheck,
    CurveMotionInput,
    CurveMotionResult,
    CurveSpec,
    TimeEntry,
)
from .differentiate import (
    DerivativeStep,
    DerivativeVerification,
    DifferentiateResult,
    DiffVariable,
)
from .discovery import DiscoveredConstant, DiscoveryReport, Pins, SearchEvent
from .distributions.models import (
    Blocked,
    Condition,
    Diagnostics,
    DistributionEvent,
    DistributionInput,
    DistributionResult,
    DistributionStep,
    DistributionVerification,
)
from .errors import LimitError, MinervaMathError, ParseError, UnsupportedInput
from .expansion import ExpansionReport
from .galois import GaloisReport
from .geometry import GeometryInput, GeometryResult
from .groups import GroupsReport
from .hamiltonian import HamiltonianInput
from .hypothesis.common import HypothesisInput, HypothesisResult
from .independence import IndependenceReport, Relation
from .indexed.models import InstanceVerification, SumsInput, SumsResult, SumStep
from .integral_transform import (
    Disagreement,
    IntegralTransformInput,
    IntegralTransformResult,
    TransformVerification,
)
from .integrate import IntegrateResult, IntegrateVerification, QuadratureVerification
from .invariants import InvariantReport
from .lagrangian import LagrangianReport
from .latexparse import parse_latex
from .limit import LimitCheck, LimitInput, LimitResult, LimitVerification, SideResult
from .matrix import MatrixCalculusInput, MatrixCalculusResult, MatrixDecl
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
    Applicability,
    BlockedMove,
    ExpressionInput,
    FormulaReading,
    IdentitiesResult,
    IsolateResult,
    Limits,
    Reason,
    Rule,
    RuleApplication,
    RuleCondition,
    SimplifyResult,
    Solution,
    Status,
    Step,
    StepDiagnostics,
    StepResult,
    Subterm,
    TensorInput,
    TensorResult,
    TensorSpec,
    TransformChain,
    TransformResult,
    TransformStep,
    Verification,
)
from .motion import MotionReport, MotionRequest, Sweep
from .numeric.models import Counts as NumericCounts
from .numeric.models import NumericInput, NumericResult, NumericValue
from .observe import SandboxCall, current_trace_id, trace_scope
from .ode import (
    MethodSuggestion,
    OdeAnalysis,
    OdeAnalyzeInput,
    OdeCondition,
    OdeInput,
    OdeNumericInput,
    OdeNumericReport,
    OdeSolution,
    OdeSolveInput,
)
from .ode.green import BoundaryCondition, GreenFunctionInput, GreenFunctionResult
from .operation_evidence import OperationEvidence
from .ops import apply_rule, parse_expression, verify_rule
from .pde.models import PdeInput, PdeResult
from .perturbation import CompareRequest, PerturbationReport
from .pi_groups import (
    ConstantCandidate,
    ConstantSuggestion,
    DimensionalReport,
    QuantitySpec,
    UnitsCheckReport,
)
from .plot.models import PlotContourIn, PlotCurveIn, PlotInput, PlotResult, PlotWindow
from .point_evidence import PointEvidence
from .series import SeriesResult, SeriesTerm, SeriesVerification
from .service import Engine
from .solve import SolveReport
from .statmech.models import StatMechInput, StatMechResult
from .stats.lda import LdaInput, LdaResult
from .stats.linear_gaussian_models import LinearGaussianInput, LinearGaussianResult
from .stats.logistic_regression_models import LogisticRegressionInput, LogisticRegressionResult
from .stats.markov import MarkovInput
from .stats.models import (
    ExpectationInput,
    ExpectationResult,
    PmfVerification,
    StatModelInput,
    StatModelResult,
)
from .stats.mvn_models import MvnCheck, MvnInput, MvnResult
from .stats.poisson_counts import PoissonCountsInput, PoissonTerm
from .stats.transform import TransformInput
from .textparse import parse_text
from .variational import EndpointCondition, VariationInput, VariationReport
from .vector import FieldDecl, VectorInput, VectorResult

__all__ = [
    "AlgebraicReport",
    "Applicability",
    "ApproximationInput",
    "ApproximationReport",
    "BayesianComputationInput",
    "BayesianComputationResult",
    "Blocked",
    "BlockedMove",
    "BoundaryCondition",
    "CausalInferenceInput",
    "CausalInferenceResult",
    "ClaimCheck",
    "ClaimEvidence",
    "ClassifierInput",
    "ClassifierResult",
    "CompareRequest",
    "ComplexPlaneInput",
    "ComplexPlaneResult",
    "ComplexWindow",
    "Condition",
    "ConstantCandidate",
    "ConstantSuggestion",
    "ContourSpec",
    "CurveMotionCheck",
    "CurveMotionInput",
    "CurveMotionResult",
    "CurveSpec",
    "DerivativeStep",
    "DerivativeVerification",
    "Diagnostics",
    "DiffVariable",
    "DifferentiateResult",
    "DimensionalReport",
    "Disagreement",
    "DiscoveredConstant",
    "DiscoveryReport",
    "DistributionEvent",
    "DistributionInput",
    "DistributionResult",
    "DistributionStep",
    "DistributionVerification",
    "EndpointCondition",
    "Engine",
    "ExpansionReport",
    "ExpectationInput",
    "ExpectationResult",
    "ExpressionInput",
    "FieldDecl",
    "FormulaReading",
    "GaloisReport",
    "GeometryInput",
    "GeometryResult",
    "GreenFunctionInput",
    "GreenFunctionResult",
    "GroupsReport",
    "HamiltonianInput",
    "HypothesisInput",
    "HypothesisResult",
    "IdentitiesResult",
    "Indent",
    "IndependenceReport",
    "InformationInput",
    "InformationResult",
    "InstanceVerification",
    "IntegralTransformInput",
    "IntegralTransformResult",
    "IntegrateResult",
    "IntegrateVerification",
    "InvariantReport",
    "IsolateResult",
    "LagrangianReport",
    "LdaInput",
    "LdaResult",
    "LimitCheck",
    "LimitError",
    "LimitInput",
    "LimitResult",
    "LimitVerification",
    "Limits",
    "LinearAlgebraInput",
    "LinearAlgebraResult",
    "LinearGaussianInput",
    "LinearGaussianResult",
    "LogisticRegressionInput",
    "LogisticRegressionResult",
    "MarkovInput",
    "MatrixCalculusInput",
    "MatrixCalculusResult",
    "MatrixDecl",
    "MethodSuggestion",
    "MinervaMathError",
    "MotionReport",
    "MotionRequest",
    "MvnCheck",
    "MvnInput",
    "MvnResult",
    "NeuralNetworkInput",
    "NeuralNetworkResult",
    "NumericCounts",
    "NumericInput",
    "NumericResult",
    "NumericValue",
    "OdeAnalysis",
    "OdeAnalyzeInput",
    "OdeCondition",
    "OdeInput",
    "OdeNumericInput",
    "OdeNumericReport",
    "OdeSolution",
    "OdeSolveInput",
    "OperationEvidence",
    "OptimisationInput",
    "OptimisationResult",
    "ParseError",
    "PdeInput",
    "PdeResult",
    "PerturbationReport",
    "Pins",
    "PlotContourIn",
    "PlotCurveIn",
    "PlotInput",
    "PlotResult",
    "PlotWindow",
    "PmfVerification",
    "PointEvidence",
    "PoissonCountsInput",
    "PoissonTerm",
    "QuadratureVerification",
    "QuantitySpec",
    "RankingInput",
    "RankingResult",
    "Reason",
    "Relation",
    "Rule",
    "RuleApplication",
    "RuleCondition",
    "SandboxCall",
    "SearchEvent",
    "SeriesEvidence",
    "SeriesResult",
    "SeriesTerm",
    "SeriesTermEvidence",
    "SeriesVerification",
    "SideResult",
    "SimplifyResult",
    "Solution",
    "SolveReport",
    "StatMechInput",
    "StatMechResult",
    "StatModelInput",
    "StatModelResult",
    "Status",
    "Step",
    "StepDiagnostics",
    "StepResult",
    "Subterm",
    "SumStep",
    "SumsInput",
    "SumsResult",
    "Sweep",
    "TelescopingInput",
    "TelescopingResult",
    "TensorInput",
    "TensorResult",
    "TensorSpec",
    "TimeEntry",
    "TimeSeriesInput",
    "TimeSeriesResult",
    "TransformChain",
    "TransformInput",
    "TransformResult",
    "TransformStep",
    "TransformVerification",
    "TransformerInput",
    "TransformerResult",
    "TreeEnsembleInput",
    "TreeEnsembleResult",
    "UnitsCheckReport",
    "UnsupportedInput",
    "VariationInput",
    "VariationReport",
    "VectorInput",
    "VectorResult",
    "Verification",
    "apply_rule",
    "check_claim",
    "check_claims",
    "current_trace_id",
    "parse_expression",
    "parse_latex",
    "parse_text",
    "split_equation",
    "trace_scope",
    "verify_rule",
]
