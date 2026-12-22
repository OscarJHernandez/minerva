"""Computation endpoints (authenticated). Each runs inside the engine sandbox."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from minerva_engine import (
    Applicability,
    ApproximationInput,
    ApproximationReport,
    BayesianComputationInput,
    BayesianComputationResult,
    CausalInferenceInput,
    CausalInferenceResult,
    ClassifierInput,
    ClassifierResult,
    ComplexPlaneInput,
    ComplexPlaneResult,
    CurveMotionInput,
    CurveMotionResult,
    DifferentiateResult,
    DiscoveryReport,
    DistributionInput,
    DistributionResult,
    ExpectationInput,
    ExpectationResult,
    ExpressionInput,
    GeometryInput,
    GeometryResult,
    GreenFunctionInput,
    GreenFunctionResult,
    HypothesisInput,
    HypothesisResult,
    InformationInput,
    InformationResult,
    IntegralTransformInput,
    IntegralTransformResult,
    IntegrateResult,
    IsolateResult,
    LdaInput,
    LdaResult,
    LimitInput,
    LimitResult,
    LinearAlgebraInput,
    LinearAlgebraResult,
    LinearGaussianInput,
    LinearGaussianResult,
    LogisticRegressionInput,
    LogisticRegressionResult,
    MatrixCalculusInput,
    MatrixCalculusResult,
    MvnInput,
    MvnResult,
    NeuralNetworkInput,
    NeuralNetworkResult,
    OdeAnalysis,
    OdeAnalyzeInput,
    OdeInput,
    OdeNumericInput,
    OdeNumericReport,
    OdeSolution,
    OdeSolveInput,
    OptimisationInput,
    OptimisationResult,
    PdeInput,
    PdeResult,
    PlotInput,
    PlotResult,
    PoissonCountsInput,
    RankingInput,
    RankingResult,
    SeriesResult,
    StatMechInput,
    StatMechResult,
    StatModelInput,
    StatModelResult,
    Status,
    StepResult,
    SumsInput,
    SumsResult,
    TelescopingInput,
    TelescopingResult,
    TensorInput,
    TensorResult,
    TimeSeriesInput,
    TimeSeriesResult,
    TransformerInput,
    TransformerResult,
    TreeEnsembleInput,
    TreeEnsembleResult,
    VariationInput,
    VariationReport,
    VectorInput,
    VectorResult,
    Verification,
    trace_scope,
)
from minerva_engine.equation_step import EquationStepResult
from minerva_engine.field_quantization import FieldQuantizationInput
from minerva_engine.field_report import FieldToolReport
from minerva_engine.formula_check import FormulaCheckInput
from minerva_engine.four_vectors import FourVectorsInput
from minerva_engine.free_field_kernel import FreeFieldKernelInput
from minerva_engine.gaussian_functional import GaussianFunctionalInput
from minerva_engine.hamiltonian import HamiltonianInput
from minerva_engine.inequality_check import DomainInterval, InequalityResult
from minerva_engine.models import ExpressionInspection, UnmetCondition
from minerva_engine.perturbation_series.models import PerturbationSeriesInput
from minerva_engine.qft.diagrams import FeynmanDiagramsInput
from minerva_engine.qft.dirac_algebra import DiracAlgebraInput
from minerva_engine.qft.nuclear import NuclearForcesInput
from minerva_engine.quantum.operators import QuantumOperatorsInput
from minerva_engine.quantum.perturbation import QuantumPerturbationInput
from minerva_engine.quantum.wkb import WkbInput
from minerva_engine.recurrence import RecurrenceInput, RecurrenceReport
from minerva_engine.spacetime import SpacetimeInput, SpacetimeReport
from minerva_engine.stats.markov import MarkovInput
from minerva_engine.stats.transform import TransformInput
from minerva_engine.stochastic_process import StochasticProcessInput
from minerva_engine.trajectory import TrajectoryInput
from minerva_engine.unit_conversion import ConvertUnitsInput
from minerva_engine.vector import Premise
from minerva_knowledge.identities import (
    EntrySummary,
    FindIdentitiesResponse,
    TransformResponse,
    find_identities,
    resolve_premise_ids,
    simplify_expression,
    summarize,
    vector_identity_rules,
)
from pydantic import BaseModel, Field
from sqlalchemy import select

from .approximation_log import log_approximation
from .db import Calculation, ChatMessage, Conversation, Derivation, utcnow
from .deps import DbDep, EngineDep, KbDep, LimiterDep, SettingsDep, UserDep
from .diagnostics import log_distribution, log_statmech
from .geometry_log import log_geometry
from .logging import get_logger
from .ode_log import log_ode
from .schemas import (
    ApplyIdentityRequest,
    ApproximationRequest,
    ChatResultSource,
    ConservedRequest,
    DifferentiateRequest,
    DistributionRequest,
    ExpectationRequest,
    GeometryRequest,
    IdentitiesRequest,
    IntegrateRequest,
    IsolateRequest,
    Linked,
    Links,
    MatrixCalculusRequest,
    OdeAnalyzeRequest,
    OdeNumericRequest,
    OdeRequest,
    OdeSolveRequest,
    RewriteRequest,
    SeriesRequest,
    SimplifyRequest,
    StatisticsRequest,
    StatMechRequest,
    SubstituteRequest,
    SubtermsRequest,
    SumsRequest,
    VariationRequest,
    VectorRequest,
)
from .search_log import log_search_events
from .telescoping_log import log_telescoping
from .variation_log import log_variation
from .vector_log import log_vector

router = APIRouter(prefix="/v1/compute", tags=["compute"])
log = get_logger()


class SimplifyResponse(TransformResponse):
    calculation_id: uuid.UUID | None = None


class DifferentiateResponse(DifferentiateResult):
    calculation_id: uuid.UUID | None = None


class SeriesResponse(SeriesResult):
    calculation_id: uuid.UUID | None = None


class IntegrateResponse(IntegrateResult):
    calculation_id: uuid.UUID | None = None


class MatrixCalculusResponse(MatrixCalculusResult):
    calculation_id: uuid.UUID | None = None


class GeometryResponse(GeometryResult):
    calculation_id: uuid.UUID | None = None


class VectorResponse(VectorResult):
    calculation_id: uuid.UUID | None = None


class VariationResponse(VariationReport):
    calculation_id: uuid.UUID | None = None


class DistributionResponse(DistributionResult):
    calculation_id: uuid.UUID | None = None


class OdeAnalysisResponse(OdeAnalysis):
    calculation_id: uuid.UUID | None = None


class OdeSolutionResponse(OdeSolution):
    calculation_id: uuid.UUID | None = None


class OdeNumericResponse(OdeNumericReport):
    calculation_id: uuid.UUID | None = None


class SumsResponse(SumsResult):
    calculation_id: uuid.UUID | None = None


class ExpectationResponse(ExpectationResult):
    calculation_id: uuid.UUID | None = None


class StatisticsResponse(StatModelResult):
    calculation_id: uuid.UUID | None = None


class IdentitiesResponse(FindIdentitiesResponse):
    calculation_id: uuid.UUID | None = None


def _guard(user: UserDep, limiter: LimiterDep, settings: SettingsDep, body_len: int) -> None:
    if body_len > settings.max_input_chars:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Input is too long.")
    if not limiter.allow(f"compute:{user.id}", settings.compute_rate_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests; slow down.")


def _expr(body: ExpressionInput) -> ExpressionInput:
    """Only the expression fields: request extras (save, links, parameters) stay out of the engine."""
    return ExpressionInput(input=body.input, format=body.format, assumptions=body.assumptions)


def _chat_result(db: DbDep, user: UserDep, source: ChatResultSource) -> dict[str, Any]:
    conversation = db.get(Conversation, source.conversation_id)
    if conversation is None or conversation.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Result not found.")
    messages = db.scalars(
        select(ChatMessage).where(
            ChatMessage.conversation_id == conversation.id,
            ChatMessage.role == "assistant",
        )
    )
    for message in messages:
        for block in message.content.get("blocks", []):
            card = block.get("card") or {}
            if card.get("id") != source.card_id or card.get("type") not in {
                "simplify",
                "differentiate",
                "series",
                "integrate",
            }:
                continue
            data = card.get("data") or {}
            if (
                data.get("status") in {"ok", "unchanged"}
                and data.get("result_text")
                and "assumptions" in (data.get("original_request") or {})
            ):
                return {**data, "operation": card["type"]}
    raise HTTPException(status.HTTP_404_NOT_FOUND, "Result not found.")


@router.post("/chat-result")
def read_chat_result(source: ChatResultSource, user: UserDep, db: DbDep) -> dict[str, Any]:
    return _chat_result(db, user, source)


def _check_links(db: DbDep, user: UserDep, body: Links) -> None:
    """A step may only join the user's own derivation and continue one of its own steps."""
    if body.chat_source is not None:
        result = _chat_result(db, user, body.chat_source)
        if (
            body.parent_id is not None
            or not isinstance(body, ExpressionInput)
            or body.format != "text"
            or body.input != result["result_text"]
            or body.assumptions != result["original_request"]["assumptions"]
        ):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Chat result context changed."
            )
    if not body.save:
        return
    if body.derivation_id is None:
        if body.parent_id is not None:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "A parent needs a derivation."
            )
        return
    derivation = db.get(Derivation, body.derivation_id)
    if derivation is None or derivation.user_id != user.id or derivation.deleted_at is not None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    if body.parent_id is not None:
        parent = db.get(Calculation, body.parent_id)
        if (
            parent is None
            or parent.user_id != user.id
            or parent.derivation_id != derivation.id
            or parent.deleted_at is not None
        ):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "The step to continue from is not in this derivation.",
            )


class ContinuationDomain(BaseModel):
    restrictions_latex: list[str] = Field(default_factory=list)
    restrictions_complete: bool = True


def _parent_domain(db: DbDep, user: UserDep, links: Links) -> ContinuationDomain:
    if links.chat_source is not None:
        data = _chat_result(db, user, links.chat_source)
        return ContinuationDomain(
            restrictions_latex=(data.get("restrictions_latex") or [])
            + (data.get("conditions_latex") or []),
            restrictions_complete=data.get("restrictions_complete", True),
        )
    if not links.save or links.parent_id is None:
        return ContinuationDomain()
    parent = db.get(Calculation, links.parent_id)
    if (
        parent is None
        or parent.user_id != user.id
        or parent.derivation_id != links.derivation_id
        or parent.deleted_at is not None
    ):
        return ContinuationDomain()
    prior = ContinuationDomain.model_validate(parent.result.get("inherited_domain") or {})
    solution_conditions: list[str] = []
    if parent.operation == "isolate":
        solutions = parent.result.get("solutions") or []
        selected = [
            solution
            for solution in solutions
            if isinstance(links, ExpressionInput)
            and links.format == "text"
            and links.input == solution.get("text")
        ]
        for solution in selected or solutions:
            solution_conditions.extend(solution.get("conditions_latex") or [])
    return ContinuationDomain(
        restrictions_latex=list(
            dict.fromkeys(
                prior.restrictions_latex
                + (parent.result.get("restrictions_latex") or [])
                + (parent.result.get("conditions_latex") or [])
                + solution_conditions
            )
        ),
        restrictions_complete=prior.restrictions_complete
        and parent.result.get("restrictions_complete", True),
    )


def _guard_continuation_domain(db: DbDep, user: UserDep, links: Links) -> None:
    domain = _parent_domain(db, user, links)
    if domain.restrictions_latex or not domain.restrictions_complete:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "This operation cannot enforce the source result's domain restrictions.",
        )


def _save(
    db: DbDep,
    user: UserDep,
    operation: str,
    req: Linked,
    status_value: str,
    result: dict[str, Any],
) -> uuid.UUID:
    return _save_row(
        db,
        user,
        operation,
        req.input,
        req.format,
        req.assumptions,
        req,
        status_value,
        {
            **result,
            "original_request": req.model_dump(
                mode="json", exclude={"save", "derivation_id", "parent_id", "chat_source"}
            ),
        },
    )


def _save_row(
    db: DbDep,
    user: UserDep,
    operation: str,
    input_text: str,
    input_format: str,
    assumptions: dict[str, Any],
    links: Links,
    status_value: str,
    result: dict[str, Any],
) -> uuid.UUID:
    row = Calculation(
        user_id=user.id,
        operation=operation,
        input_text=input_text,
        input_format=input_format,
        assumptions=assumptions,
        status=status_value,
        result={
            **result,
            "inherited_domain": _parent_domain(db, user, links).model_dump(mode="json"),
            **(
                {"chat_source": links.chat_source.model_dump(mode="json")}
                if links.chat_source
                else {}
            ),
        }
        if links.parent_id or links.chat_source
        else result,
        derivation_id=links.derivation_id,
        parent_id=links.parent_id,
    )
    db.add(row)
    if links.derivation_id is not None:
        derivation = db.get(Derivation, links.derivation_id)
        if derivation is not None:
            derivation.updated_at = utcnow()
    db.commit()
    return row.id


class InspectRequest(ExpressionInput):
    target: Literal["latex", "text"] | None = None


@router.post("/inspect", response_model=ExpressionInspection)
def inspect_expression(
    body: InspectRequest,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ExpressionInspection:
    if len(body.input) > settings.max_input_chars:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Input is too long.")
    if not limiter.allow(f"inspect:{user.id}", settings.compute_rate_per_minute):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests; slow down.")
    return engine.inspect_expression(_expr(body), body.target)


@router.post("/simplify", response_model=SimplifyResponse)
def simplify(
    body: SimplifyRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> SimplifyResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    result = simplify_expression(kb, engine, _expr(body), body.goal, body.target)
    log.info(
        "compute",
        operation="simplify",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    out = SimplifyResponse(**result.model_dump())
    if body.save:
        out.calculation_id = _save(
            db, user, "simplify", body, result.status.value, result.model_dump(mode="json")
        )
    return out


@router.post("/differentiate", response_model=DifferentiateResponse)
def differentiate(
    body: DifferentiateRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> DifferentiateResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    expression = _expr(body)
    result = engine.differentiate(expression, body.variables)
    log.info(
        "compute",
        operation="differentiate",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    out = DifferentiateResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["variables"] = [v.model_dump() for v in body.variables]  # kept even on failure
        out.calculation_id = _save(db, user, "differentiate", body, result.status.value, saved)
    return out


@router.post("/series", response_model=SeriesResponse)
def series(
    body: SeriesRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> SeriesResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    expression = _expr(body)
    result = engine.series(expression, body.variable, body.point, body.order)
    log.info(
        "compute",
        operation="series",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    out = SeriesResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # Kept even on failure, so history can show what was asked.
        saved.update(variable=body.variable, point_requested=body.point, order=body.order)
        out.calculation_id = _save(db, user, "series", body, result.status.value, saved)
    return out


@router.post("/integrate", response_model=IntegrateResponse)
def integrate(
    body: IntegrateRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> IntegrateResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    expression = _expr(body)
    result = engine.integrate(
        expression,
        body.variable,
        body.lower,
        body.upper,
        body.strategy,
        body.parameter,
        kind=body.kind,
        target=body.target,
        verdict_only=body.convergence_only,
    )
    log.info(
        "compute",
        operation="integrate",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    out = IntegrateResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["variable"] = body.variable  # kept even on failure
        out.calculation_id = _save(db, user, "integrate", body, result.status.value, saved)
    return out


def _matrix_log_fields(result: MatrixCalculusResult, trace_id: str | None) -> dict[str, Any]:
    """Counters and enums from the diagnostics: never names, entries, expressions or bounds."""
    d = result.diagnostics
    if d is None:
        return {"trace_id": trace_id}
    verify = sum(s.ms for s in d.stages if s.name.startswith("verify"))
    fields: dict[str, Any] = {
        "trace_id": d.trace_id or trace_id,
        "matrix_method": d.method,
        "result_kind": result.result_kind,
        "commutation": d.commutation,
        "verify_ms": int(verify),
        "reason": d.failure_reason,
    }
    return {k: v for k, v in fields.items() if v is not None}


@router.post("/matrix", response_model=MatrixCalculusResponse)
def matrix_calculus(
    body: MatrixCalculusRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
    request: Request,
) -> MatrixCalculusResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    expression = ExpressionInput(input=body.input, format=body.format, assumptions=body.assumptions)
    trace_id = str(getattr(request.state, "request_id", "")) or None
    engine_request = MatrixCalculusInput(
        expression=expression,
        matrices=body.matrices,
        commuting=body.commuting,
        invertible=body.invertible,
        self_commuting=body.self_commuting,
        action=body.action,
        variable=body.variable,
        lower=body.lower,
        upper=body.upper,
        candidate=body.candidate,
        definitions=body.definitions,
        trace_id=trace_id,
    )
    result = engine.matrix_calculus(engine_request)
    log.info(
        "compute",
        operation="matrix_calculus",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
        **_matrix_log_fields(result, trace_id),
    )
    out = MatrixCalculusResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # the declarations are kept (even on failure) so that the workbench can restore the form
        saved["request"] = engine_request.model_dump(
            mode="json", exclude={"expression", "trace_id"}
        )
        out.calculation_id = _save(db, user, "matrix_calculus", body, result.status.value, saved)
    return out


@router.post("/conserved", response_model=DiscoveryReport)
def conserved_quantities(
    body: ConservedRequest,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> DiscoveryReport:
    """Adaptive search for conserved quantities. Not saved as a workbench step: the report is returned."""
    _guard(user, limiter, settings, len(body.function))
    report = engine.discover_invariants(
        body.function,
        body.coordinates,
        body.system,
        body.momenta,
        body.angles,
        body.budget,
        body.pins,
        body.time,
        body.assumptions,
    )
    log_search_events(report.events)
    log.info(
        "compute",
        operation="discover_invariants",
        status=report.status.value,
        duration_ms=report.duration_ms,
        user_id=str(user.id),
    )
    return report


@router.post("/telescoping", response_model=TelescopingResult)
def telescoping(
    body: TelescopingInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> TelescopingResult:
    """Creative telescoping of a parameterised integral: a proved relation L f = dG/dx, the ODE it
    gives for the integral, and the value only if every condition and independent check agree.
    Not saved as a workbench step: the result is returned."""
    _guard(user, limiter, settings, len(body.input))
    result = engine.creative_telescoping(body)
    log.info(
        "compute",
        operation="creative_telescoping",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    log_telescoping(result)
    return result


def _finish_field_compute(
    operation: str, result: FieldToolReport, user: UserDep
) -> FieldToolReport:
    log.info(
        "compute",
        operation=operation,
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    return result


@router.post("/stochastic-process", response_model=FieldToolReport)
def stochastic_process(
    body: StochasticProcessInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("stochastic_process", engine.stochastic_process(body), user)


@router.post("/field-quantization", response_model=FieldToolReport)
def field_quantization(
    body: FieldQuantizationInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("field_quantization", engine.field_quantization(body), user)


@router.post("/gaussian-functional", response_model=FieldToolReport)
def gaussian_functional(
    body: GaussianFunctionalInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("gaussian_functional", engine.gaussian_functional(body), user)


@router.post("/feynman-diagrams", response_model=FieldToolReport)
def feynman_diagrams(
    body: FeynmanDiagramsInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("feynman_diagrams", engine.feynman_diagrams(body), user)


@router.post("/nuclear-forces", response_model=FieldToolReport)
def nuclear_forces(
    body: NuclearForcesInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("nuclear_forces", engine.nuclear_forces(body), user)


@router.post("/free-field-kernel", response_model=FieldToolReport)
def free_field_kernel(
    body: FreeFieldKernelInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    return _finish_field_compute("free_field_kernel", engine.free_field_kernel(body), user)


@router.post("/markov-chain", response_model=FieldToolReport)
def markov_chain(
    body: MarkovInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("markov_chain", engine.markov_chain(body), user)


@router.post("/hamiltonian-mechanics", response_model=FieldToolReport)
def hamiltonian_mechanics(
    body: HamiltonianInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Hamilton's equations, Legendre transforms, Poisson brackets, canonical maps and action-angle variables."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("hamiltonian_mechanics", engine.hamiltonian_mechanics(body), user)


@router.post("/quantum-operators", response_model=FieldToolReport)
def quantum_operators(
    body: QuantumOperatorsInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Commutators, ladder operators, angular momentum, spin and Clebsch-Gordan coefficients, each checked."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("quantum_operators", engine.quantum_operators(body), user)


@router.post("/convert-units", response_model=FieldToolReport)
def convert_units(
    body: ConvertUnitsInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Unit conversion with exact factors; natural units only with a convention the caller chose."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("convert_units", engine.convert_units(body), user)


@router.post("/check-formula", response_model=FieldToolReport)
def check_formula(
    body: FormulaCheckInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """A formula against its stated units and limiting cases: consistent, or which check failed."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("check_formula", engine.check_formula(body), user)


@router.post("/four-vectors", response_model=FieldToolReport)
def four_vectors(
    body: FourVectorsInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Boosts, Wigner-Thomas rotation, invariants, Mandelstam variables, decays and thresholds, each checked."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("four_vectors", engine.four_vectors(body), user)


@router.post("/perturbation-series", response_model=FieldToolReport)
def perturbation_series(
    body: PerturbationSeriesInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """The perturbation series of equations of motion, order by order: equations, solutions, or a check of the user's terms."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("perturbation_series", engine.perturbation_series(body), user)


@router.post("/trajectory", response_model=FieldToolReport)
def check_trajectory(
    body: TrajectoryInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """The user's paths put into a Lagrangian or a Hamiltonian: equations of motion, energy, action, comparison."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("check_trajectory", engine.check_trajectory(body), user)


@router.post("/quantum-perturbation", response_model=FieldToolReport)
def quantum_perturbation(
    body: QuantumPerturbationInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Rayleigh-Schroedinger and first-order time-dependent perturbation theory, checked against the full problem."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("quantum_perturbation", engine.quantum_perturbation(body), user)


@router.post("/dirac-algebra", response_model=FieldToolReport)
def dirac_algebra(
    body: DiracAlgebraInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """Gamma-matrix algebra, spinors, tree-level |M|^2 and one-loop integrals, each checked by an independent route."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("dirac_algebra", engine.dirac_algebra(body), user)


@router.post("/wkb", response_model=FieldToolReport)
def wkb(
    body: WkbInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    """WKB quantization, tunneling exponent and wavefunction of a one-dimensional potential, each checked."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    return _finish_field_compute("wkb", engine.wkb(body), user)


@router.post("/spacetime-kinematics", response_model=SpacetimeReport)
def spacetime_kinematics(
    body: SpacetimeInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> SpacetimeReport:
    """Transform collinear events and verify inertial clock readings and equal-time separations."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(mode="json")))
    result = engine.spacetime_kinematics(body)
    _finish_field_compute("spacetime_kinematics", result, user)
    return result


def _geometry_length(body: GeometryRequest) -> int:
    cells = [c for row in body.metric for c in row]
    if body.tensor is not None:
        cells += body.tensor.components
    return max((len(c) for c in cells), default=0)


@router.post("/geometry", response_model=GeometryResponse)
def geometry(
    body: GeometryRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> GeometryResponse:
    """Metric, connection, curvature, geodesics and tensor operations in explicit coordinates.

    The whole geometry is part of the request, so repeating it with other quantities reuses the same
    problem. Each quantity is returned only if its independent numerical check passed."""
    _guard(user, limiter, settings, _geometry_length(body))
    _check_links(db, user, body)
    request = GeometryInput(**body.model_dump(exclude=set(Links.model_fields)))
    result = engine.geometry(request)
    log.info(
        "compute",
        operation="geometry",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    log_geometry(result)
    out = GeometryResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # the whole problem is kept (even on failure) so that the workbench can restore the form
        saved["request"] = request.model_dump(mode="json")
        label = f"metric in ({', '.join(request.coordinates)})"
        out.calculation_id = _save_row(
            db, user, "geometry", label, request.format, request.assumptions, body,
            result.status.value, saved,
        )  # fmt: skip
    return out


@router.post("/vector", response_model=VectorResponse)
def vector(
    body: VectorRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> VectorResponse:
    """Gradient, divergence, curl, Laplacian and products of declared fields; Jacobians and
    conversions between Cartesian, cylindrical and spherical coordinates.

    The declarations are part of the request, so repeating it with another expression reuses the same
    problem. A result is returned only if the independent numerical check passed."""
    _guard(user, limiter, settings, len(body.expression))
    _check_links(db, user, body)
    # The identities come from the handbook, never from the request: a client cannot cite its own rule.
    request = VectorInput(**body.model_dump(exclude={*Links.model_fields, "rules", "premise_ids"}))
    if body.premise_ids:
        try:
            chosen = resolve_premise_ids(kb, body.premise_ids)
        except KeyError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "That is not an adoptable field equation."
            ) from exc
        request = request.model_copy(
            update={
                "premises": [
                    *request.premises,
                    *[Premise(equation=o.equation, label=o.title) for o in chosen],
                ]
            }
        )
    if request.action in ("identities", "apply_identity", "derive", "em_derive"):
        request = request.model_copy(update={"rules": vector_identity_rules(kb)})
    result = engine.vector_calculus(request)
    log_vector(result)
    out = VectorResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # the whole problem is kept (even on failure) so that the workbench can restore the form
        saved["request"] = request.model_dump(mode="json", exclude={"rules"})
        out.calculation_id = _save_row(
            db, user, "vector", request.expression or request.action, request.format,
            request.assumptions, body, result.status.value, saved,
        )  # fmt: skip
    return out


def _variation_length(body: VariationRequest) -> int:
    texts = [
        body.integrand,
        body.lower_term or "",
        body.upper_term or "",
        *body.definitions.values(),
    ]
    for path in body.paths:
        texts += path.analytic.values()
    for spec in body.perturbations:
        texts += spec.expressions.values()
    return max((len(t) for t in texts), default=0)


@router.post("/variation", response_model=VariationResponse)
def variation(
    body: VariationRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> VariationResponse:
    """First and second variations, Euler-Lagrange equations with boundary terms, action values,
    finite-difference verification and stationary paths of a functional of several functions.

    The whole functional is part of the request, so repeating it with another action reuses the same
    problem. A result is returned only if its independent numerical checks passed."""
    _guard(user, limiter, settings, _variation_length(body))
    _check_links(db, user, body)
    request = VariationInput(**body.model_dump(exclude=set(Links.model_fields)))
    result = engine.variation(request)
    log.info(
        "compute",
        operation="variation",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    log_variation(result)
    out = VariationResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # the whole functional is kept (even on failure) so that the workbench can restore the form
        saved["request"] = request.model_dump(mode="json")
        out.calculation_id = _save_row(
            db, user, "variation", request.integrand, request.format, request.assumptions, body,
            result.status.value, saved,
        )  # fmt: skip
    return out


class ApproximationResponse(ApproximationReport):
    calculation_id: uuid.UUID | None = None


@router.post("/approximation", response_model=ApproximationResponse)
def approximation(
    body: ApproximationRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ApproximationResponse:
    """Approximate an expression or number by the chosen method (or `auto`): Taylor, Laurent, asymptotic,
    perturbation, Pade, Chebyshev, Legendre, Fourier, piecewise, continued fractions, Euler-Maclaurin, ...

    A result is returned only if a check that does not use the route that built it agreed. Errors are
    measured on sampled points and are not bounds. The whole request is saved so that the workbench can
    restore it."""
    _guard(user, limiter, settings, _longest_text(body.model_dump(exclude=set(Links.model_fields))))
    _check_links(db, user, body)
    request = ApproximationInput(**body.model_dump(exclude=set(Links.model_fields)))
    result = engine.approximation(request)
    log.info(
        "compute",
        operation="approximation",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    log_approximation(result)
    out = ApproximationResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["request"] = request.model_dump(mode="json")
        out.calculation_id = _save_row(
            db, user, "approximation", request.input, request.format, request.assumptions, body,
            result.status.value, saved,
        )  # fmt: skip
    return out


class StatMechResponse(StatMechResult):
    calculation_id: uuid.UUID | None = None


def _longest_text(value: Any) -> int:
    """Length of the longest free-text field anywhere in a request."""
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return max((_longest_text(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return max((_longest_text(v) for v in value), default=0)
    return 0


@router.post("/statmech", response_model=StatMechResponse)
def statmech(
    body: StatMechRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StatMechResponse:
    """Statistical mechanics of an explicit system: partition function, thermodynamic derivations,
    thermal averages and numerical evaluation.

    The whole problem is part of the request, so repeating it with another action reuses it. Every
    result is returned only if an independent numerical evaluation agreed."""
    request = StatMechInput(**body.model_dump(exclude=set(Links.model_fields)))
    _guard(user, limiter, settings, _longest_text(request.model_dump()))
    _check_links(db, user, body)
    result = engine.statmech(request)
    log.info(
        "compute",
        operation="statmech",
        status=result.status.value,
        duration_ms=result.duration_ms,
        reason=result.reason,
        user_id=str(user.id),
    )
    log_statmech(result, request.system.kind, str(user.id))
    out = StatMechResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # the whole problem is kept (even on failure) so that the workbench can restore the form
        saved["request"] = request.model_dump(mode="json")
        out.calculation_id = _save_row(
            db, user, "statmech", f"{request.system.kind} ({request.action})", request.format,
            request.assumptions, body, result.status.value, saved,
        )  # fmt: skip
    return out


@router.post("/distribution", response_model=DistributionResponse)
def distribution(
    body: DistributionRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> DistributionResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    request = DistributionInput(
        expression=_expr(body),
        action=body.action,
        variable=body.variable,
        lower=body.lower,
        upper=body.upper,
        endpoint=body.endpoint,
        notation=body.notation,
    )
    result = engine.distribution(request)
    log.info(
        "compute",
        operation="distribution",
        status=result.status.value,
        duration_ms=result.duration_ms,
        reason=result.reason,
        user_id=str(user.id),
    )
    log_distribution(result, str(user.id))
    out = DistributionResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        # Kept even on failure, so the workbench can restore the form.
        saved["request"] = request.model_dump(mode="json", exclude={"expression"})
        out.calculation_id = _save(db, user, "distribution", body, result.status.value, saved)
    return out


def _log(operation: str, result: Any, user: UserDep) -> None:
    """Statuses, durations and enumerated reasons only: never an expression, a name or a number."""
    log.info(
        "compute",
        operation=operation,
        status=result.status.value,
        duration_ms=result.duration_ms,
        reason=getattr(result, "reason", None),
        user_id=str(user.id),
    )


@router.post("/sums", response_model=SumsResponse)
def sums(
    body: SumsRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> SumsResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    request = SumsInput(
        expression=_expr(body), action=body.action, variable=body.variable, candidate=body.candidate
    )
    result = engine.sums(request)
    _log("sums", result, user)
    out = SumsResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["request"] = request.model_dump(mode="json", exclude={"expression"})
        out.calculation_id = _save(db, user, "sums", body, result.status.value, saved)
    return out


@router.post("/expectation", response_model=ExpectationResponse)
def expectation(
    body: ExpectationRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ExpectationResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    request = ExpectationInput(
        expression=_expr(body),
        random=body.random,
        independent=body.independent,
        action=body.action,
        candidate=body.candidate,
    )
    result = engine.expectation(request)
    _log("expectation", result, user)
    out = ExpectationResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["request"] = request.model_dump(mode="json", exclude={"expression"})
        out.calculation_id = _save(db, user, "expectation", body, result.status.value, saved)
    return out


@router.post("/statistics", response_model=StatisticsResponse)
def statistics(
    body: StatisticsRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StatisticsResponse:
    _guard(user, limiter, settings, _model_length(body))
    _check_links(db, user, body)
    request = StatModelInput(
        **body.model_dump(exclude={"save", "derivation_id", "parent_id", "chat_source"})
    )
    result = engine.statistical_model(request)
    _log("statistical_model", result, user)
    out = StatisticsResponse(**result.model_dump())
    if body.save:
        saved = result.model_dump(mode="json")
        saved["request"] = request.model_dump(mode="json")
        label = f"{request.action} {request.family}"
        out.calculation_id = _save_row(
            db, user, "statistical_model", label, "text", request.assumptions, body,
            result.status.value, saved,
        )  # fmt: skip
    return out


@router.post("/lda-collapsed", response_model=LdaResult)
def lda_collapsed(
    body: LdaInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> LdaResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.lda_collapsed(body)
    _log("lda_collapsed", result, user)
    return result


@router.post("/green-function", response_model=GreenFunctionResult)
def green_function(
    body: GreenFunctionInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> GreenFunctionResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.green_function(body)
    _log("green_function", result, user)
    return result


@router.post("/pde", response_model=PdeResult)
def pde(
    body: PdeInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> PdeResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.pde(body)
    _log("pde", result, user)
    return result


@router.post("/poisson-counts", response_model=StatModelResult)
def poisson_counts(
    body: PoissonCountsInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StatModelResult:
    _guard(user, limiter, settings, max(len(term.rate) for term in body.terms))
    result = engine.poisson_counts(body)
    _log("poisson_counts", result, user)
    return result


@router.post("/hypothesis-test", response_model=HypothesisResult)
def hypothesis_test(
    body: HypothesisInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> HypothesisResult:
    _guard(user, limiter, settings, len(body.model_dump_json(exclude_defaults=True)))
    result = engine.hypothesis_test(body)
    _log("hypothesis_test", result, user)
    return result


@router.post("/random-variable-transform", response_model=FieldToolReport)
def random_variable_transform(
    body: TransformInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> FieldToolReport:
    _guard(user, limiter, settings, len(body.model_dump_json(exclude_defaults=True)))
    return _finish_field_compute(
        "random_variable_transform", engine.random_variable_transform(body), user
    )


@router.post("/optimisation", response_model=OptimisationResult)
def optimisation(
    body: OptimisationInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> OptimisationResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.optimisation(body)
    _log("optimisation", result, user)
    return result


@router.post("/information-theory", response_model=InformationResult)
def information_theory(
    body: InformationInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> InformationResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.information_theory(body)
    _log("information_theory", result, user)
    return result


@router.post("/bayesian-computation", response_model=BayesianComputationResult)
def bayesian_computation(
    body: BayesianComputationInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> BayesianComputationResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.bayesian_computation(body)
    _log("bayesian_computation", result, user)
    return result


@router.post("/time-series", response_model=TimeSeriesResult)
def time_series(
    body: TimeSeriesInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> TimeSeriesResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.time_series(body)
    _log("time_series", result, user)
    return result


@router.post("/causal-inference", response_model=CausalInferenceResult)
def causal_inference(
    body: CausalInferenceInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> CausalInferenceResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.causal_inference(body)
    _log("causal_inference", result, user)
    return result


@router.post("/ranking", response_model=RankingResult)
def ranking(
    body: RankingInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> RankingResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.ranking(body)
    _log("ranking", result, user)
    return result


@router.post("/classifier", response_model=ClassifierResult)
def classifier(
    body: ClassifierInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ClassifierResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.classifier(body)
    _log("classifier", result, user)
    return result


@router.post("/tree-ensemble", response_model=TreeEnsembleResult)
def tree_ensemble(
    body: TreeEnsembleInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> TreeEnsembleResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.tree_ensemble(body)
    _log("tree_ensemble", result, user)
    return result


@router.post("/neural-network", response_model=NeuralNetworkResult)
def neural_network(
    body: NeuralNetworkInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> NeuralNetworkResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.neural_network(body)
    _log("neural_network", result, user)
    return result


@router.post("/transformer", response_model=TransformerResult)
def transformer(
    body: TransformerInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> TransformerResult:
    _guard(user, limiter, settings, len(body.model_dump_json()))
    result = engine.transformer(body)
    _log("transformer", result, user)
    return result


@router.post("/linear-algebra", response_model=LinearAlgebraResult)
def linear_algebra(
    body: LinearAlgebraInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> LinearAlgebraResult:
    _guard(user, limiter, settings, max(len(entry) for row in body.matrix for entry in row))
    result = engine.linear_algebra(body)
    _log("linear_algebra", result, user)
    return result


@router.post("/logistic-regression", response_model=LogisticRegressionResult)
def logistic_regression(
    body: LogisticRegressionInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> LogisticRegressionResult:
    _guard(user, limiter, settings, max(len(entry) for row in body.design for entry in row))
    result = engine.logistic_regression(body)
    _log("logistic_regression", result, user)
    return result


@router.post("/linear-gaussian", response_model=LinearGaussianResult)
def linear_gaussian(
    body: LinearGaussianInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> LinearGaussianResult:
    entries = [
        *body.mean,
        *body.offset,
        *(body.observation or []),
        *(
            value
            for grid in (body.matrix, body.covariance, body.noise_covariance)
            for row in grid
            for value in row
        ),
    ]
    _guard(user, limiter, settings, max(map(len, entries)))
    result = engine.linear_gaussian(body)
    _log("linear_gaussian", result, user)
    return result


@router.post("/mvn", response_model=MvnResult)
def multivariate_normal(
    body: MvnInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> MvnResult:
    """A bivariate Normal given by the caller's mean and covariance; a result is shown only if quadrature agrees.

    Nothing is saved: the request holds the whole model, so it is replayable. Logged: status, duration, reason.
    """
    texts = [
        *body.mean,
        *(e for row in body.covariance for e in row),
        *(e for row in body.matrix or [] for e in row),
        *(body.offset or []),
        *(body.given or {}).values(),
    ]
    _guard(user, limiter, settings, max((len(t) for t in texts), default=0))
    result = engine.multivariate_normal(body)
    _log("multivariate_normal", result, user)
    return result


@router.post("/complex-plane", response_model=ComplexPlaneResult, response_model_by_alias=True)
def complex_plane(
    body: ComplexPlaneInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ComplexPlaneResult:
    """A complex-plane picture, a contour, a contour integral or a residue (issue #306). Nothing is stored: a
    picture is samples and a value is shown only when two independent routes agree."""
    texts = [
        body.expression or "",
        *body.parameters.values(),
        *body.winding_points,
        body.point if isinstance(body.point, str) else "",
        body.contour.z_of_t or "" if body.contour else "",
    ]
    _guard(user, limiter, settings, max((len(t) for t in texts), default=0))
    result = engine.complex_plane(body)
    _log("complex_plane", result, user)
    return result


@router.post("/plot", response_model=PlotResult)
def plot(
    body: PlotInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> PlotResult:
    """Sampled curves for a plot (issue #235). Nothing is stored: a plot is a picture of samples, not a result."""
    texts = [
        *(c.expression or "" for c in body.curves),
        *(v for c in body.curves for v in c.parameters.values()),
        *((body.window.lower, body.window.upper) if body.window else ()),
    ]
    _guard(user, limiter, settings, max((len(t) for t in texts), default=0))
    result = engine.plot(body)
    _log("plot", result, user)
    return result


@router.post("/limit", response_model=LimitResult)
def limit(
    body: LimitInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> LimitResult:
    """The limit of an expression at a point or of a Riemann sum with symbolic size N. A value is shown only if an
    independent numerical check of the original expression agrees ("checked numerically", never proved); a
    two-sided limit needs both sides verified. Nothing is stored; logged: status, duration, reason."""
    _guard(
        user,
        limiter,
        settings,
        max(len(body.expression.input), len(body.point), len(body.claimed or "")),
    )
    result = engine.limit(body)
    _log("limit", result, user)
    return result


@router.post("/integral-transform", response_model=IntegralTransformResult)
def integral_transform(
    body: IntegralTransformInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> IntegralTransformResult:
    """An Abel, fractional-calculus, Laplace or convolution transform. The order, the lower terminal and the kind
    are the caller's. A result is shown only if an independent numerical check of the defining integral agrees
    ("checked numerically", never proved); with a `candidate` only that result is checked and the correct one is
    never revealed. Nothing is stored; logged: status, duration, reason."""
    _guard(
        user,
        limiter,
        settings,
        max(len(body.expression), len(body.second or ""), len(body.candidate or "")),
    )
    result = engine.integral_transform(body)
    _log("integral_transform", result, user)
    return result


@router.post("/curve-motion", response_model=CurveMotionResult)
def curve_motion(
    body: CurveMotionInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> CurveMotionResult:
    """A mass released from rest on the caller's curve, in the caller's potential and metric: arc length, the
    formulated time integral, a time verified by two independent legs, isochrony on sampled starts, a ranking of
    the given candidates. Nothing is stored; logged: status, duration, reason."""
    texts = [
        body.potential or "",
        *(body.curve or {}).values(),
        *(v for c in body.curves for v in c.curve.values()),
        *(e for row in body.metric or [] for e in row),
    ]
    _guard(user, limiter, settings, max((len(t) for t in texts), default=0))
    result = engine.curve_motion(body)
    _log("curve_motion", result, user)
    return result


@router.post("/recurrence", response_model=RecurrenceReport)
def recurrence(
    body: RecurrenceInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> RecurrenceReport:
    """A linear recurrence with constant coefficients and the caller's own conditions. The closed form is shown
    only if iterating the recurrence at sampled parameters agrees. Nothing is stored; logged: status, duration,
    reason."""
    texts = [body.equation, *body.conditions, *body.given]
    _guard(user, limiter, settings, max(len(t) for t in texts))
    result = engine.solve_recurrence(body)
    _log("solve_recurrence", result, user)
    return result


class InequalityRequest(BaseModel):
    """One inequality and the domain the caller states for it (nothing is defaulted)."""

    latex: str = Field(min_length=1, max_length=2_000)
    domain: list[DomainInterval] = Field(default_factory=list, max_length=4)
    assumptions: dict[str, list[str]] = Field(default_factory=dict)


@router.post("/inequality", response_model=InequalityResult)
def inequality(
    body: InequalityRequest,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> InequalityResult:
    """Is one inequality true on the caller's domain? Proved (with its method), an exact counterexample, or numerical
    evidence only. A symbol with no stated interval or sign is a question (`inequality_domain_missing`), never
    defaulted. Nothing is stored; logged: status, duration."""
    texts = [
        body.latex,
        *(t for d in body.domain for t in (d.lower or "", d.upper or "", d.variable)),
    ]
    _guard(user, limiter, settings, max(len(t) for t in texts))
    result = engine.check_inequality(body.latex, body.domain, body.assumptions)
    _log("check_inequality", result, user)
    return result


class EquationStepRequest(BaseModel):
    """Two equations and the domain the caller states for the step between them (nothing is defaulted)."""

    before: str = Field(min_length=1, max_length=2_000)
    after: str = Field(min_length=1, max_length=2_000)
    variable: str = Field(min_length=1, max_length=32)
    domain: str | None = Field(default=None, max_length=16)
    interval: DomainInterval | None = None
    parameters: dict[str, list[str]] = Field(default_factory=dict)
    multiplicity: bool = False
    show_witness: bool = False


@router.post("/equation-step", response_model=EquationStepResult)
def equation_step(
    body: EquationStepRequest,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> EquationStepResult:
    """Do two equations have the same solutions on the caller's domain, and which way does the step fail? Exact
    routes only; no domain is a typed question (`domain_missing`), never a default; the lost or extra solution values
    are returned only with `show_witness`. Nothing is stored; logged: status, duration."""
    texts = [body.before, body.after, body.variable, body.domain or ""]
    if body.interval is not None:
        texts += [body.interval.lower or "", body.interval.upper or "", body.interval.variable]
    _guard(user, limiter, settings, max(len(t) for t in texts))
    result = engine.check_equation_step(
        body.before,
        body.after,
        body.variable,
        body.domain,
        body.interval,
        body.parameters,
        body.multiplicity,
        body.show_witness,
    )
    _log("check_equation_step", result, user)
    return result


def _model_length(body: StatisticsRequest) -> int:
    """The longest piece of text: every field is short, but a parameter could be an enormous expression."""
    texts = [*body.parameters.values(), *(body.data or []), *(body.candidate or {}).values()]
    if body.prior is not None:
        texts += list(body.prior.parameters.values())
    return max((len(t) for t in texts), default=0)


@router.post("/identities", response_model=IdentitiesResponse)
def identities(
    body: IdentitiesRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> IdentitiesResponse:
    _guard(user, limiter, settings, len(body.input))
    _check_links(db, user, body)
    expression = _expr(body)
    result = find_identities(kb, engine, expression, text=body.query)
    log.info(
        "compute",
        operation="identities",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    out = IdentitiesResponse(**result.model_dump())
    if body.save:
        out.calculation_id = _save(
            db, user, "identities", body, result.status.value, result.model_dump(mode="json")
        )
    return out


class ApplyIdentityResponse(BaseModel):
    """One handbook identity applied to an expression. The rewrite is recomputed and verified here."""

    status: Status
    input_latex: str | None = None
    rule_id: str
    entry: EntrySummary
    matched_subexpression_latex: str | None = None
    result_latex: str | None = None
    result_text: str | None = None
    unmet_conditions: list[UnmetCondition] = Field(default_factory=list)
    verification: Verification | None = None
    # Points the rewrite excludes that the input, as written, did not (`x \neq 1`).
    restrictions_latex: list[str] = Field(default_factory=list)
    restrictions_complete: bool = True
    message: str = ""
    duration_ms: int = 0
    calculation_id: uuid.UUID | None = None


@router.post("/apply-identity", response_model=ApplyIdentityResponse)
def apply_identity(
    body: ApplyIdentityRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> ApplyIdentityResponse:
    _guard(user, limiter, settings, len(body.input))
    entry = kb.get(body.rule_id)
    if entry is None or entry.rule is None:
        # `stated` and other rule-less entries are never applied.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No applicable identity with that id")
    _check_links(db, user, body)
    result = engine.apply_rules(_expr(body), [entry.rule])
    out = ApplyIdentityResponse(
        status=result.status,
        input_latex=result.input_latex,
        rule_id=entry.id,
        entry=summarize(kb, entry),
        message=result.message,
        duration_ms=result.duration_ms,
    )
    application = next((a for a in result.applications if a.rule_id == entry.rule.id), None)
    if result.status is Status.OK and application is not None:
        out.matched_subexpression_latex = application.matched_subexpression_latex
        out.unmet_conditions = application.unmet_conditions
        out.verification = application.verification
        out.message = application.message
        out.restrictions_latex = application.restrictions_latex
        out.restrictions_complete = application.restrictions_complete
        if application.applicability is Applicability.APPLICABLE:
            out.result_latex = application.rewritten_latex
            out.result_text = application.rewritten_text
            if out.result_text is None:  # never show a rewrite without its verified text form
                out.result_latex = None
                out.status = Status.NOT_VERIFIED
        elif application.applicability is Applicability.CONDITIONS_NOT_SATISFIED:
            out.status = Status.CONDITIONS_NOT_SATISFIED
        elif application.applicability is Applicability.NOT_VERIFIED:
            out.status = Status.NOT_VERIFIED
        else:
            out.status = Status.UNCHANGED
    log.info(
        "compute",
        operation="apply_identity",
        status=out.status.value,
        duration_ms=out.duration_ms,
        user_id=str(user.id),
    )
    if body.save:
        out.calculation_id = _save(
            db, user, "apply_identity", body, out.status.value, out.model_dump(mode="json")
        )
    return out


class StepResponse(StepResult):
    """A controlled step (rewrite one part, substitute, or a list of parts)."""

    calculation_id: uuid.UUID | None = None
    entry: EntrySummary | None = None  # the handbook identity applied, if any


class IsolateResponse(IsolateResult):
    calculation_id: uuid.UUID | None = None


def _guard_total(user: UserDep, limiter: LimiterDep, settings: SettingsDep, *texts: str) -> None:
    _guard(user, limiter, settings, sum(len(t) for t in texts))


def _log_step(operation: str, user: UserDep, status_value: str, result: Any) -> None:
    """Counters, durations and codes only: `StepDiagnostics.log_fields` cannot hold an expression."""
    log.info(
        "compute",
        operation=operation,
        status=status_value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
        **result.diagnostics.log_fields(),
    )


def _saved(out: Any, request: dict[str, Any]) -> dict[str, Any]:
    """What is stored with a step: the result and the request parameters, without debug detail."""
    saved = out.model_dump(mode="json")
    saved["diagnostics"]["detail"] = []
    saved["request"] = request
    return saved  # type: ignore[no-any-return]


@router.post("/subterms", response_model=StepResponse)
def subterms(
    body: SubtermsRequest,
    user: UserDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StepResponse:
    """The parts of an expression that can be chosen for a step. A lookup: never saved."""
    _guard_total(user, limiter, settings, body.input, body.find or "")
    rule = None
    if body.rule_id is not None:
        entry = kb.get(body.rule_id)
        if entry is None or entry.rule is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No applicable identity with that id")
        rule = entry.rule
    result = engine.subterms(
        _expr(body), find=body.find, rule=rule, reverse=body.reverse, debug=settings.debug_compute
    )
    _log_step("subterms", user, result.status.value, result)
    return StepResponse(**result.model_dump())


@router.post("/rewrite", response_model=StepResponse)
def rewrite(
    body: RewriteRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    kb: KbDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StepResponse:
    """Apply one move (an identity, expand, factor, cancel, simplify, collect) to one chosen part."""
    _guard_total(
        user,
        limiter,
        settings,
        body.input,
        body.part or "",
        body.target or "",
        *body.by,
        body.selection.expected_latex if body.selection else "",
    )
    rule = entry = None
    if body.action == "rule":
        entry = kb.get(body.rule_id or "")
        if entry is None or entry.rule is None:
            # `stated` and other rule-less entries are never applied.
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No applicable identity with that id")
        rule = entry.rule
    _check_links(db, user, body)
    result = engine.rewrite_at(
        _expr(body),
        body.action,
        selection=body.selection.model_dump() if body.selection else None,
        part=body.part,
        occurrence=body.occurrence,
        rule=rule,
        reverse=body.reverse,
        by=body.by,
        target=body.target,
        debug=settings.debug_compute,
    )
    _log_step("rewrite", user, result.status.value, result)
    out = StepResponse(**result.model_dump())
    if entry is not None:
        out.entry = summarize(kb, entry)
    if body.save:
        request = {
            "action": body.action,
            "rule_id": body.rule_id,
            "reverse": body.reverse,
            "part": body.part,
            "occurrence": body.occurrence,
            "by": body.by,
            "target": body.target,
            "selection": body.selection.model_dump() if body.selection else None,
        }
        out.calculation_id = _save(
            db, user, "rewrite", body, result.status.value, _saved(out, request)
        )
    return out


@router.post("/substitute", response_model=StepResponse)
def substitute(
    body: SubstituteRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> StepResponse:
    """Replace the left side of each relation by its right side. The relations are premises: a result
    that depends on them is conditional, and says so."""
    _guard_total(user, limiter, settings, body.input, *body.relations)
    _check_links(db, user, body)
    domain = _parent_domain(db, user, body)
    if not domain.restrictions_complete:
        _guard_continuation_domain(db, user, body)
    result = engine.substitute(
        _expr(body),
        body.relations,
        order=body.order,
        debug=settings.debug_compute,
        inherited_restrictions=domain.restrictions_latex,
    )
    _log_step("substitute", user, result.status.value, result)
    out = StepResponse(**result.model_dump())
    if body.save:
        request = {"relations": body.relations, "order": body.order}
        out.calculation_id = _save(
            db, user, "substitute", body, result.status.value, _saved(out, request)
        )
    return out


@router.post("/isolate", response_model=IsolateResponse)
def isolate(
    body: IsolateRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> IsolateResponse:
    """Solve an equation for one variable, listing every solution and the conditions it needs."""
    _guard_total(user, limiter, settings, body.input, body.variable)
    _check_links(db, user, body)
    _guard_continuation_domain(db, user, body)
    result = engine.isolate(_expr(body), body.variable, debug=settings.debug_compute)
    _log_step("isolate", user, result.status.value, result)
    out = IsolateResponse(**result.model_dump())
    if body.save:
        out.calculation_id = _save(
            db, user, "isolate", body, result.status.value, _saved(out, {"variable": body.variable})
        )
    return out


@router.post("/tensor/canonicalize", response_model=TensorResult)
def tensor_canonicalize(
    body: TensorInput,
    user: UserDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
) -> TensorResult:
    _guard(user, limiter, settings, len(body.input))
    result = engine.tensor_canonicalize(body)
    log.info(
        "compute",
        operation="tensor_canonicalize",
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    return result


def _ode_length(body: OdeInput) -> int:
    texts = [*body.equations, *(c for c in body.conditions if isinstance(c, str))]
    return sum(len(t) for t in texts)


def _ode_label(request: OdeInput) -> str:
    return "; ".join(request.equations)


def _ode_run(
    operation: str,
    body: OdeRequest | OdeAnalyzeRequest | OdeSolveRequest | OdeNumericRequest,
    engine_request: OdeInput,
    call: Any,
    user: UserDep,
    db: DbDep,
    request: Request,
) -> tuple[Any, uuid.UUID | None]:
    trace_id = str(getattr(request.state, "request_id", "")) or None
    with trace_scope(trace_id):
        result = call(engine_request)
    log.info(
        "compute",
        operation=operation,
        status=result.status.value,
        duration_ms=result.duration_ms,
        user_id=str(user.id),
    )
    log_ode(operation, result.status.value, result.diagnostics, result.duration_ms)
    saved_id = None
    if body.save:
        saved = result.model_dump(mode="json")
        # the whole problem is kept (even on failure) so that the workbench can restore the form
        saved["request"] = engine_request.model_dump(mode="json")
        saved_id = _save_row(
            db, user, operation, _ode_label(engine_request), engine_request.format,
            engine_request.assumptions, body, result.status.value, saved,
        )  # fmt: skip
    return result, saved_id


@router.post("/ode/analyze", response_model=OdeAnalysisResponse)
def ode_analyze(
    body: OdeAnalyzeRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
    request: Request,
) -> OdeAnalysisResponse:
    """How the equation was read, its structure and the approaches that can be tried. Nothing is solved."""
    _guard(user, limiter, settings, _ode_length(body))
    _check_links(db, user, body)
    engine_request = OdeAnalyzeInput(**body.model_dump(exclude=set(Links.model_fields)))
    result, saved_id = _ode_run(
        "ode_analyze", body, engine_request, engine.ode_analyze, user, db, request
    )
    out = OdeAnalysisResponse(**result.model_dump())
    out.calculation_id = saved_id
    return out


@router.post("/ode/solve", response_model=OdeSolutionResponse)
def ode_solve(
    body: OdeSolveRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
    request: Request,
) -> OdeSolutionResponse:
    """Closed-form, series or perturbation solutions, each shown only after it was checked."""
    _guard(user, limiter, settings, _ode_length(body))
    _check_links(db, user, body)
    engine_request = OdeSolveInput(**body.model_dump(exclude=set(Links.model_fields)))
    result, saved_id = _ode_run(
        "ode_solve_symbolic", body, engine_request, engine.ode_solve_symbolic, user, db, request
    )
    out = OdeSolutionResponse(**result.model_dump())
    out.calculation_id = saved_id
    return out


@router.post("/ode/numeric", response_model=OdeNumericResponse)
def ode_numeric(
    body: OdeNumericRequest,
    user: UserDep,
    db: DbDep,
    engine: EngineDep,
    limiter: LimiterDep,
    settings: SettingsDep,
    request: Request,
) -> OdeNumericResponse:
    """A numerical initial-value solution, shown only if its independent checks pass."""
    _guard(user, limiter, settings, _ode_length(body))
    _check_links(db, user, body)
    engine_request = OdeNumericInput(**body.model_dump(exclude=set(Links.model_fields)))
    result, saved_id = _ode_run(
        "ode_solve_numerical", body, engine_request, engine.ode_solve_numerical, user, db, request
    )
    out = OdeNumericResponse(**result.model_dump())
    out.calculation_id = saved_id
    return out
