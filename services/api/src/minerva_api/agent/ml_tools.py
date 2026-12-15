"""Chat adapters for the checked machine-learning mathematics tools (minerva_engine.mlmath)."""

from __future__ import annotations

from minerva_engine import (
    BayesianComputationInput,
    CausalInferenceInput,
    ClassifierInput,
    InformationInput,
    LinearAlgebraInput,
    NeuralNetworkInput,
    OptimisationInput,
    RankingInput,
    Status,
    TimeSeriesInput,
    TransformerInput,
    TreeEnsembleInput,
)
from minerva_engine.field_report import FieldToolReport

from .field_tools import _output
from .tools import ToolContext, ToolOutput


def run_linear_algebra(args: LinearAlgebraInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.linear_algebra(args)
    output = _output("linear_algebra", "Linear algebra", result)
    if result.status is Status.OK:
        output.known_latex = [row.latex for row in result.rows]
    elif result.reason:
        output.for_model += f"\nreason={result.reason}"
    return output


def _ml_output(tool: str, title: str, result: FieldToolReport, reason: str | None) -> ToolOutput:
    output = _output(tool, title, result)
    if result.status is Status.OK:
        output.known_latex = [row.latex for row in result.rows]
    elif reason:
        output.for_model += f"\nreason={reason}"
    return output


def run_optimisation(args: OptimisationInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.optimisation(args)
    return _ml_output("optimisation", "Optimisation", result, result.reason)


def run_information_theory(args: InformationInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.information_theory(args)
    return _ml_output("information_theory", "Information theory", result, result.reason)


def run_bayesian_computation(args: BayesianComputationInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.bayesian_computation(args)
    return _ml_output("bayesian_computation", "Bayesian computation", result, result.reason)


def run_time_series(args: TimeSeriesInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.time_series(args)
    return _ml_output("time_series", "Time series", result, result.reason)


def run_causal_inference(args: CausalInferenceInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.causal_inference(args)
    return _ml_output("causal_inference", "Causal inference", result, result.reason)


def run_ranking(args: RankingInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.ranking(args)
    return _ml_output("ranking", "Ranking and recommenders", result, result.reason)


def run_classifier(args: ClassifierInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.classifier(args)
    return _ml_output("classifier", "Classifier", result, result.reason)


def run_tree_ensemble(args: TreeEnsembleInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.tree_ensemble(args)
    return _ml_output("tree_ensemble", "Trees and ensembles", result, result.reason)


def run_neural_network(args: NeuralNetworkInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.neural_network(args)
    return _ml_output("neural_network", "Neural network", result, result.reason)


def run_transformer(args: TransformerInput, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.transformer(args)
    return _ml_output("transformer", "Transformer", result, result.reason)
