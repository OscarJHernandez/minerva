"""Chat adapters for scoped stochastic and Gaussian field calculations."""

from __future__ import annotations

import uuid

from minerva_engine.field_quantization import FieldQuantizationInput
from minerva_engine.field_report import FieldToolReport
from minerva_engine.free_field_kernel import FreeFieldKernelInput
from minerva_engine.gaussian_functional import GaussianFunctionalInput
from minerva_engine.spacetime import SpacetimeInput
from minerva_engine.stats.markov import MarkovInput
from minerva_engine.stochastic_process import StochasticProcessInput

from .events import Card
from .tools import Tool, ToolContext, ToolOutput


def _output(tool: str, title: str, result: FieldToolReport) -> ToolOutput:
    lines = [f"status={result.status.value}", result.message]
    lines += [f"Condition: {condition}" for condition in result.conditions]
    for row in result.rows:
        condition = f" ({row.condition})" if row.condition else ""
        lines.append(f"{row.label}: ${row.latex}$" + condition)
    for check in result.checks:
        if isinstance(check, str):
            lines.append(f"Check: {check}")
        else:
            state = "passed" if check.passed else "did not pass"
            lines.append(f"Check {state}: {check.name}")
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="field_tool",
        title=title,
        data=result.model_dump(mode="json"),
    )
    return ToolOutput(card, "\n".join(lines), status=result.status.value)


def run_stochastic_process(args: StochasticProcessInput, ctx: ToolContext) -> ToolOutput:
    return _output("stochastic_process", "Stochastic process", ctx.engine.stochastic_process(args))


def run_field_quantization(args: FieldQuantizationInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "field_quantization", "Quadratic field modes", ctx.engine.field_quantization(args)
    )


def run_gaussian_functional(args: GaussianFunctionalInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "gaussian_functional", "Gaussian functional", ctx.engine.gaussian_functional(args)
    )


def run_free_field_kernel(args: FreeFieldKernelInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "free_field_kernel", "Free-field vacuum kernel", ctx.engine.free_field_kernel(args)
    )


def run_spacetime_kinematics(args: SpacetimeInput, ctx: ToolContext) -> ToolOutput:
    return _output(
        "spacetime_kinematics", "Special relativity", ctx.engine.spacetime_kinematics(args)
    )


def run_markov_chain(args: MarkovInput, ctx: ToolContext) -> ToolOutput:
    return _output("markov_chain", "Markov chain", ctx.engine.markov_chain(args))


FIELD_TOOLS: tuple[Tool, ...] = (
    Tool(
        "markov_chain",
        "Finite Markov chain with at most 12 states. The USER supplies the state names, whether time is "
        "discrete (transition matrix P, rows sum to 1) or continuous (generator Q, rows sum to 0), and every "
        "entry (integers, decimals, fractions, or formulas in parameters they declared with open intervals "
        "in `parameters`); never invent entries, targets, step counts, times or initial laws. "
        "Actions: classify (communicating, closed and transient classes, absorbing states, periods), "
        "stationary (all stationary distributions, exact), absorption (absorption probabilities into each "
        "closed class and expected steps or time to absorption), hitting_time (expected hitting time of "
        "`targets`; infinite values are reported as infinite), n_step (P^n for `steps` up to 10^6 and the "
        "law after n steps from an optional `initial`; for continuous time exp(Qt) numerically at "
        "`elapsed_time`). Each result is shown only after exact substitution and a second numerical or "
        "graph route agree; symbolic results are checked at sampled parameter values, not proved for all.",
        MarkovInput,
        run_markov_chain,
    ),
    Tool(
        "spacetime_kinematics",
        "Check symbolic or exact numeric Lorentz boosts along x, event ordering, elapsed inertial clock time, "
        "and simultaneous distance between two piecewise inertial worldlines. Supply named source-frame events "
        "{t, x} in plain text syntax (time, not ct), a named origin event, and signed velocity of target relative "
        "to source. For each object, give its own worldline with the join event and distinct before and after "
        "velocities if its motion changes. A moving object held at a fixed source position then has after_velocity 0. "
        "Comparisons are second event minus first. Simultaneous slices pick source, target or a declared frame label and two worldline "
        "names. Use after_all_joins for immediately after both joins; the tool selects the later event. Otherwise "
        "specify at_event. Set clock_readings for ideal clocks on those segments, zero at their joins. Evaluate both "
        "frames if asked. Use symbolic c unless the user chose different units.",
        SpacetimeInput,
        run_spacetime_kinematics,
    ),
    Tool(
        "stochastic_process",
        "For free-space Brownian diffusion with no drift in one, two or three dimensions, use "
        "action isotropic_diffusion and nested isotropic with dimension and diffusivity D "
        "from the heat equation. For symbolic D, set diffusivity to D and parameters to "
        '{"D":"positive"}. Returns the checked point-source kernel, current, moments and radial '
        "density about the initial point, plus the 3D radial law about a displaced origin. "
        "For a scalar linear Itô SDE, supply a(t) as drift_linear, "
        "b(t) as drift_offset and sigma(t) as diffusion in text syntax for dX=(a(t)X+b(t))dt+sigma(t)dW. "
        "Declare any parameters and their signs. Derives transition mean and variance, two-time covariance "
        "and Fokker-Planck density/current where available. Characteristic action takes sample_times and "
        "source_weights for a finite joint characteristic function. For a state-dependent diffusion or general scalar drift, "
        "use generator with explicit Itô/Stratonovich calculus and state domain; this does not establish a path law. "
        "For a bounded multivariate linear system use multivariate with an explicit drift matrix and instantaneous noise covariance.",
        StochasticProcessInput,
        run_stochastic_process,
    ),
    Tool(
        "field_quantization",
        "Analyze finite coupled quadratic oscillator modes or one specified free scalar Fourier mode. Supply "
        "symmetric positive-definite mass and stiffness matrices of exact rational entries, or a supported "
        "quadratic Lagrangian in text syntax. Derives canonical momentum and Hamiltonian, "
        "Euclidean kernels or Wick contractions for supported inputs. This is a finite regulator, not full "
        "continuum quantization, a gauge constraint solver or a renormalization calculation.",
        FieldQuantizationInput,
        run_field_quantization,
    ),
    Tool(
        "gaussian_functional",
        "Calculate a finite centered bosonic or fermionic Gaussian generating functional, ordered correlator, "
        "connected correlator or supported formal perturbation coefficient. Enter the finite kernel as a grid of "
        "exact rationals in text syntax; indices are zero-based. For fermion correlators supply interleaved psi "
        "and bar-psi indices. Bosonic perturbation takes monomial indices and order 1 or 2. State the finite-regulator scope.",
        GaussianFunctionalInput,
        run_gaussian_functional,
    ),
    Tool(
        "free_field_kernel",
        "Compute supported real scalar or Feynman-gauge photon vacuum kernels in mixed time and spatial "
        "momentum representation. Choose Wightman, time-ordered, retarded, commutator or anticommutator "
        "and supply the mass and momentum in exact text syntax where applicable. Choose advanced for the "
        "past-supported inverse, or photon covariant_inverse for longitudinal off-shell gauge comparison. "
        "To derive a position-space integral, select position_integral and omit fixed momentum. For only the "
        "upper-index massless photon commutator relative to a supplied massless scalar commutator, select "
        "relative_to_scalar with field=photon, observable=commutator, gauge_parameter=1, mass=0, no momentum, "
        "and no extra parameters; the relation uses (+---) and matched scalar normalization.",
        FreeFieldKernelInput,
        run_free_field_kernel,
    ),
)
