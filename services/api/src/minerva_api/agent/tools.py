"""Tools the agent may call. Each is a pure, sandboxed computation or a read-only handbook lookup.

A tool returns two things: a `Card` (rendered by Minerva from the tool's own output, never by the
model) and a compact `for_model` text (what the model gets to read). Tools have no side effects, so a
confused or manipulated model can at worst produce a poor explanation.
"""

from __future__ import annotations

import contextlib
import json
import re
import tokenize
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from io import StringIO
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin
from unicodedata import normalize as normalize_unicode

from minerva_engine import (
    CompareRequest,
    DifferentiateResult,
    DiffVariable,
    DistributionInput,
    EndpointCondition,
    Engine,
    ExpressionInput,
    GeometryInput,
    IntegrateResult,
    LdaInput,
    MatrixCalculusInput,
    MatrixDecl,
    MotionRequest,
    OdeAnalysis,
    OdeAnalyzeInput,
    OdeInput,
    OdeNumericInput,
    OdeNumericReport,
    OdeSolution,
    OdeSolveInput,
    OperationEvidence,
    Pins,
    PoissonCountsInput,
    QuantitySpec,
    SeriesEvidence,
    SeriesResult,
    SeriesTermEvidence,
    TensorInput,
    TensorSpec,
    UnitsCheckReport,
    VariationInput,
    VectorInput,
    VectorResult,
)
from minerva_engine.certified import describe as describe_certified
from minerva_engine.claims import (
    COMPONENT_SUBSCRIPTS,
    mentions_name,
    mentions_vector_name,
    split_equation,
)
from minerva_engine.effective_potential import EffectivePotentialInput
from minerva_engine.geometry import QUANTITIES, FunctionDecl, TensorField
from minerva_engine.integration_strategy.models import StrategyName
from minerva_engine.models import Status, Verification
from minerva_engine.notation.models import InputCode, InputDiagnostic, Normalization
from minerva_engine.ode.relation import AlongOde
from minerva_engine.parameter_bounds import split_bounds
from minerva_engine.vector import Curve, FieldDecl, Premise, Region, Surface
from minerva_knowledge import KnowledgeBase, SearchQuery
from minerva_knowledge.identities import (
    TransformResponse,
    constant_candidates,
    find_identities,
    premise_options,
    resolve_premise_ids,
    simplify_expression,
    summarize,
    vector_identity_rules,
)
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator
from pydantic.json_schema import SkipJsonSchema

from ..diagnostics import log_distribution
from ..geometry_log import log_geometry
from ..logging import error_fields
from ..ode_log import log_ode
from ..search_log import log_search_events
from ..variation_log import log_variation
from ..vector_log import log_vector
from .arguments import ARGUMENT_REFUSED
from .choice import numbers_in
from .constants import KnownConstant, Refusal, expand_constants
from .events import Card, Evidence
from .evidence import evidence_for
from .mathinput import (
    ASK_USER_INSTRUCTION,
    FORMAT_DESCRIPTION,
    MATH_FIELDS,
    RETRY_INSTRUCTION,
    SyntaxChoice,
    asks_user,
    diagnostic_line,
    input_lines,
    input_record,
    resolve_syntax,
    strip_assignment,
    transport_line,
    wants_retry,
)
from .normal_cdf import phi_hint
from .prompts import GROUP_TOOLS
from .scope import ExplorationState
from .segments import normalize
from .stated_bounds import unstated
from .toolsets import GROUPS, requested_groups
from .tracing import category_for
from .unit_statements import assumed_quantities
from .variation_paths import VariationPathArg, path_payload, path_provenance, provenance_label

MAX_INPUT = 2000


@dataclass
class ToolContext:
    engine: Engine
    kb: KnowledgeBase
    # Names this conversation declared as matrices or operators (set by the loop before each call).
    # Tools that treat symbols as commuting numbers refuse expressions that mention one.
    matrices: frozenset[str] = frozenset()
    # Where a declared name came from, for the refusal: name -> "your message: «sentence»" (set by the
    # loop). Never logged; shown only to the user who wrote the sentence.
    matrix_sources: dict[str, str] = field(default_factory=dict)
    # Of `matrices`, the names declared as vectors or vector fields (not matrices). A vector's components are
    # scalars (`r_i`, a coordinate `r`), so the tools that only a declared MATRIX makes wrong keep answering
    # for them (`MATRIX_ONLY_TOOLS`).
    vector_names: frozenset[str] = frozenset()
    # What the USER answered on a card (`delta(...)` is a Dirac delta). Only the direct-post route fills
    # it; the agent loop never does, so the model cannot make such an answer.
    notation: dict[str, str] = field(default_factory=dict)
    # The numbers and the action of a numerical `variation` run (parameter values, trial paths, the
    # starting guess): only the direct-post route fills it, from a card's form. The model's schema
    # has no such fields, so it can neither choose them nor run a numerical action.
    numeric: dict[str, Any] = field(default_factory=dict)
    # What the USER answered or chose for statistical mechanics (phase-space cell, indistinguishable
    # copies, numbers, sweep). Only the direct-post route fills it; the model cannot make these choices.
    statmech_answers: dict[str, Any] = field(default_factory=dict)
    # The USER's messages of this conversation, oldest first (set by the chat route; None: not a chat
    # turn). The loop reads them to decide whether the user handed the choice of numbers to the assistant.
    user_messages: Sequence[str] | None = None
    retired_results: int = 0
    # Set by the loop for the model's own calls only, never by the model and never by the card form
    # (which posts the user's numbers): whether the user handed the numbers over, and every number the
    # user wrote. `user_numbers is None` means the numbers came from the user.
    numbers_delegated: bool = False
    user_numbers: frozenset[float] | None = None
    # Set by the loop for one call (and cleared after it): what `mathinput.prepare_arguments` removed from
    # the model's arguments (markdown escapes, a `$` wrapper, `L =`...). `execute` shows it with the result.
    input_notes: tuple[Normalization, ...] = ()
    # The constants of motion earlier results of this conversation found and verified (set by the chat route
    # from the stored discovery cards, never by the model): `time_derivative` inserts their expressions for
    # the names `C_{1}`... that its quantity uses (`agent/constants.py`).
    constants: tuple[KnownConstant, ...] = ()
    # What exploration cards the conversation holds, read from the stored cards (`turn_context`) and, for the turn
    # being run, from its own earlier calls (the loop): the hint level and the solution of an exploration problem
    # are decided by the server from this and the user's latest message (`scope.py`), never by the model.
    exploration: ExplorationState = field(default_factory=ExplorationState)
    # A stored checked field card selected by an explicit follow-up reference. Not claim evidence.
    earlier_field_card: Card | None = None
    # Only the selected-product route supplies a comparison from the same stored message.
    selected_product_comparison: str | None = None
    # Exact likelihood formulas from unique checked iid_likelihood cards, keyed by selected equation number.
    selected_comparisons: dict[int, str] = field(default_factory=dict)
    # Positive-integer sample-size names from the same checked card, keyed by selected equation number.
    selected_sample_sizes: dict[int, str] = field(default_factory=dict)


@dataclass
class ToolOutput:
    card: Card
    for_model: str
    # Runners put every formula of the result here; `execute` then keeps in it only the formulas a
    # verified result produced, and moves the rest to `quoted_latex` (formula, reason it is not verified).
    known_latex: list[str] = field(default_factory=list)
    status: str = "ok"  # the tool's own status, for the debug trace
    quoted_latex: list[tuple[str, str]] = field(default_factory=list)
    # Filled in by `execute` from the result itself (see evidence.py), never by the model.
    evidence: Evidence | None = None
    arguments_valid: bool = True  # False: the call was refused before any computation
    error_category: str | None = None  # tracing.ErrorCategory value, when the result is a failure
    # The ids of the methods an analysis found applicable, in its order (`ode_analyze`); the loop asks
    # the user which to run when there are several and their message named none.
    choices: tuple[str, ...] = ()
    # For the log and the trace only (see tracing.ToolOutcome): a fixed code for why the call failed
    # (a validation error type), the schema paths that failed validation with list indices and
    # dictionary keys replaced by `*`, and where an unexpected exception was raised. Never a value, a
    # symbol name or an exception message.
    reason_code: str | None = None
    invalid_fields: tuple[str, ...] = ()
    error_site: dict[str, Any] = field(default_factory=dict)
    # What each formula is (`equation_of_motion`, `acceleration`, `momentum`, `conserved`), and the names of
    # the system's coordinates: used only to compare the model's later equations with this result
    # (`claim_evidence.py`). Never read from the model.
    formula_roles: dict[str, str] = field(default_factory=dict)
    variables: tuple[str, ...] = ()
    # A verified Taylor series as a typed record (`SeriesEvidence.model_dump()`), built from the engine's own result:
    # the claim check links a model equation `f = P + O(...)` to it only if every part agrees, and reads the centre and
    # the places where the error was measured as parameters of this call, not definitions.
    series: dict[str, Any] | None = None
    # A verified derivative or integral as a typed record (`OperationEvidence.model_dump()`): of which expression, with
    # respect to which variable, with which result. Built from the engine's own result; the claim check links the
    # model's `\\frac{d}{dx}(E) = R` or `\\int E\\,dx = F` to it (`operation_evidence.py`), nothing else reads it.
    operation: dict[str, Any] | None = None
    # The places a verified `complex_plane` call named (poles, zeros, its residue point, circular contours) as a typed
    # record (`PointEvidence.model_dump()`): the claim check reads them as parameters of the call, not definitions
    # (`point_evidence.py`). Built from the engine's own result; never linked to a claim and never a verification.
    places: dict[str, Any] | None = None
    # An `unchanged` answer that still gave the value asked for (a number and its decimal): not a dead end.
    gave_value: bool = False


# --- argument models (also the JSON schema the model sees) ------------------------------------
class SimplifyArgs(BaseModel):
    latex: str = Field(
        max_length=MAX_INPUT, description="The expression in LaTeX, e.g. \\frac{x^2-1}{x-1}"
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Properties of symbols: real, positive, negative, nonnegative, nonpositive, "
        'nonzero, integer, rational. Example: {"x": ["positive"]}',
    )


class SimplifyToolArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    goal: Literal["simplify", "expand", "factor", "rewrite"] = Field(
        default="simplify",
        description="What the result should be: simplify (fewest operations), expand, factor, or "
        "rewrite (in terms of the functions listed in `target`).",
    )
    target: list[str] = Field(
        default_factory=list,
        max_length=8,
        description='Only for goal "rewrite": function names to express the result in, e.g. ["sin", "cos"].',
    )


# A restated verified result (a Hessian entry) is long: this tool takes more than the other formula fields. The
# engine call raises its own cap to the same number for this one call (anything past it is `resource_limit`).
CHECK_IDENTITY_MAX_INPUT = 8000
# Said when a comparison is refused for its length. A handle is replaced by the full LaTeX of that result before
# the length is counted, so it saves retyping a long result but does not make it shorter.
TOO_LONG_HINT = (
    "Do not retype a long result: write its handle (`@r3 = <closed form>`, `@r3 - @r5 = 0`) so it is used "
    "exactly. A handle counts with its full length, so a pair longer than the limit still cannot be decided "
    "here: split it into smaller identities (term by term, or one derivative at a time)."
)


FINITE_DOMAINS_DESCRIPTION = (
    "Only when the USER stated that variables take finitely many values (binary {0,1}, spins {-1,1}): "
    'name -> values, e.g. {"x_u": [0, 1], "x_v": [0, 1]}. Every combination is substituted EXACTLY (at most '
    "4096); claim nothing about other values. Never invent a domain. Here `E_{uv}(0,1)` (subscripted name, "
    "integer or listed-variable arguments) is one table-entry symbol."
)


class CheckIdentityArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=CHECK_IDENTITY_MAX_INPUT,
        description="One equation `left = right` in LaTeX, as the user wrote it, e.g. \\sqrt{x^2} = x. "
        "A verified result may stand on either side as its handle: `@r3 = @r5`, `@r3 - (expression) = 0` "
        "(use the handle instead of retyping a long result; it counts with its full length, limit 8000 characters). "
        "An inequality goes to check_inequality. With `along`, instead a relation along an ODE: "
        "`\\frac{d}{dt}\\left(F\\right) = G` (parentheses required), or just `F` to ask whether F is conserved.",
    )
    along: AlongOde | None = Field(
        default=None,
        description="Only when the user asks whether a relation holds ALONG the solutions of an ODE they "
        "stated (adiabatic invariant, energy rate, conserved quantity): that ODE as written, one equation per "
        "unknown. Never invent the ODE. Only a symbolic zero is a proof; the numeric leg is reported apart.",
    )
    finite_domains: dict[str, list[int | str]] = Field(
        default_factory=dict, max_length=12, description=FINITE_DOMAINS_DESCRIPTION
    )
    sample_means: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Names x for which \\bar{x} is the mean of x_i",
    )


class DifferentiateArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=MAX_INPUT,
        description="The expression to differentiate, in LaTeX, e.g. x^x",
    )
    variables: list[DiffVariable] = Field(
        min_length=1,
        max_length=4,
        description="Variables to differentiate by, in order, each with an order (1 to 10; total "
        'at most 10). Example: [{"name": "x", "order": 2}] is the second derivative in x; '
        '[{"name": "x"}, {"name": "y"}] is the mixed partial in x then y.',
    )


class SeriesArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=MAX_INPUT,
        description="The expression to expand, in LaTeX, e.g. \\frac{1}{\\sqrt{1-x^2}}",
    )
    variable: str = Field(min_length=1, max_length=32, description="The variable to expand in")
    point: str = Field(
        default="0",
        max_length=64,
        description="Finite real point to expand about, as a number (text syntax: 0, 1, 1/2, pi)",
    )
    order: int = Field(
        default=6,
        ge=1,
        le=12,
        description="Highest power of (variable - point) kept, 1 to 12. The remainder is O of the next power.",
    )


class MatrixCalculusArgs(SimplifyArgs):
    latex: str = Field(
        max_length=MAX_INPUT,
        description="Expression in LaTeX (plain text for gradient, jacobian, hessian and identity) in the declared matrices. Write exponentials as \\exp(tA), or e^{tA}. Products keep their order. Matrices are constant unless "
        "declared with depends_on; a matrix that depends on the variable is written A(t), and tA "
        "always means t times A. For action evolve this is the generator A(t) of dU/dt = A(t)U.",
    )
    matrices: list[MatrixDecl] = Field(
        min_length=1,
        max_length=12,
        description="Every matrix in the expression: a size (rows, cols) or explicit entries. "
        "Ask the user for sizes or entries; never invent them. Set depends_on to the variable only "
        "when the USER says the matrix depends on it. At most 12 for identity, gradient, jacobian and "
        "hessian; at most 6 for the other actions.",
    )
    definitions: dict[str, str] = Field(
        default_factory=dict,
        max_length=12,
        description="identity, gradient, jacobian, hessian: a name the USER defined as an expression of the "
        'declared matrices, e.g. {"Sigma_hv": "W_h*Sigma_0*transpose(W_v)", "m": "inv(Sigma)*(mu_1 - mu_0)"}. '
        "Plain-text syntax. Each use of the name is replaced by the expression, exactly and in "
        "parentheses, before the check, and the definitions are listed in the result. Do not also declare "
        "a defined name in `matrices`. `W^T` is read as transpose(W) only for a declared or defined name.",
    )
    action: Literal[
        "evaluate",
        "simplify",
        "differentiate",
        "integrate",
        "evolve",
        "gradient",
        "jacobian",
        "hessian",
        "identity",
    ] = Field(
        default="simplify",
        description="identity: is `lhs = rhs` (one equation, plain text, as for gradient) true for random real "
        "matrices of the declared sizes? For inverses, transposes, traces and determinants. Every name must be "
        "declared in `matrices` or have an assumption (a scalar); `structure` (identity, diagonal, orthogonal), "
        "symmetric, positive_definite and `invertible` only if the USER says so; evidence, not a proof. "
        "gradient / jacobian / hessian: derivative of a scalar (or vector) function with "
        "respect to a MATRIX or VECTOR `variable`, over the reals. For these three actions write the "
        "expression in the PLAIN-TEXT syntax in `latex`: tr(A*X*B), transpose(x), inv(S), det(X), "
        "logdet(S) (= log|det|), `*` for the matrix product, e.g. "
        '"-1/2*logdet(S) - 1/2*transpose(x - mu)*inv(S)*(x - mu)". Declare `symmetric` or '
        "`positive_definite` on a covariance ONLY if the USER says so (the result then is the gradient "
        "within the symmetric matrices, with the entrywise form labelled separately); inv, logdet and "
        "det need the matrix listed in `invertible` (or positive definite), which only the USER may "
        "state. evaluate: sums, ordered products, integer powers and exponentials of explicit matrices. "
        "To check a proposed determinant, trace, transpose or inverse, use identity; evaluate does not "
        "read these operations. simplify: merge what is provably mergeable. "
        "differentiate/integrate need `variable`; integrate may take bounds `lower` and `upper`; "
        "differentiate also handles exponents that do not commute with their derivative (Frechet "
        "derivative) and time-dependent matrices. integrate recognises Duhamel integrals "
        "(exp((t-s)A) B exp(sA) over s). evolve solves dU/dt = A(t)U, U(t0)=I: `variable` is time, "
        "`lower` the initial time (default 0), `upper` the end of the span.",
    )
    variable: str | None = Field(
        default=None, max_length=32, description="Scalar variable of differentiation or integration"
    )
    lower: str | None = Field(
        default=None,
        max_length=200,
        description="Lower bound (a scalar expression); for evolve the initial time",
    )
    upper: str | None = Field(
        default=None,
        max_length=200,
        description="Upper bound (a scalar expression); for evolve the end of the numerical span: "
        "a number only the USER may choose, so ask and never pick one",
    )
    commuting: list[tuple[str, str]] = Field(
        default_factory=list,
        max_length=16,
        description="Pairs of matrices the USER says commute (for time-dependent matrices: at all "
        "times). Never add a pair on your own.",
    )
    self_commuting: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Time-dependent matrices A the USER says satisfy A(t1)A(t2) = A(t2)A(t1) at "
        "all times. Never add one on your own.",
    )
    invertible: list[str] = Field(
        default_factory=list,
        max_length=12,
        description="Matrices the USER says are invertible. Never add one on your own.",
    )


class GeometryArgs(BaseModel):
    """Arguments of `geometry`. The whole geometry is sent every time: nothing is remembered between calls."""

    coordinates: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Coordinate names in order, plain names as the LaTeX parser reads them: "
        '["t", "r", "theta", "phi"]. They are real symbols.',
    )
    metric: list[list[str]] = Field(
        min_length=1,
        max_length=4,
        description="The metric components g_{mu nu} as an n by n grid of strings (see `format`), one row per "
        'coordinate, e.g. [["-(1-2M/r)", "0"], ["0", "(1-2M/r)^{-1}"]] (LaTeX). Use \\sin^2\\theta, '
        "not \\sin 2\\theta. Ask the user for the metric; never invent one.",
    )
    format: SyntaxChoice = Field(
        default="auto",
        description="Syntax of the `metric` entries and `tensor` components: LaTeX (\\sin^2\\theta, \\frac{2M}{r}) "
        "or text (sin(theta)^2, 2*M/r). `auto` (default) reads the grid in one syntax when that reads every entry, "
        "otherwise each entry in the one syntax that reads it (an entry both read differently is refused); "
        "`latex` or `text` applies to every entry.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of symbols (e.g. {"M": ["positive"]}). Coordinates are real already. '
        "Do not add assumptions the user did not state.",
    )
    functions: list[FunctionDecl] = Field(
        default_factory=list,
        max_length=6,
        description='Unspecified real functions of coordinates used in the metric, e.g. [{"name": "f", '
        '"args": ["r"]}] for f(r). A function must be declared before it is written f(r).',
    )
    quantities: list[Literal[*QUANTITIES]] = Field(  # type: ignore[valid-type]
        min_length=1,
        max_length=len(QUANTITIES),
        description="What to compute: inverse_metric, determinant, christoffel, riemann, ricci, ricci_scalar, "
        "einstein, kretschmann, ricci_squared, geodesics (symbolic geodesic equations), "
        "covariant_derivative, raise_index, lower_index, and for electromagnetic fields on a metric you give: "
        "exterior_derivative (F = dA from a 1-form, or dF of a 2-form), antisymmetric_divergence "
        "(J^nu = nabla_mu F^(mu nu)), field_invariant (F_(mu nu) F^(mu nu)), hodge_dual (four dimensions). "
        "Everything from covariant_derivative to hodge_dual needs `tensor` (covariant components for the "
        "electromagnetic ones). Symmetries: killing_vectors (Killing vectors found by an exact search within a "
        "stated family of functions; the result says which family, and 'none within it' never means none exists) "
        "and geodesic_constants (the conserved charges of the geodesics built from them, each checked on the "
        "geodesic equations). The metric, signature and units are the user's; never assume them.",
    )
    tensor: TensorField | None = Field(
        default=None,
        description="A tensor field given by variance (up/down per index) and its n**rank components, "
        "row-major, as LaTeX strings. Only for the tensor quantities.",
    )
    tensor_index: int = Field(
        default=0,
        ge=0,
        le=2,
        description="Which index (0-based) raise_index or lower_index acts on",
    )


class VectorCalculusArgs(BaseModel):
    """Arguments of `vector_calculus`. The declarations are sent every time: nothing is remembered."""

    expression: str = Field(
        default="",
        max_length=MAX_INPUT,
        description="A scalar or vector expression in LaTeX, e.g. \\nabla\\times(f\\mathbf{A}), "
        "\\nabla\\cdot(\\mathbf{A}\\times\\mathbf{B}), \\nabla^2\\mathbf{A}, "
        "(\\mathbf{A}\\cdot\\nabla)\\mathbf{B}, \\frac{\\partial\\mathbf{E}}{\\partial t}, "
        "\\mathbf{r}/r^3 (position vector; r is a coordinate only in spherical coordinates, in Cartesian "
        "write the distance as |\\mathbf{r}|). \\nabla acts on the ONE factor after it: write \\nabla(fg), "
        "never \\nabla f g. \\cdot between two vectors is the dot product, \\times between two "
        "vectors the cross product; the product of two vectors written side by side is refused. "
        "For integrate, the expression is the integrand written with the NAMES of declared fields (F, or "
        "\\nabla\\times F), never the tuple of components: those go in `fields`. "
        "Not needed for action=jacobian.",
    )
    coordinates: Literal["cartesian", "cylindrical", "spherical"] = Field(
        default="cartesian",
        description="cartesian (x, y, z), cylindrical (rho, phi, z) or spherical (r, theta, phi, theta "
        "the polar angle). Vector components are physical components along the unit vectors. "
        "Use the coordinate the user's problem is written in; do not change it.",
    )
    fields: list[FieldDecl] = Field(
        default_factory=list,
        max_length=8,
        description='Every scalar or vector field in the expression, e.g. [{"name": "A", "kind": '
        '"vector"}, {"name": "f", "kind": "scalar"}]. Without `components` the field is an arbitrary '
        'function of the coordinates (add depends_on: [..., "t"] only if the user says it depends on '
        "time). `components` gives it explicitly in TEXT syntax (rho*cos(phi), r**2*sin(theta); 1 "
        "expression for a scalar, 3 for a vector). `smoothness` (c1, c2, smooth) is only what the USER "
        "states: without it a result that needs mixed partial derivatives to commute (curl of a "
        "gradient, divergence of a curl) is withheld; ask the user, never declare it yourself.",
    )
    constants: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Names of constants (k, mu_0, c) that do not depend on position or time. Every symbol "
        "that is not a coordinate, t or a declared field must be listed here.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of constants (e.g. {"k": ["positive"]}). Do not add what the user did '
        "not state.",
    )
    action: Literal[
        "evaluate",
        "jacobian",
        "convert",
        "identities",
        "apply_identity",
        "substitute",
        "apply",
        "derive",
        "integrate",
        "distributional",
    ] = Field(
        default="evaluate",
        description="evaluate: compute the expression in the components of the system. jacobian: the "
        "Jacobian, determinant and scale factors of the map to Cartesian coordinates. convert: re-express "
        "an expression of EXPLICIT fields in the system `to`. identities: list the handbook identities "
        "that match a part of the expression (applies none). apply_identity: apply `rule_id` at `path` "
        "(or right to left with reverse=true), checked by comparing the whole expressions before and "
        "after. substitute: replace one side of a premise the USER gave by the other. apply: apply "
        "`operator` to both sides of an equation (`expression` is `lhs = rhs`). derive: search a chain "
        "of identity (and premise) steps to `target`, or to a smaller form without one. integrate: a line, "
        "flux, volume integral or one of the three theorems, over a domain the USER gives (see `integral`). "
        "distributional: the DISTRIBUTIONAL divergence of a point-source Coulomb field C (r-a)/|r-a|^3, "
        "a spherical radial field h(r) rhat/r^2, or the "
        "Laplacian of C/|r-a| or a radial profile divided by r^n. For an unspecified numerator declare a scalar field with depends_on=['r'] and use its name in the expression. `expression` MUST contain the operator, e.g. "
        "\\nabla\\cdot\\left(\\frac{\\mathbf{r}}{r^{3}}\\right) in spherical coordinates (Cartesian: write "
        "|\\mathbf{r}|), never the field alone. The engine returns the classical value away from the source AND "
        "the delta term with its coefficient: use it for a delta function, a point charge, or a zero divergence "
        "with a nonzero flux; never write the coefficient yourself; put the user's own statement in `target`.",
    )
    inverse_power_extension: Literal["analytic_finite_part"] | None = Field(
        default=None,
        description="For distributional spatial gradients and Laplacians of spherical scalar inverse powers: set only if the user specifies analytic finite part at a common positive reference length.",
    )
    to: Literal["cartesian", "cylindrical", "spherical"] | None = Field(
        default=None, description="Target system for convert."
    )
    rule_id: str | None = Field(
        default=None,
        description="apply_identity: the handbook id of the identity, e.g. vector.curl_curl (from a "
        "previous `identities` call).",
    )
    path: list[int] | None = Field(
        default=None,
        max_length=24,
        description="apply_identity or substitute: the part to act on, as the path the `identities` "
        "call listed ([] is the whole expression). Never guess it: list first when several places match.",
    )
    integral: (
        Literal[
            "line",
            "line_scalar",
            "flux",
            "volume",
            "gradient_theorem",
            "divergence_theorem",
            "stokes_theorem",
        ]
        | None
    ) = Field(
        default=None,
        description="integrate: to verify or compare both sides of Stokes' theorem use stokes_theorem, never flux. line (the work of a vector field along `curve`), line_scalar, flux "
        "(through `surface`), volume (of a scalar over `region`), gradient_theorem (scalar f along "
        "`curve`), divergence_theorem (vector F over `region`: the volume integral of div F and the flux "
        "through the box's outward faces, computed separately), stokes_theorem (vector F over `surface`: "
        "the flux of curl F and the circulation around the boundary). `expression` is the integrand; "
        "its fields need explicit `components`. The domain is NEVER invented: ask the user for the curve, "
        "surface or region and their orientation.",
    )
    curve: Curve | None = Field(
        default=None,
        description="A curve: the three coordinates of `coordinates` as text functions of one parameter "
        "with a range, traversed in the direction of increasing parameter.",
    )
    surface: Surface | None = Field(
        default=None,
        description="A surface: the three coordinates as text functions of two parameters over a "
        "rectangle. The orientation is the normal d_u r x d_v r: the ORDER of u and v is the orientation, "
        "so state it and never choose it for the user. The surface is only `q`, `u` and `v`; the FIELD is "
        "declared in `fields` in the system's own coordinates (x, y, z), never in u and v. Example shape "
        "(not a problem to copy): F = (y, z, x) over r(u, v) = (u, v, u + v), 0 <= u, v <= 2 is "
        "integral stokes_theorem, expression F, fields [{name: F, kind: vector, components: [y, z, x]}], "
        "surface {q: [u, v, u + v], u: {name: u, lower: 0, upper: 2}, v: {name: v, lower: 0, upper: 2}}.",
    )
    region: Region | None = Field(
        default=None,
        description="A coordinate box: (lower, upper) for each coordinate of the system, in order. "
        "Nothing else is accepted as a volume.",
    )
    reverse: bool = Field(default=False, description="Read the identity or premise right to left.")
    premises: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Field equations the USER stated, each `lhs = rhs` in the same syntax as the "
        "expression, e.g. \\nabla\\times\\mathbf{E} = -\\frac{\\partial\\mathbf{B}}{\\partial t}. "
        "Never invent or complete one: a result that uses a premise holds only given it, and Minerva does "
        "not check that the premise is true.",
    )
    premise_ids: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Handbook field equations (em.maxwell.faraday, em.maxwell.ampere_vacuum, ...) the USER "
        "chose to adopt as premises, listed by `electromagnetism` with action setup. Adopt one only when "
        "the user said to use that law; the equation then holds in the result only as a premise.",
    )
    premise: int | None = Field(
        default=None, ge=0, le=7, description="substitute: which premise (0-based) to use."
    )
    operator: Literal["grad", "div", "curl", "lap", "dt"] | None = Field(
        default=None, description="apply: the operator to apply to both sides."
    )
    target: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="derive: the expression to reach (same syntax as `expression`). distributional: the "
        "statement the USER made about the result, written as they wrote it (e.g. 4\\pi\\delta^{(3)}(\\mathbf{r}) "
        "or 0); the engine compares it exactly and says whether it holds.",
    )


class ElectromagnetismArgs(BaseModel):
    """Arguments of `electromagnetism`."""

    action: Literal[
        "setup", "derive", "field", "multipole", "boundary_value", "check_solution", "integral_law"
    ] = Field(
        description="integral_law: read an oriented SI law from the user verbatim (Gauss, Ampere, Faraday or Gauss_D). "
        "Pass only action. setup: list the derivations Minerva can carry out, the field equations (premises) each "
        "needs, and the field equations of the handbook the user may adopt. derive: carry one out. "
        "field: potential and electric field of point charges and/or a charge density at a point. "
        "multipole: monopole, dipole and quadrupole moments of point charges with a measured far-field "
        "check. boundary_value: Laplace or Poisson on a rectangle with Dirichlet data (a numerical "
        "approximation, shown only if two methods agree). check_solution: does a candidate potential "
        "satisfy Poisson's equation and the stated face values. All positions, charges, sizes and "
        "values come from the USER; never choose them. Units: k_e = 1/(4 pi epsilon_0). Cartesian only."
    )
    derivation: str | None = Field(
        default=None,
        max_length=40,
        description="derive: wave_equation_e, wave_equation_b, continuity, poynting, gauge_invariance, "
        "poisson or laplace.",
    )
    premise_ids: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="derive: the handbook field equations the USER chose to adopt as premises (from setup). "
        "Never adopt one the user did not choose; the result holds only given them.",
    )
    premises: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="derive: further field equations the USER stated, `lhs = rhs` in text syntax "
        "(curl(E) = -dt(B)).",
    )
    smoothness: Literal["c2", "smooth"] | None = Field(
        default=None,
        description="derive: the smoothness the USER stated for the fields (twice continuously "
        "differentiable, or smooth). Without it identities that need equal mixed partial derivatives are "
        "blocked; never add it yourself.",
    )
    charges: list[tuple[str, str, str, str]] = Field(
        default_factory=list,
        max_length=12,
        description="field/multipole: point charges as (q, x, y, z) text, e.g. ('q', '0', '0', 'd').",
    )
    point: tuple[str, str, str] | None = Field(
        default=None, description="field: where to evaluate (x, y, z), given by the user."
    )
    density: str | None = Field(
        default=None,
        max_length=200,
        description="field: charge density rho(x, y, z) as text syntax over `box`.",
    )
    box: list[tuple[str, str]] | None = Field(
        default=None,
        max_length=3,
        description="field (density) / check_solution: [(x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi)].",
    )
    direction: tuple[str, str, str] = Field(
        default=("0", "0", "1"), description="multipole: ray along which the far field is compared."
    )
    order: Literal[0, 1, 2] = Field(default=2, description="multipole: highest multipole kept.")
    side_a: str | None = Field(
        default=None, max_length=60, description="boundary_value: width (x)."
    )
    side_b: str | None = Field(
        default=None, max_length=60, description="boundary_value: height (y)."
    )
    bottom: str = Field(default="0", max_length=200, description="boundary_value: phi(x, 0), in x.")
    top: str = Field(default="0", max_length=200, description="boundary_value: phi(x, b), in x.")
    left: str = Field(default="0", max_length=200, description="boundary_value: phi(0, y), in y.")
    right: str = Field(default="0", max_length=200, description="boundary_value: phi(a, y), in y.")
    source: str | None = Field(
        default=None,
        max_length=200,
        description="boundary_value: Poisson source rho/eps0 in x, y (zero edges only); "
        "check_solution: the source in laplacian(phi) = -source.",
    )
    sample_points: list[tuple[str, str]] = Field(
        default_factory=list, max_length=6, description="boundary_value: interior points to report."
    )
    potential: str | None = Field(
        default=None, max_length=300, description="check_solution: candidate phi(x, y, z)."
    )
    faces: list[tuple[str, str]] = Field(
        default_factory=list,
        max_length=6,
        description="check_solution: (face, value) with face in x=lo, x=hi, y=lo, y=hi, z=lo, z=hi.",
    )
    constants: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="field/multipole/...: declared constant names.",
    )


class OdeAnalyzeArgs(OdeAnalyzeInput):
    """Arguments of `ode_analyze`: the equation(s) exactly as the user wrote them. `detail=qualitative`
    adds equilibria, linearisation and local stability (and a direction field with a window)."""


class OdeSymbolicArgs(OdeSolveInput):
    """Arguments of `ode_solve_symbolic`: `closed_form`, `series` or `perturbation`."""


class OdeNumericArgs(OdeNumericInput):
    """Arguments of `ode_solve_numerical`. Every number comes from the user."""


class IntegralConstraintArg(BaseModel):
    integrand: str = Field(
        max_length=MAX_INPUT, description="G in the constraint: integral of G dt = value, LaTeX."
    )
    multiplier: str = Field(
        max_length=32,
        description="The constant multiplier's name: a Greek name written without the backslash (lambda, mu) or one letter, optionally with a subscript.",
    )
    value: str | None = Field(
        default=None,
        max_length=200,
        description="The prescribed value of the integral, only if the user gave it.",
    )


class PointwiseConstraintArg(BaseModel):
    expression: str = Field(
        max_length=MAX_INPUT, description="g, or `lhs = rhs`, in LaTeX; no derivatives."
    )
    multiplier: str = Field(
        max_length=32,
        description="The multiplier function's name: a Greek name written without the backslash (lambda, mu) or one letter, optionally with a subscript.",
    )


class VariationArgs(BaseModel):
    """Arguments of `variation`. The whole functional is sent every time: nothing is remembered."""

    action: Literal["analyze", "first", "second", "first_integrals", "evaluate"] = Field(
        default="first",
        description="analyze: structure (orders, regularity, boundary slots, next steps); first: the "
        "first variation with every integration by parts, the Euler-Lagrange equations of any order, the "
        "complete boundary form and the natural boundary conditions; second: the second variation as a "
        "quadratic form; first_integrals: quantities constant along every solution of the Euler-Lagrange "
        "equations (the Beltrami/energy integral when the integrand has no explicit dependence on the "
        "variable, and momenta of cyclic functions), each checked along random paths; with `paths`, first and "
        "first_integrals also say whether the USER's own path is stationary; evaluate: the number S along the path(s) the USER gives in `paths` "
        "(corners, pieces and integrable singular ends are handled; several paths are listed side by side), with "
        "their bounds and `values`. Verifying by finite differences and finding stationary paths are run by "
        "the USER from the card: you cannot run them.",
    )
    integrand: str = Field(
        max_length=MAX_INPUT,
        description="The integrand L of the action S = integral of L dt, as LaTeX, using the unknown "
        "functions and their derivatives: x, \\dot{x}, \\ddot{x}, \\dddot{x}, x^{(4)}; with another independent "
        "variable y the derivative of x is \\frac{dx}{dy} (or x'), \\frac{d^2x}{dy^2}; write no other "
        "d-notation. Example: "
        "\\frac{m}{2}\\dot{x}^2+\\frac{\\alpha}{2}\\ddot{x}^2-V(x). Ask the user for it; never invent one.",
    )
    variable: str = Field(default="t", max_length=32, description="The independent variable")
    functions: list[str] = Field(
        min_length=1,
        max_length=4,
        description='The unknown functions of the variable, e.g. ["x"] or ["x", "y"].',
    )
    given_functions: list[FunctionDecl] = Field(
        default_factory=list,
        max_length=8,
        description='Given (not unknown) functions used in the integrand, e.g. [{"name": "V", "args": '
        '["x"]}] for V(x). A function must be declared before it is written V(x).',
    )
    lower: str | None = Field(
        default=None,
        max_length=200,
        description="The lower bound, only if the user gave it (else a)",
    )
    upper: str | None = Field(
        default=None,
        max_length=200,
        description="The upper bound, only if the user gave it (else b)",
    )
    lower_term: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="A term of the action evaluated at the lower end, in the unknowns and their "
        "derivatives there, e.g. \\frac{k}{2}x^2. Only if the user stated it.",
    )
    upper_term: str | None = Field(
        default=None, max_length=MAX_INPUT, description="Same, at the upper end"
    )
    conditions: list[EndpointCondition] = Field(
        default_factory=list,
        max_length=64,
        description="Endpoint conditions the USER stated: kind fixed (with its value) or free, for a "
        "function, a derivative order and an end (lower or upper). Never default, infer or complete "
        "them: a derivative that is not listed is left undecided and its boundary term is kept.",
    )
    integral_constraints: list[IntegralConstraintArg] = Field(
        default_factory=list,
        max_length=3,
        description="Isoperimetric constraints the USER stated, integral of G dt = value: each has the "
        "`integrand` G, the name of a constant Lagrange `multiplier` (a Greek name such as lambda, no "
        "backslash, or one letter; the user's, or one that appears nowhere in the problem) and the prescribed `value` if the user gave it. Minerva "
        "builds the augmented functional and never solves for a multiplier or the value; normality of the "
        "constraint is not checked. Never add a constraint the user did not state.",
    )
    pointwise_constraints: list[PointwiseConstraintArg] = Field(
        default_factory=list,
        max_length=3,
        description="Holonomic constraints the USER stated, g(unknown functions, variable) = 0 with no "
        "derivatives: each has the `expression` (g, or `lhs = rhs`) and the name of a multiplier FUNCTION "
        "lambda(t). The constraint itself is returned as the multiplier's equation. Never add one the user "
        "did not state.",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of symbols (e.g. {"alpha": ["positive"]}). Do not add any the user did not state.',
    )
    paths: list[VariationPathArg] = Field(
        default_factory=list,
        max_length=6,
        description="evaluate, first, first_integrals: the path or paths the USER gave, one entry each. Ask if evaluate has none.",
    )
    values: dict[str, str | int | float] = Field(
        default_factory=dict,
        max_length=32,
        description="With `paths`: the USER's numbers for the parameters of the integrand, bounds and paths, "
        'e.g. {"m": 1, "A": "1/2"}. A missing one is refused by name: ask, never fill it in.',
    )


def variation_input(args: VariationArgs, ctx: ToolContext) -> VariationInput:
    payload: dict[str, Any] = {**args.model_dump(), **path_payload(args), "format": "latex"}
    numeric = dict(ctx.numeric)
    if "action" in numeric:
        payload["action"] = numeric.pop("action")
    payload.update(numeric)
    return VariationInput(**payload)


class DistributionArgs(SimplifyArgs):
    latex: str = Field(
        max_length=MAX_INPUT,
        description="LaTeX expression with Dirac delta or Heaviside functions, as the user wrote it: "
        "\\delta(x-a), \\theta(x), or the explicit \\operatorname{DiracDelta}(x-a) and "
        "\\operatorname{Heaviside}(x). A user who writes Heaviside(...) or DiracDelta(...) by name has "
        "said what it is: send \\operatorname{Heaviside}(...) or \\operatorname{DiracDelta}(...), never "
        "\\theta or \\delta. \\delta(...) and \\theta(...) are read as distributions only after "
        "the USER confirms it on the card; do not rewrite them yourself. For integrate give only the "
        "integrand (no \\int, no dx).",
    )
    action: Literal["simplify", "integrate", "differentiate"] = Field(
        default="simplify",
        description="simplify: normal form sum c_i delta(x - x_i). integrate: needs `lower` and `upper` "
        "(numbers, oo, -oo). differentiate: the distributional derivative of steps and smooth terms.",
    )
    variable: str = Field(
        default="x",
        max_length=32,
        description="The real variable. Declare it real in `assumptions`; distributions need a real line.",
    )
    lower: str | None = Field(default=None, max_length=64, description="Lower limit (integrate)")
    upper: str | None = Field(default=None, max_length=64, description="Upper limit (integrate)")
    endpoint: Literal["half", "include", "exclude"] | None = Field(
        default=None,
        description="How a delta exactly on an integration limit counts. Set it ONLY if the USER chose "
        "one; never choose it yourself. Without it such an integral is reported as ambiguous.",
    )


class IntegrateArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=MAX_INPUT, description="The integrand, in LaTeX, e.g. x\\cos x (no \\int or dx)"
    )
    variable: str = Field(
        min_length=1, max_length=32, description="The variable of integration, e.g. x"
    )
    lower: str | None = Field(
        default=None,
        max_length=200,
        description="Lower bound in LaTeX: a number (0, \\frac{\\pi}{2}, never pi/2), -\\infty, or "
        "in declared parameters (L). Both bounds or neither.",
    )
    upper: str | None = Field(
        default=None,
        max_length=200,
        description="Upper bound in LaTeX: a number, \\infty, or in declared parameters (t^2).",
    )
    parameter: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description="Optional: d/d(parameter) of the definite integral (Leibniz rule).",
    )
    strategy: StrategyName | None = Field(
        default=None,
        description="Optional. Leave it out first. After a failed or unexplained result, the "
        "`strategy` block of the card lists the techniques that apply (suggestions): call again "
        "with one of them (substitution, parts, trigonometric, partial_fractions, parity, "
        "reflection, frullani, schwinger, parameter_differentiation, numerical), or `auto` to get "
        "a result explained by the technique that finds it. Never invent a technique.",
    )
    kind: Literal["ordinary", "improper", "principal_value"] | None = Field(
        default=None,
        description="Only as the USER said it; never choose principal_value.",
    )
    target: str | None = Field(
        default=None,
        max_length=400,
        description="The USER's claimed value (LaTeX), checked.",
    )
    convergence_only: bool = Field(default=False, description="The user asks only if it converges.")
    bound_order: Literal["lower_lt_upper", "upper_lt_lower"] | None = Field(
        default=None,
        description="Only if the USER stated which bound is smaller. Never infer.",
    )


class IdentitiesArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    query: str = Field(default="", max_length=200, description="Optional extra search words")


class TensorArgs(BaseModel):
    expression: str = Field(
        max_length=MAX_INPUT,
        description="In text syntax (not LaTeX), e.g. S(a,b)*A(-a,-b); a leading - lowers an index",
    )
    tensors: dict[str, TensorSpec] = Field(description="Rank and symmetry of every tensor used")
    dimension: int = Field(default=4, ge=1, le=64)


class SolveArgs(BaseModel):
    equation: str = Field(
        max_length=MAX_INPUT,
        description="A polynomial equation in LaTeX with one = sign, e.g. x^3+x^2+x+1=0",
    )
    variable: str | None = Field(
        default=None, max_length=32, description="The unknown, if the equation has several symbols"
    )
    assumptions: dict[str, list[str]] = Field(default_factory=dict)


class LagrangianArgs(BaseModel):
    lagrangian: str = Field(
        max_length=MAX_INPUT,
        description=r"L(q, qdot, t) in LaTeX, using \dot{q} for velocities, e.g. \frac12 m\dot{x}^2 - \frac12 k x^2",
    )
    coordinates: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Names of the generalised coordinates, e.g. ['r', 'theta']",
    )
    time: str = Field(
        default="t",
        max_length=16,
        description="Name of the time symbol; not a coordinate's name (with a coordinate `t`, use `s`).",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Only properties explicitly supplied by the user. Omit when unstated. "
        "Never infer positive or nonzero from a physical name or a denominator.",
    )


class AnalyzeLagrangianArgs(LagrangianArgs):
    format: SyntaxChoice = Field(
        default="auto",
        description="Syntax of `lagrangian`: LaTeX (\\dot{\\theta}) or text (theta_dot, sin(theta)*phi_dot^2). "
        + FORMAT_DESCRIPTION,
    )


class RouthReduceArgs(AnalyzeLagrangianArgs):
    cyclic: list[str] = Field(
        min_length=1,
        max_length=7,
        description="The coordinates to remove, each one the Lagrangian does not contain (cyclic), e.g. ['t'] "
        "or ['phi']. Their momenta are held fixed as the symbols p_{t}, p_{\\phi}: there is no argument for a "
        "value or another name.",
    )


class EffectivePotentialArgs(BaseModel):
    """Arguments of `effective_potential`. The whole problem is sent every time: nothing is remembered."""

    coordinates: list[str] = Field(
        min_length=2,
        max_length=4,
        description='Coordinate names in order, as for `geometry`: ["t", "r", "theta", "phi"].',
    )
    metric: list[list[str]] = Field(
        min_length=2,
        max_length=4,
        description="The metric components g_{mu nu} as an n by n grid of strings in one syntax (see `format`), "
        "exactly as for `geometry`. Ask the user for the metric; never invent one. No unspecified functions.",
    )
    format: SyntaxChoice = Field(
        default="auto",
        description="Syntax of `metric` and `fixed`: LaTeX or text, the same for every entry. "
        + FORMAT_DESCRIPTION,
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description='Properties of symbols (e.g. {"M": ["positive"], "r": ["positive"]}). Every real parameter '
        "must be declared: a symbol with no assumption is a complex number and has no real radial velocity. "
        "Do not add assumptions the user did not state.",
    )
    cyclic: list[str] = Field(
        min_length=1,
        max_length=3,
        description="The cyclic coordinates whose momenta are held fixed, the one that plays the energy FIRST: "
        '["t", "phi"] for a static, spherically symmetric metric. Each momentum stays the symbol p_{c}; there is no '
        "argument for a value or another name (E = -p_t is the user's own step).",
    )
    radial: str = Field(
        min_length=1,
        max_length=16,
        description="The coordinate the radial equation is written in, for example r. The coordinates are exactly "
        "`cyclic`, `radial` and the keys of `fixed`.",
    )
    fixed: dict[str, str] = Field(
        default_factory=dict,
        description='Coordinates restricted to a plane, with their value: {"theta": "\\pi/2"}. Refused unless the '
        "geodesic equations are computed to keep the coordinate there (the equatorial restriction is never assumed).",
    )
    normalisation: str = Field(
        min_length=1,
        max_length=24,
        description="The number kappa in g(v, v) = kappa, a rational number: -1 for a timelike geodesic and 0 for a "
        "null one (signature -+++). It is the USER's choice and has no default: ask which they want, never choose "
        "it yourself.",
    )


class TimeDerivativeArgs(SimplifyArgs):
    format: SkipJsonSchema[SyntaxChoice] = "latex"
    latex: str = Field(
        max_length=MAX_INPUT,
        description=r"The quantity in LaTeX, using q for coordinates and \dot{q} for velocities, e.g. "
        r"\mu r^2 \dot{\theta}. Not an equation: send only the expression.",
    )
    coordinates: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Names of the coordinates that change along the motion, e.g. ['r', 'theta']. "
        "Every velocity in the expression must belong to one of them.",
    )
    lagrangian: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description=r"Optional L(q, qdot, t) of the system in LaTeX, as an expression (not 'L = ...'). Given, the "
        "derivative is also evaluated on that system's equations of motion and says whether it vanishes "
        "there (is constant along its motions).",
    )
    time: str = Field(
        default="t",
        max_length=16,
        description="Name of the time symbol; not a coordinate's name (with a coordinate `t`, use `s`).",
    )


class ExpandMotionArgs(LagrangianArgs):
    equilibrium: dict[str, str] = Field(
        default_factory=dict,
        description="Equilibrium value of each coordinate as text (numbers, pi, or the Lagrangian's "
        'parameters), e.g. {"theta": "pi"} or {"x": "m*g/k"}. Coordinates left out are 0. Only an '
        "equilibrium is accepted; Minerva checks that it is one.",
    )
    order: int = Field(
        default=3,
        ge=1,
        le=12,
        description="Highest degree in the deviations kept in the accelerations, 1 to 12. "
        "1 gives the linearised equations.",
    )


class PerturbationArgs(LagrangianArgs):
    small_parameter: str | None = Field(
        default=None,
        max_length=32,
        description="Name of a parameter of L that is small, e.g. the coefficient of a quartic term "
        "(the system must be a linear oscillator when it is 0). Leave empty to use the amplitude of the "
        "initial displacement as the small parameter, which suits the pendulum and any smooth well.",
    )
    equilibrium: str = Field(
        default="0",
        max_length=64,
        description="Equilibrium value of the single coordinate (number, pi, or the parameters of L).",
    )
    order: int = Field(
        default=2,
        ge=1,
        le=6,
        description="Highest power of the small parameter kept, 1 to 6.",
    )
    compare: CompareRequest | None = Field(
        default=None,
        description="Optional numerical comparison. Only with numbers the USER gave you: values of every "
        "parameter of L, the small parameter or amplitude, and an end time. Never choose them yourself.",
    )


class InvariantArgs(BaseModel):
    lagrangian: str = Field(
        max_length=MAX_INPUT,
        description=r"L(q, qdot) in LaTeX, using \dot{q} for velocities. The same Lagrangian as for analyze_lagrangian.",
    )
    format: SyntaxChoice = Field(
        default="auto",
        description="Syntax of `lagrangian`: LaTeX or text (theta_dot). " + FORMAT_DESCRIPTION,
    )
    coordinates: list[str] = Field(
        min_length=1,
        max_length=3,
        description="Names of the generalised coordinates (at most 3), e.g. ['r', 'theta']",
    )
    angles: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="The coordinates that are angles (periodic), e.g. ['theta']. Only those are searched "
        "with cos and sin; every other coordinate with powers. Say so to the user if you chose them.",
    )
    degree: int = Field(
        default=2, ge=1, le=2, description="Highest degree in the velocities that is searched"
    )
    power_bound: int = Field(
        default=3, ge=0, le=4, description="Powers q^a with |a| at most this are searched"
    )
    harmonics: int = Field(
        default=1, ge=1, le=2, description="Highest harmonic of an angle that is searched"
    )
    time: str = Field(
        default="t",
        max_length=16,
        description="Name of the time symbol; not a coordinate's name (with a coordinate `t`, use `s`).",
    )
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Only properties explicitly supplied by the user. Omit when unstated. "
        "Never infer positive or nonzero from a physical name or a denominator.",
    )


class DiscoveryArgs(BaseModel):
    lagrangian: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description=r"L(q, qdot), using \dot{q} for velocities in LaTeX and q_dot in text syntax (see `format`). "
        "Give exactly one of `lagrangian` and `hamiltonian`.",
    )
    hamiltonian: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="H(q, p), with the canonical momenta as symbols such as p_x or p_\\theta (p_theta in text "
        "syntax), in the syntax `format` names.",
    )
    format: SyntaxChoice = Field(
        default="auto",
        description="Syntax of `lagrangian` or `hamiltonian`: LaTeX or text (theta_dot). "
        + FORMAT_DESCRIPTION,
    )
    coordinates: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Names of the generalised coordinates (the search supports at most 4; more is refused "
        "with the reason and nothing is searched), e.g. ['r', 'theta']",
    )
    momenta: list[str] | None = Field(
        default=None,
        max_length=8,
        description="Hamiltonian only: the momentum symbols in the order of the coordinates. Default p_<coordinate>.",
    )
    angles: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Optional: coordinates known to be angles. Not needed: angles are detected (a coordinate "
        "that appears only through cos and sin, or that does not appear in the equations at all).",
    )
    budget: Literal["quick", "standard", "thorough"] = Field(
        default="standard",
        description="How far the search may go. Use the default unless the user asks for more or less.",
    )
    degree: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Advanced, only on request: pin one family (momentum degree)",
    )
    power_bound: int | None = Field(
        default=None, ge=0, le=4, description="Advanced, only on request: pin one family (powers)"
    )
    harmonics: int | None = Field(
        default=None,
        ge=1,
        le=2,
        description="Advanced, only on request: pin one family (harmonics)",
    )
    time_degree: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="Advanced, only on request: pin one family (powers of t)",
    )
    time: str = Field(
        default="t",
        max_length=16,
        description="Name of the time symbol; not a coordinate's name (with a coordinate `t`, use `s`).",
    )
    assumptions: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_function(self) -> DiscoveryArgs:
        if (self.lagrangian is None) == (self.hamiltonian is None):
            raise ValueError("give exactly one of lagrangian and hamiltonian")
        return self


class MotionArgs(MotionRequest):
    """Arguments of integrate_motion: the engine's own request model (also the JSON schema)."""


class DimensionalArgs(BaseModel):
    quantities: list[QuantitySpec] = Field(
        min_length=1,
        max_length=16,
        description="Every quantity of the problem. Each has a name (letters, digits, underscore: "
        "theta, rho, x_0), exactly one of `unit` (SI base or derived units: kg, m, s, A, K, mol, cd, N, J, "
        "W, Pa, Hz, C, V, F, ohm, S, Wb, T, H, rad; e.g. 'kg m/s^2') or `kind` (a named quantity such as "
        "'velocity', 'density', 'dynamic viscosity', 'surface tension'), and optionally `meaning`.",
    )
    unknown: str | None = Field(
        default=None,
        max_length=32,
        description="Name of the quantity to find, if there is one. Enables the missing-quantity check.",
    )
    repeating: list[str] = Field(
        default_factory=list,
        max_length=16,
        description="Optional: quantities to use as repeating variables (e.g. rho, v, D for pipe flow).",
    )


class UnitsCheckArgs(BaseModel):
    equation: str = Field(
        max_length=MAX_INPUT,
        description="An equation in LaTeX, e.g. F = m a. Symbol names must match `quantities` "
        "(Greek letters by name: \\theta is `theta`). A bare E is an ordinary symbol here (an energy).",
    )
    quantities: list[QuantitySpec] = Field(
        min_length=1,
        max_length=16,
        description="Unit or kind of every symbol in the equation, except the ones in `unknown`. "
        "Never give a quantity the user is asking about an entry here. A unit or kind you were not "
        "told is an assumption: the card says so. `x_dot` and `x_ddot` need no entry when `x` has one.",
    )
    unknown: list[str] = Field(
        default_factory=list,
        max_length=4,
        description='Names whose unit or dimension is wanted ("what are the units of C_3?"): put the '
        "equation that defines it in `equation` and its name here, with no entry in `quantities`. The "
        "dimension is found from the equation and the other symbols' units; if it is not fixed, the "
        "result says which stay free.",
    )


class SearchArgs(BaseModel):
    query: str = Field(max_length=200, description="Words describing the formula or method")
    chapter: str | None = Field(default=None, max_length=64)
    kind: str | None = Field(default=None, max_length=32)
    limit: int = Field(default=6, ge=1, le=10)


class EntryArgs(BaseModel):
    id: str = Field(max_length=80, description="Handbook entry id, e.g. trig.pythagorean")


class LoadToolsArgs(BaseModel):
    groups: list[str] = Field(
        min_length=1,
        max_length=11,
        description="Names of the tool groups to load, from the list in the system prompt "
        '(for example ["matrix"]). Their tools are available from the next step.',
    )


def _as_read(latex: str | None) -> str:
    """`input_as_read=$...$; ` once the input was read, nothing when it could not be (never `$None$`)."""
    return f"input_as_read=${latex}$; " if latex else ""


def _expr_format(args: SimplifyArgs) -> Literal["latex", "text"]:
    return "text" if getattr(args, "format", "latex") == "text" else "latex"


def _expr(args: SimplifyArgs) -> ExpressionInput:
    """The formula as the tool reads it: LaTeX unless the tool takes a `format` and it says text."""
    return ExpressionInput(
        input=args.latex,
        format=_expr_format(args),
        assumptions=args.assumptions,
    )


ODE_SOLVERS = frozenset({"ode_solve_symbolic", "ode_solve_numerical"})
NEEDS_CHOICE = (
    "The user has not said which method to use and several apply. Do not run one: list the applicable "
    "methods from the analysis, in its order, with what each needs and its limits, and ask which one to "
    "run. Stop calling tools."
)


def _error(
    tool: str, message: str, category: str = "tool_failure", arguments_valid: bool = True
) -> ToolOutput:
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="error",
        title="Could not run",
        data={"message": message},
    )
    return ToolOutput(
        card=card,
        for_model=f"error: {message}",
        status="error",
        evidence=Evidence(check="none", accepted=False, reason="error"),
        arguments_valid=arguments_valid,
        error_category=category,
    )


# --- tool implementations ----------------------------------------------------------------------
MAX_STEPS_FOR_MODEL = 6
LONG_RESULT = 800  # characters of LaTeX; a longer total derivative stays on the card
# What a result id of `time_derivative` names. The conclusion on the equations of motion has no id (a plain 0
# would drop the system it was decided on), so the model is told, never left to guess.
TOTAL_DERIVATIVE_HANDLE_NOTE = (
    "reuse: the result id below names the total derivative as computed, before any equations of motion are "
    "used; the conclusion on the equations of motion is a separate statement about the Lagrangian given and "
    "has no result id, so it cannot be reused by @rN or @eN (state it in words); "
)


NOT_APPLIED = "a handbook identity that was not applied: its conditions are not established"
NOT_VERIFIED = "a candidate that was not verified"


def _chain_lines(result: TransformResponse) -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """What the model may quote about a chain: each step's identity, forms and evidence.

    Returns the lines, the formulas the verified chain produced, and the formulas that are only quoted
    (statements of identities that were not applied).
    """
    lines: list[str] = []
    known: list[str] = []
    quoted: list[tuple[str, str]] = []
    for i, step in enumerate(result.steps[:MAX_STEPS_FOR_MODEL], start=1):
        v = step.verification
        evidence = (
            f"checked numerically at {v.numeric_points_agreed}/{v.numeric_points_checked} "
            f"points; symbolic_zero={v.symbolic_zero}{_probe_cut_note(v)}"
        )
        entry = result.entries.get(step.name)
        if step.kind == "rule" and entry is not None:
            how = f"{step.name} ({entry.title}, read {step.direction}); statement=${entry.statement_latex}$"
            known.append(entry.statement_latex)
        else:
            how = f"{step.name} (a SymPy move, not a handbook identity)"
        lines.append(
            f"- step {i}: {how}; ${step.before_latex}$ -> ${step.after_latex}$; {evidence}"
        )
        known += [step.before_latex, step.after_latex]
    for b in result.blocked:
        entry = result.entries.get(b.rule_id)
        needs = ", ".join(f"{c.variable} {c.assumption}" for c in b.unmet_conditions)
        lines.append(
            f"- NOT APPLIED, conditions not provable from the declared assumptions: {b.rule_id} "
            f"matches ${b.matched_latex}$ but needs: {needs}. Ask whether they hold; this is not a result"
            + (f"; statement=${entry.statement_latex}$" if entry else "")
        )
        if entry:
            quoted.append((entry.statement_latex, NOT_APPLIED))
    for alt in result.alternatives:
        lines.append(f"- other form: ${alt.result_latex}$ ({len(alt.steps)} steps)")
        known.append(alt.result_latex)
    return lines, known, quoted


def run_simplify(args: SimplifyToolArgs, ctx: ToolContext) -> ToolOutput:
    result = simplify_expression(ctx.kb, ctx.engine, _expr(args), args.goal, args.target)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="simplify",
        type="simplify",
        title="Simplify",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    v = result.verification
    head = (
        f"status={result.status.value}; goal={args.goal}; {_as_read(result.input_latex)}"
        + (
            f"result=${result.result_latex}$; "
            + (f"decimal={result.decimal}; " if result.decimal is not None else "")
            if result.status.value == "ok"
            else (
                "result=none (the input could not be read, so nothing was simplified; "
                "fix the input as the message says and send it again); "
                if result.status.value == "parse_error"
                else f"value=${result.result_latex}$, decimal={result.decimal} (the input is a number"
                + (", already in simplest form" if result.status.value == "unchanged" else "")
                + "; this is the result); "
                if result.decimal is not None
                else "result=none (the input is unchanged: no rewrite was applied, so there is no "
                "simplified form to report; this is the answer. Do not send the same input to another tool, and do not tell the user that "
                "no simpler form exists. If you have a simpler form in mind, test it once with "
                "`check_identity`: this expression = your form); "
            )
        )
        + (
            f"end to end: numeric {v.numeric_points_agreed}/{v.numeric_points_checked}, "
            f"symbolic_zero={v.symbolic_zero} "
            f"({'symbolic and numeric evidence' if v.symbolic_zero else 'numeric evidence only, not a proof'})"
            f"{_probe_cut_note(v)}; "
            + (
                "valid only where " + ", ".join(f"${r}$" for r in result.restrictions_latex) + "; "
                if result.restrictions_latex
                else ""
            )
            if v
            else ""
        )
        + result.message
    )
    if (
        result.status.value == "unchanged"
        and result.decimal is None
        and _ROOT_OR_ABS.search(result.input_latex or "")
    ):
        head += "; " + _ROOT_HINT
    lines, known_steps, quoted = _chain_lines(result)
    known = [x for x in (result.input_latex, result.result_latex) if x] + known_steps
    if result.status.value == "ok":
        # Where the result holds is the engine's own statement, like the restrictions of the other tools:
        # a reply that repeats it is not an invention.
        known += result.restrictions_latex
    return ToolOutput(
        card,
        "\n".join([head, *lines]),
        known,
        result.status.value,
        quoted_latex=quoted,
        gave_value=result.decimal is not None,
    )


# QA 2026-12-22 (m10): `simplify` left two roots alone and the reply then guessed that they were equal.
_ROOT_OR_ABS = re.compile(r"\\sqrt|\\left\||\\lvert|\^\{\\frac\{\d+\}\{2\}\}")
_ROOT_HINT = (
    "to compare this with another form, call `check_identity` on the equation. If the sign of a difference decides "
    "it (h > R), write h = R + d with d declared positive in both sides"
)


def _enumeration_note(e: Any) -> str:
    """What was enumerated, worded as the engine words it: exact, only for the listed values."""
    domains = "; ".join(f"{n} in {{{', '.join(v)}}}" for n, v in e.domains.items())
    tables = f"; table entries read as atomic symbols: {', '.join(e.tables)}" if e.tables else ""
    return (
        f"finite enumeration, EXACT (no sampling): {e.statement} ({e.assignments_checked} of "
        f"{e.assignments_total} assignments judged; domain used: {domains}{tables}); "
        "say 'proved for these values' only for holds_on_all and claim nothing about other values"
    )


# Tutoring QA 2026-12-22: a wrong intercept was called correct after `(a-b)^2 = (b-a)^2` was proved. The verdict was
# right and said nothing about the user's formula.
_SIDES_ONLY = (
    "this shows only that these two sides are equal: it confirms a formula of the user only if that formula is one "
    "side and the other side comes from the problem itself"
)


TO_SOLVE_HINT = (
    "To find the values that satisfy it, or to check values you already have, call solve_conditions with all the "
    "conditions and their unknowns (at most five; group `algebraic`), or solve_polynomial for one polynomial "
    "equation. Do not send it here again."
)


def run_check_identity(args: CheckIdentityArgs, ctx: ToolContext) -> ToolOutput:
    """Is the user's one equation an identity? The engine's verdict, with the point where it fails."""
    result = ctx.engine.check_identity(
        args.latex,
        args.assumptions,
        max_input_chars=CHECK_IDENTITY_MAX_INPUT,
        finite_domains=args.finite_domains or None,
        along=args.along.model_dump(mode="json") if args.along else None,
        sample_means=args.sample_means,
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="check_identity",
        type="identity",
        title="Is it an identity?",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    parts = [f"status={result.status.value}"]
    if result.verdict:
        parts.append(f"verdict={result.verdict}")
    if result.lhs_latex and result.rhs_latex:
        parts.append(f"equation as read: ${result.lhs_latex} = {result.rhs_latex}$")
    known: list[str] = []
    v = result.verification
    if result.verdict in ("proved_equal", "numerically_equal"):
        known.append(f"{result.lhs_latex} = {result.rhs_latex}")
        if v is not None:
            parts.append(
                f"numeric {v.numeric_points_agreed}/{v.numeric_points_checked}, "
                f"symbolic_zero={v.symbolic_zero} "
                f"({'symbolic and numeric evidence' if v.symbolic_zero else 'numeric evidence only, not a proof'})"
            )
        parts.append(_SIDES_ONLY)
    a = result.along
    if a is not None:
        sym, num = a.symbolic, a.numeric
        parts.append(
            f"along the ODE (independent variable {a.independent}): F=${a.f_latex}$, G=${a.g_latex}$, "
            f"dF/d{a.independent} with the ODE substituted=${a.derivative_latex}$"
        )
        parts.append(
            f"symbolic leg: residual simplifies to zero={sym.zero}; sampled {sym.points_agreed}/{sym.points_checked}"
            + ("; an exact state breaks it" if sym.witness else "")
        )
        parts.append(
            "numeric leg: "
            + (
                f"{num.points_used} trajectories, largest relative defect {num.max_relative_defect:.1e}, "
                f"agreed={num.agreed}"
                if num.ran
                else "not run"
            )
        )
        parts.append(
            "proved" if a.proved else "not a proof (no symbolic zero with an agreeing numeric leg)"
        )
        if result.verdict in ("holds_along", "numerically_holds_along"):
            known.append(f"\\frac{{d}}{{d{a.independent}}} {a.f_latex} = {a.g_latex}")
    if v is not None and v.probes_cut_short:
        parts.append(_probe_cut_note(v).removeprefix("; "))
    if result.enumeration is not None:
        parts.append(_enumeration_note(result.enumeration))
    if result.condition:
        parts.append(f"condition: {result.condition}")
    cx = result.counterexample
    if cx is not None:
        point = ", ".join(f"${name} = {value}$" for name, value in cx.substitution.items())
        how = (
            "exact assignment from the listed values, no sampling"
            if cx.probe == "enumeration"
            else f"exact point, confirmed at 60 and 120 digits; found by a {cx.probe} probe"
        )
        parts.append(
            f"counterexample at {point}: left side ${cx.lhs_value}$, right side ${cx.rhs_value}$ ({how})"
        )
        known += [f"{name} = {value}" for name, value in cx.substitution.items()]
        known += [cx.lhs_value, cx.rhs_value]
        if cx.certified is not None and cx.certified.status == "certified":
            parts.append(describe_certified(cx.certified))
    text = "; ".join(parts) + "; " + result.message
    if result.status.value == "resource_limit" and "too long" in result.message:
        text += " " + TOO_LONG_HINT
    if result.status.value == "unsupported" and "an equation to solve" in result.message:
        text += " " + TO_SOLVE_HINT
    return ToolOutput(card, text, known, result.status.value)


def _differentiate_sum(args: DifferentiateArgs, ctx: ToolContext) -> ToolOutput:
    """A derivative of an expression with `\\sum`/`\\prod`: the sums tool's `differentiate` (term by term,
    verified on explicit instances), for one variable that is not an index and first order; else refused."""
    from minerva_engine import SumsInput
    from minerva_engine.models import Status

    from .stat_tools import SumsArgs, sums_output

    request = SumsInput(
        expression=_expr(args),
        action="differentiate",
        variable=args.variables[0].name,
    )
    sums_args = SumsArgs(
        latex=args.latex,
        assumptions=args.assumptions,
        action="differentiate",
        variable=request.variable,
    )
    if len(args.variables) != 1 or args.variables[0].order != 1:
        from minerva_engine.indexed.models import SumsResult

        refusal = SumsResult(
            status=Status.UNSUPPORTED,
            action="differentiate",
            reason="unsupported_form",
            message=(
                "a derivative of a sum is read for ONE variable and the FIRST order only: send one "
                "derivative per call (differentiate the result again for a second one)"
            ),
        )
        return sums_output(sums_args, request, refusal)
    return sums_output(sums_args, request, ctx.engine.sums(request))


def run_differentiate(args: DifferentiateArgs, ctx: ToolContext) -> ToolOutput:
    if re.search(r"\\(?:sum|prod)(?![A-Za-z])", args.latex):
        return _differentiate_sum(args, ctx)
    result = ctx.engine.differentiate(_expr(args), args.variables)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="differentiate",
        type="differentiate",
        title="Differentiate",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    v = result.verification
    text = (
        f"status={result.status.value}; {_as_read(result.input_latex)}"
        + (f"derivative=${result.result_latex}$; " if result.result_latex else "")
        + (
            "valid only where " + ", ".join(f"${r}$" for r in result.restrictions_latex) + "; "
            if result.restrictions_latex
            else ""
        )
        + (
            f"numerically checked: {v.steps_checked} step(s), numeric {v.points_agreed}/{v.points_checked} "
            f"({'+'.join(v.directions)} direction); "
            if v
            else ""
        )
        + result.message
        + "".join(f" note: {n}" for n in result.notes)
        + (_mixed_partial_note(result) if result.result_latex else "")
    )
    known = [
        x
        for x in (
            result.input_latex,
            result.notation_latex,
            result.result_latex,
            *(s.latex for s in result.steps),
        )
        if x
    ]
    return ToolOutput(
        card,
        text,
        [*known, *result.restrictions_latex],
        result.status.value,
        operation=_derivative_record(result, args),
    )


def _mixed_partial_note(result: DifferentiateResult) -> str:
    """Two variables in one call are one mixed partial. A model that wanted the two first derivatives of a
    log-likelihood read its correct 0 as a fault of the tool (QA chat b02)."""
    names = [v.name for v in result.variables]
    if len(names) < 2:
        return ""
    return (
        f" note: This is ONE derivative, by {' and then by '.join(names)} (a mixed partial), not the separate first "
        "derivatives. For a gradient or score equations, call the tool once per variable."
    )


def _derivative_record(
    result: DifferentiateResult, args: DifferentiateArgs
) -> dict[str, Any] | None:
    """The verified derivative as a typed record: one variable (a mixed partial is not linked), the numeric check passed."""
    if (
        result.status.value != "ok"
        or result.verification is None
        or not result.verification.passed
        or not result.input_latex
        or not result.result_latex
        or len(result.variables) != 1
    ):
        return None
    (variable,) = result.variables
    return OperationEvidence(
        kind="derivative",
        expression_latex=result.input_latex,
        variable=variable.name,
        order=variable.order,
        result_latex=result.result_latex,
        restrictions=result.restrictions_latex,
        assumptions={k: list(v) for k, v in args.assumptions.items()},
        basis="numeric",  # the derivative check has no symbolic zero: never "proved"
    ).model_dump()


def _constants_refusal(refusal: Refusal) -> ToolOutput:
    out = _error("time_derivative", refusal.message, "unsupported")
    diagnostic = InputDiagnostic(
        code=refusal.code, field="latex", symbols=list(refusal.symbols), recoverable=False
    )
    out.card.data["diagnostic"] = diagnostic.model_dump(mode="json")
    out.reason_code = refusal.code.value
    return out


def reference_refusal(tool: str, message: str, diagnostic: InputDiagnostic) -> ToolOutput:
    """The refusal of an `@eN` of the wrong kind for a field: typed, never run, never retried unchanged.

    The model sees the message and the `diagnostic:` line; the card carries the diagnostic; the log gets the code.
    """
    out = _error(tool, message, "invalid_arguments", arguments_valid=False)
    out.card.data["diagnostic"] = diagnostic.model_dump(mode="json")
    line = diagnostic_line("parse_error", diagnostic)
    if line is not None:
        out.for_model = f"{out.for_model}\n{line}"
    out.reason_code = diagnostic.code.value
    return out


def run_time_derivative(args: TimeDerivativeArgs, ctx: ToolContext) -> ToolOutput:
    expansion = expand_constants(args.latex, ctx.constants)
    if isinstance(expansion, Refusal):
        return _constants_refusal(expansion)
    # The system of the constants is the one whose equations of motion the zero is decided on, unless the
    # call names its own Lagrangian.
    lagrangian = args.lagrangian or (expansion.function if expansion else None)
    result = ctx.engine.time_derivative(
        _expr(args),
        args.coordinates,
        args.time,
        lagrangian,
        expansion.definitions if expansion else None,
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="time_derivative",
        type="differentiate",
        title="Total time derivative",
        data=result.model_dump(mode="json"),
    )
    v = result.verification
    text = (
        f"status={result.status.value}; {_as_read(result.input_latex)}"
        + (
            "constants replaced by their verified expressions from the earlier result: "
            + "; ".join(f"${d}$" for d in result.definitions_used)
            + "; "
            if result.definitions_used
            else ""
        )
        + (
            f"total time derivative=${result.result_latex}$; "
            if result.result_latex and len(result.result_latex) <= LONG_RESULT
            else (
                "total time derivative: a long expression, on the card and not repeated here "
                "(reuse it exactly by its result id, given below, never by retyping it); "
                if result.result_latex
                else ""
            )
        )
        + (
            TOTAL_DERIVATIVE_HANDLE_NOTE
            if result.result_latex and result.status.value == "ok"
            else ""
        )
        + (
            f"numerically checked along random motions: {v.points_agreed}/{v.points_checked} points; "
            if v
            else ""
        )
        + (
            "zero on the equations of motion of the Lagrangian given; "
            if result.zero_on_motion is True
            else (
                f"NOT zero on the equations of motion: ${result.on_motion_latex}$; "
                if result.zero_on_motion is False
                else ""
            )
        )
        + result.message
        + "".join(f" note: {n}" for n in result.notes)
    )
    known = [x for x in (result.input_latex, result.notation_latex, result.result_latex) if x]
    quoted: list[tuple[str, str]] = []
    if result.zero_on_motion is True and result.on_motion_latex:
        known.append(result.on_motion_latex)
    elif result.zero_on_motion is False and result.on_motion_latex:
        quoted.append(
            (
                result.on_motion_latex,
                "an exact substitution of the verified accelerations, not separately sampled",
            )
        )
    return ToolOutput(card, text, known, result.status.value, quoted_latex=quoted)


def run_series(args: SeriesArgs, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.series(_expr(args), args.variable, args.point, args.order)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="series",
        type="series",
        title="Series",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    v = result.verification
    text = (
        f"status={result.status.value}; {_as_read(result.input_latex)}"
        + (
            f"about {result.variable}=${result.point_latex}$, order {result.order}; "
            if result.point_latex
            else ""
        )
        + (
            f"series=${result.result_latex} + {result.remainder_latex}$; "
            if result.result_latex and result.remainder_latex
            else (f"series=${result.result_latex}$; " if result.result_latex else "")
        )
        + (
            f"numerically checked: coefficients (Cauchy integral) {'agree' if v.coefficients_passed else 'DISAGREE'}, "
            f"remainder order {'confirmed' if v.remainder_passed else 'NOT confirmed'}, "
            f"{v.parameter_sets_checked} parameter set(s); "
            if v
            else ""
        )
        + result.message
        + "".join(f" note: {n}" for n in result.notes)
        + (
            " Measured truncation error (not a bound): "
            + ", ".join(
                f"{m.absolute_error} at distance {m.distance}" for m in result.measured_errors
            )
            if result.measured_errors
            else ""
        )
    )
    known = [x for x in (result.input_latex, result.result_latex) if x]
    known += [t.coefficient_latex for t in result.terms]
    if result.result_latex and result.remainder_latex:
        known.append(
            f"{result.result_latex} + {result.remainder_latex}"
        )  # printed in the text above
    return ToolOutput(card, text, known, result.status.value, series=_series_record(result, args))


def _series_record(result: SeriesResult, args: SeriesArgs) -> dict[str, Any] | None:
    """The verified series as a typed record, or None unless the engine's checks passed."""
    if (
        result.status.value != "ok"
        or result.verification is None
        or not result.verification.passed
        or not result.input_latex
        or not result.variable
        or result.point_latex is None
        or not result.result_latex
    ):
        return None
    return SeriesEvidence(
        expression_latex=result.input_latex,
        variable=result.variable,
        centre_latex=result.point_latex,
        order=result.order,
        terms=[
            SeriesTermEvidence(power=t.power, coefficient_latex=t.coefficient_latex)
            for t in result.terms
        ],
        distances=[m.distance for m in result.measured_errors],
        assumptions={k: list(v) for k, v in args.assumptions.items()},
    ).model_dump()


def _integrate_call(args: IntegrateArgs, ctx: ToolContext) -> IntegrateResult:
    """The engine's answer. A numeric bound among the assumptions (`{"a": [">1"]}`) is the user's premise: it is
    used only if a message of theirs states it, and the result then holds given it."""
    signs, bounds = split_bounds(args.assumptions)
    if bounds and ctx.user_messages is not None:
        missing = unstated(bounds, ctx.user_messages)
        if missing:
            return IntegrateResult(
                status=Status.CONDITIONS_NOT_SATISFIED,
                variable=args.variable,
                message=(
                    f"Not computed: the user has not stated {', '.join(missing)}. A bound on a parameter is "
                    "theirs to give. Say that the value would need it and ask whether they mean that."
                ),
            )
    return ctx.engine.integrate(
        ExpressionInput(input=args.latex, format=_expr_format(args), assumptions=signs),
        args.variable,
        args.lower,
        args.upper,
        args.strategy,
        args.parameter,
        kind=args.kind,
        target=args.target,
        verdict_only=args.convergence_only,
        bound_order=args.bound_order,
        parameter_bounds=bounds or None,
    )


_ONE_BOUND = re.compile(
    r"\\?(?P<name>[A-Za-z]+(?:_\{?\w+\}?)?)\s*(?P<bound>(?:<|>|\\leq?|\\geq?)\s*-?\d+(?:\.\d+)?)"
)


def _bound_hint(result: IntegrateResult, args: IntegrateArgs) -> str:
    """How to pass a condition on a parameter that the user stated; empty when nothing asks for one."""
    needed = list(result.conditions_latex) if result.status.value != "ok" else []
    if result.improper is not None and result.improper.condition_latex and not result.result_latex:
        needed.append(result.improper.condition_latex)
    if not needed or not result.definite or result.given or split_bounds(args.assumptions)[1]:
        return ""
    example = '{"a": [">1"]}'
    if len(needed) == 1 and (one := _ONE_BOUND.fullmatch(needed[0].strip())):
        bound = one["bound"].replace(" ", "")
        example = json.dumps({one["name"].replace("{", "").replace("}", ""): [bound]})
    return (
        f" If the USER stated a numeric bound on the parameter that gives this, call again with it in "
        f"`assumptions`, for example {example} (keep the other assumptions); never supply one they did not state."
    )


def run_integrate(args: IntegrateArgs, ctx: ToolContext) -> ToolOutput:
    result = _integrate_call(args, ctx)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="integrate",
        type="integrate",
        title="Integrate",
        data={
            **result.model_dump(mode="json"),
            "original_request": args.model_dump(mode="json"),
        },
    )
    v = result.verification
    text = (
        f"status={result.status.value}; {_as_read(result.input_latex)}"
        + (f"{_result_word(result)}=${result.result_latex}$; " if result.result_latex else "")
        + _improper_text(result)
        + _claim_text(result)
        + _leibniz_text(result)
        + (f"approx={result.numeric}; " if result.numeric else "")
        + (
            f"numerically checked: numeric derivative {v.points_agreed}/{v.points_checked} "
            f"({'+'.join(v.directions)} direction, {v.branches_checked} case(s)); "
            if v and v.passed
            else ""
        )
        + (
            f"numerically checked: quadrature {q.points_agreed}/{q.points_checked} points; "
            if (q := result.quadrature) and q.passed
            else ""
        )
        + "".join(f"condition: ${c}$; " for c in result.conditions_latex)
        + "".join(
            f"HOLDS ONLY GIVEN ${g.latex}$, which the user stated (a premise Minerva did not check); "
            "say so and quote, never state it as unconditional; "
            for g in result.given
        )
        + result.message
        + "".join(f" note: {n}" for n in result.notes)
        + _bound_hint(result, args)
        + _strategy_text(result)
    )
    pv = (
        result.integral_kind == "principal_value" or result.evidence == "conditional"
    )  # a principal value or a result given a premise is quoted, never `known_latex`
    known = [
        x
        for x in (result.input_latex, result.notation_latex, None if pv else result.result_latex)
        if x
    ] + result.conditions_latex
    if (
        result.status.value == "ok"
        and result.definite
        and not pv
        and result.result_kind == "closed_form"
        and result.notation_latex
        and result.result_latex
        and result.evidence != "conditional"
    ):
        # The equation the tool verified (quadrature of this integral against this value), written out. The
        # integral alone is the user's input and stays quoted; the value alone is not a statement about it.
        known.append(f"{result.notation_latex} = {result.result_latex}")
    strategy = result.strategy
    if strategy is not None and result.status.value == "ok" and strategy.technique != "direct":
        known += [step.latex for step in strategy.steps]  # intermediate forms the engine printed
    # Leibniz rule: the boundary terms and the differentiated integral were checked only as parts of the
    # whole, so they are not known on their own. A representation (no `result_latex`, so no result id) is
    # not a closed form and stays quoted.
    return ToolOutput(
        card, text, known, result.status.value, operation=_integral_record(result, args)
    )


def _integral_record(result: IntegrateResult, args: IntegrateArgs) -> dict[str, Any] | None:
    """The verified integral as a typed record: a closed form whose own check passed (the numeric derivative of an
    antiderivative, the quadrature of a definite value), never a numerical estimate, a representation or a Leibniz result."""
    checked = (
        result.quadrature is not None and result.quadrature.passed
        if result.definite
        else result.verification is not None and result.verification.passed
    )
    if (
        result.status.value != "ok"
        or result.result_kind != "closed_form"
        or result.parameter is not None
        or result.leibniz is not None
        or result.integral_kind == "principal_value"
        or result.evidence
        == "conditional"  # holds given the user's premise: not evidence for a claim
        or result.claim_verdict is not None
        or not checked
        or not result.input_latex
        or not result.result_latex
        or not result.variable
        or (result.definite and not (result.lower_latex and result.upper_latex))
    ):
        return None
    symbolic = (
        not result.definite
        and result.verification is not None
        and result.verification.symbolic_zero is True
    )
    return OperationEvidence(
        kind="integral",
        expression_latex=result.input_latex,
        variable=result.variable,
        definite=result.definite,
        lower_latex=result.lower_latex if result.definite else None,
        upper_latex=result.upper_latex if result.definite else None,
        result_latex=result.result_latex,
        assumptions={k: list(v) for k, v in args.assumptions.items()},
        basis="symbolic" if symbolic else "numeric",
        restrictions=list(result.conditions_latex),
    ).model_dump()


def _result_word(result: IntegrateResult) -> str:
    if result.parameter is not None:
        return f"derivative with respect to {result.parameter}"
    if result.integral_kind == "principal_value":
        return "CAUCHY PRINCIPAL VALUE (not the value of the integral, which diverges)"
    return "value" if result.definite else "antiderivative"


def _claim_text(result: IntegrateResult) -> str:
    """The user's claimed value of a definite integral, compared with quadrature of the integrand by the engine."""
    if result.claim_verdict is None:
        return ""
    meaning = {
        "confirmed": "it agrees with quadrature of the integrand",
        "differs": "it DIFFERS from quadrature of the integrand",
        "not_confirmed": "it could NOT be compared; do not call it confirmed or wrong",
    }[result.claim_verdict]
    text = (
        f"the user's value: {result.claim_verdict}, {meaning} (the verified value is NOT shown and must not be "
        "stated or hinted at; say only whether theirs agrees, and that the check is numerical). "
    )
    if result.claim_note:
        text += (
            f"Why it could not be compared: {result.claim_note}. If the value can be written in a form that is "
            "read, call integrate again with the target rewritten so; until a call says confirmed, do not say "
            "the claim holds. "
        )
    return text


def _improper_text(result: IntegrateResult) -> str:
    """What the model may say about convergence: the engine's verdict and test, never a verdict of its own."""
    rep = result.improper
    if rep is None:
        return ""
    parts = [f"convergence verdict={rep.verdict}; "]
    if rep.ordinary_verdict:
        parts.append(f"the ordinary improper integral {rep.ordinary_verdict}; ")
    if rep.condition_latex:
        parts.append(f"converges exactly when ${rep.condition_latex}$ (parameter declared real); ")
    for point in rep.points[:6]:
        parts.append(
            f"at ${point.location_latex}$ ({point.role}): {point.verdict}"
            + (f" [{point.test}]" if point.test else "")
            + "; "
        )
    if rep.verdict == "not_verified" and rep.reason:
        parts.append(f"why convergence is not decided: {rep.reason}; ")
    if rep.verdict == "diverges":
        parts.append(
            "VERIFIED DIVERGENCE by the comparison test: it is an answer, not a failure and not a reason to retry "
            "with other input; say it has no value; never write a number for it. "
        )
    if rep.verdict == "pv_only":
        parts.append(
            "The ordinary integral DIVERGES; only the Cauchy principal value exists (symmetric excision of simple "
            "poles). Always call it the principal value, never the integral. "
        )
    if result.diagnostic is not None and result.diagnostic.code.value == "improper_kind_missing":
        parts.append(
            "ASK THE USER whether they mean the Cauchy principal value; do not choose it for them. "
        )
    if (
        rep.verdict in ("converges_absolutely", "converges_conditionally")
        and result.result_latex is None
    ):
        parts.append(
            "no closed-form value is shown: state the verdict, and the numerical estimate only as an estimate. "
            if result.numeric
            else "no value is shown: state the verdict only. "
        )
    if rep.verdict == "converges_conditionally":
        parts.append("Conditional: converges, but the integral of the absolute value diverges. ")
    return "".join(parts)


def _leibniz_text(result: IntegrateResult) -> str:
    """Differentiation under the integral sign: the parts and the check, only what the engine reported."""
    lz = result.leibniz
    if lz is None or result.status.value != "ok":
        return ""
    parts = [
        f"Leibniz rule: boundary terms f(b)b' = ${lz.upper_term_latex}$, f(a)a' = ${lz.lower_term_latex}$ "
        f"(subtracted); remaining integral ${lz.integral_latex}$"
        + (
            f" = ${lz.integral_value_latex}$"
            if lz.integral_evaluated and lz.integral_value_latex
            else ""
        )
        + "; "
    ]
    if result.result_kind == "representation" and result.representation_latex:
        parts.append(
            f"REPRESENTATION ONLY (the remaining integral was not evaluated; not a closed form, never "
            f"present it as one): ${result.representation_latex}$; "
        )
    parts.extend(f"established: {c}; " for c in lz.established)
    check = lz.verification
    if check.passed:
        parts.append(
            f"numerically checked: finite difference of quadrature of the original integral "
            f"{check.points_agreed}/{check.points_checked} parameter values (say 'checked numerically', "
            "never 'proved'); "
        )
    return "".join(parts)


def _strategy_text(result: IntegrateResult) -> str:
    """What the model may say about the technique: only what the engine reported."""
    s = result.strategy
    if s is None:
        return ""
    lines: list[str] = []
    if result.result_kind == "numeric" and result.numeric:
        lines.append(
            f" NUMERICAL ESTIMATE ONLY: {result.numeric} (estimated error {result.numeric_error}). "
            "It is not a formula; say so, and never present it as a closed form."
        )
    if s.technique and s.technique != "direct":
        lines.append(
            f" technique={s.technique} (why: {s.why}); verification={s.verification}"
            " (the result was verified independently of the technique)."
        )
        for step in s.steps:
            lines.append(f" step [{step.what}]: ${step.latex}$")
    for c in s.conditions_latex:
        lines.append(f" established: {c}")
    if s.suggestions and result.status.value != "ok":
        names = ", ".join(x.technique for x in s.suggestions)
        lines.append(
            f" suggestions: {names}. You may call integrate again with `strategy` set to one of them."
        )
    for a in s.attempts:
        if a.outcome in ("blocked", "failed_verification"):
            lines.append(
                f" tried {a.technique}: {a.outcome}{' (' + a.detail + ')' if a.detail else ''}; "
                "nothing from it is shown."
            )
    if s.verification == "numerically_checked":
        lines.append(" Say 'checked numerically' for a definite value, never 'proved'.")
    return "".join(lines)


def geometry_request(args: GeometryArgs) -> GeometryInput:
    """The engine request. `format: auto` is passed on: the engine reads the grid in one strict syntax when that reads
    every entry (a backslash anywhere: LaTeX; `*` or `sin(` with no backslash: text), and otherwise entry by entry
    where each entry is read by exactly one parser or identically by both (`geometry/setup.py`); never rewritten.
    """
    return GeometryInput(**args.model_dump())


def run_geometry(args: GeometryArgs, ctx: ToolContext) -> ToolOutput:
    request = geometry_request(args)
    result = ctx.engine.geometry(request)
    log_geometry(result)  # stage names and counters only
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="geometry",
        type="geometry",
        title="Differential geometry",
        data={
            "result": result.model_dump(mode="json"),
            # the whole problem, so that the card's buttons can ask for more about the same geometry
            "request": request.model_dump(mode="json"),
        },
    )
    head = f"status={result.status.value}; dimension={result.dimension}; "
    known: list[str] = []
    if result.metric_latex:
        head += f"metric=${result.metric_latex}$; "
        known.append(result.metric_latex)
    if result.signature:
        head += f"signature={result.signature}; "
    elif result.status.value == "ok":
        head += "signature=NOT DETERMINED (do not call the metric Lorentzian or Riemannian); "
    lines = [head + result.message]
    if result.cell_syntax:
        text_cells = [
            f"g[{i}][{j}]"
            for i, row in enumerate(result.cell_syntax)
            for j, syntax in enumerate(row)
            if syntax == "text"
        ]
        lines.append(
            "- read entry by entry (format auto): text syntax for "
            + (", ".join(text_cells) or "none")
            + ", LaTeX for the others; check the metric as read above"
        )
    if result.status.value == "ok" or result.quantities:
        lines.extend(f"- convention: {c}" for c in result.conventions)
        lines.extend(f"- assumption: {a}" for a in result.assumptions_used)
        if result.restrictions_latex:
            lines.append(
                "- the coordinate expressions are valid only where "
                + ", ".join(f"${r}$" for r in result.restrictions_latex)
                + (
                    ""
                    if result.restrictions_complete
                    else " (and possibly elsewhere: root, logarithm and branch domains were not analysed)"
                )
                + ". This says where the coordinates break down, not whether the geometry is singular."
            )
            known.extend(result.restrictions_latex)
        elif not result.restrictions_complete:
            lines.append("- domain restrictions could not be fully determined")
        if result.signature is None and result.signature_note:
            lines.append(f"- signature: {result.signature_note}")
    roles: dict[str, str] = {}
    for q in result.quantities:
        evidence = ""
        v = q.verification
        if v is not None and q.status.value == "ok":
            numeric = [c for c in v.checks if c.kind == "numeric"]
            points = min((c.points_agreed for c in numeric), default=0)
            evidence = f"; numerically checked ({len(numeric)} independent checks, at least {points} points each)"
            if v.symbolic_zero is True:
                evidence += "; also proved by a symbolic zero test"
            else:
                evidence += "; NO symbolic proof (say 'numerically checked', never 'proved')"
        lines.append(
            f"- {q.kind}: status={q.status.value}{evidence}"
            + (f"; {q.message}" if q.message else "")
        )
        if q.status.value != "ok":
            continue
        if q.scalar_latex is not None:
            lines.append(f"  value=${q.scalar_latex}$")
            known.append(q.scalar_latex)
        elif q.all_zero and q.kind != "geodesics":
            lines.append("  every component is zero")
        for c in q.components[:40]:
            statement = c.latex if q.kind == "geodesics" else f"{c.label_latex} = {c.latex}"
            lines.append(f"  ${statement}$" + (f" ({c.origin})" if c.origin else ""))
            known.extend([statement, c.latex.split(" = ")[-1]])
            if q.kind == "geodesic_constants":
                # a restated charge is linked to this verified one (claim evidence, rule 3)
                roles[statement] = "conserved"
        if len(q.components) > 40:
            lines.append(f"  ... and {len(q.components) - 40} more components (see the card)")
        if q.symmetry_note and q.kind != "geodesics":
            lines.append(f"  ({q.symmetry_note})")
        lines.extend(f"  note: {n}" for n in q.notes)
    slow = [d for d in result.diagnostics if d.status == "failed"]
    if slow:
        lines.append("- failed stage(s): " + ", ".join(f"{d.stage} ({d.failure})" for d in slow))
    if roles:
        lines.append(
            "the Q_k are conserved along every geodesic (dots: derivatives with respect to an affine parameter); "
            "physical names such as energy or angular momentum are yours to offer, as an interpretation."
        )
    lines.append(
        "to compute more about THIS geometry, call geometry again with the same coordinates, metric, "
        "assumptions and functions."
    )
    if roles:
        names = [
            c.strip().lstrip("\\").replace("{", "").replace("}", "") for c in request.coordinates
        ]
        return ToolOutput(
            card,
            "\n".join(lines),
            known,
            result.status.value,
            formula_roles=roles,
            variables=tuple(names),
        )
    return ToolOutput(card, "\n".join(lines), known, result.status.value)


def run_vector_calculus(args: VectorCalculusArgs, ctx: ToolContext) -> ToolOutput:
    fields = args.model_dump(exclude={"premises", "premise_ids"})
    premises = [Premise(equation=p) for p in args.premises]
    try:
        premises += [
            Premise(equation=o.equation, label=o.title)
            for o in resolve_premise_ids(ctx.kb, args.premise_ids)
        ]
    except KeyError as exc:
        return _error(
            "vector_calculus",
            f"{exc.args[0]} is not an adoptable handbook field equation (see electromagnetism setup)",
            "invalid_arguments",
            arguments_valid=False,
        )
    request = VectorInput(**fields, premises=premises, format="latex")
    if args.action in ("identities", "apply_identity", "derive"):
        # The handbook proposes; the engine matches the identities and checks every rewrite.
        request = request.model_copy(update={"rules": vector_identity_rules(ctx.kb)})
    return _vector_output(ctx.engine.vector_calculus(request), request)


def _singular_lines(result: VectorResult, lines: list[str], known: list[str]) -> None:
    """The distributional result: classical and distributional statements apart, with their evidence."""
    s = result.singular
    if s is None:
        return
    lines.append(
        f"- CLASSICAL result (pointwise, away from the source): ${result.input_latex} = {s.classical_latex}$ "
        f"valid where ${s.classical_domain_latex}$"
    )
    lines.append(
        f"- DISTRIBUTIONAL result (as a distribution on R^3, equality as distributions, never pointwise): "
        f"${s.distributional_latex}$; strength ${s.strength_latex}$, source ${s.source_latex}$"
    )
    lines.append(f"- proof status: {s.proof_status} (this is NOT called proved); scope: {s.scope}")
    for step in s.derivation:
        lines.append(f"  - {step.status}: {step.title}: ${step.latex}$ ({step.note})")
        if step.status == "established":
            known.append(step.latex)
    agreed = sum(w.passed for w in s.weak_checks)
    lines.append(
        f"- independent pairings with test functions: {agreed}/{len(s.weak_checks)} agree (values at the "
        f"source differ, including 0); flux through {len(s.flux_checks)} spheres agrees. These are supporting "
        "evidence, not a proof: say so"
    )
    if s.regularisation:
        shown = ", ".join(f"eps={r.eps:g}: error {r.error:.3g}" for r in s.regularisation)
        lines.append(
            f"- regularised field r/(r^2+eps^2)^(3/2): pairing error shrinks as eps does ({shown}); "
            "supporting evidence only"
        )
    if s.claim is not None:
        verdict = "HOLDS" if s.claim.holds else f"does NOT hold ({s.claim.reason})"
        lines.append(
            f"- the user's statement ${s.claim.latex}$ {verdict}: {s.claim.note}. State this plainly"
        )
    known.extend(
        [s.distributional_latex, s.strength_latex, f"{result.input_latex} = {s.classical_latex}"]
    )


_BOLD_VECTOR = re.compile(r"\\mathbf\{(\\?[A-Za-z]+)\}")
_BOLD_GREEK = re.compile(r"\\mathbf\{(\\[A-Za-z]+)\}")


def _vector_restatements(expression: str, value: str) -> list[str]:
    """`expression = value` as the tool prints it and in the other spellings of the same vectors: an arrow or
    `\\boldsymbol` for bold, and a zero vector written `0`. The operators, the letters, their order and the value
    are the tool's own, so another component, sign or operand matches none of them."""
    values = [value, "0", r"\vec{0}"] if value == r"\mathbf{0}" else [value]
    found: list[str] = []
    for shown in values:
        equation = f"{expression} = {shown}"
        found += [
            equation,
            _BOLD_VECTOR.sub(r"\\vec{\1}", equation),
            _BOLD_VECTOR.sub(r"\\boldsymbol{\1}", equation),
            _BOLD_GREEK.sub(r"\\boldsymbol{\1}", equation),
        ]
    return list(dict.fromkeys(found))


def _vector_output(result: VectorResult, request: VectorInput) -> ToolOutput:
    log_vector(result)  # status, reason, counters: never a field name or an expression
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="electromagnetism"
        if request.action in ("em_compute", "em_derive")
        else "vector_calculus",
        type="vector",
        title="Electromagnetism"
        if request.action in ("em_compute", "em_derive")
        else "Vector calculus",
        data={
            "result": result.model_dump(mode="json"),
            # the whole problem (without the handbook rules), so a follow-up can resend it
            "request": request.model_dump(mode="json", exclude={"rules"}),
        },
    )
    ok = result.status.value == "ok"
    head = f"status={result.status.value}; coordinates={result.coordinates}; "
    known: list[str] = []
    lines: list[str] = []
    if ok:
        if result.result_kind in ("scalar", "vector") and result.result_latex:
            if result.action == "evaluate" and result.input_latex:
                head += f"evaluated expression=${result.input_latex}$; "
            head += f"result=${result.result_latex}$; "
            known.append(result.result_latex)
            if (
                result.action == "evaluate" and result.input_latex
            ):  # a reply restating `\nabla(...) = result`
                known.extend(_vector_restatements(result.input_latex, result.result_latex))
            for intermediate in result.intermediates:
                lines.append(
                    f"- Intermediate only: ${intermediate.input_latex} = {intermediate.result_latex}$ "
                    f"(numerically checked separately at {intermediate.points_agreed} sample points)."
                )
                known.extend([intermediate.input_latex, intermediate.result_latex])
                known.extend(intermediate.restrictions_latex)
                if intermediate.restrictions_latex:
                    valid = ", ".join(f"${r}$" for r in intermediate.restrictions_latex)
                    lines.append(f"  Intermediate is valid only where {valid}.")
                if not intermediate.restrictions_complete:
                    lines.append("  Additional restrictions may apply to this intermediate.")
            for label, comp in zip(result.basis_latex, result.components_latex, strict=False):
                lines.append(f"- component along ${label}$: ${comp}$")
                known.append(comp)
        elif result.result_kind == "matrix":
            head += f"jacobian=${result.result_latex}$; determinant=${result.determinant_latex}$; "
            known.extend(x for x in (result.result_latex, result.determinant_latex) if x)
            known.extend(result.scale_factors_latex)
        for i, step in enumerate(result.steps, start=1):
            kind = (
                "CONDITIONAL on " + "; ".join(step.given)
                if step.evidence == "conditional"
                else "identity"
            )
            lines.append(
                f"- step {i} ({kind}): {step.title}: ${step.before_latex}$ -> ${step.after_latex}$"
            )
            if step.evidence == "identity" and step.needs:
                lines.append(
                    f"  (holds for fields that are {', '.join(step.needs)}; the USER declared that)"
                )
        if result.evidence == "conditional":
            lines.append(
                "- CONDITIONAL: this holds only given "
                + "; ".join(f"${g}$" for g in result.given)
                + ". The user supplied it and Minerva does not check it: never call the result an "
                "identity, a proof, or a consequence of Maxwell's equations unless that is what the "
                "premises were, and say which premises it used."
            )
        elif result.evidence == "identity":
            lines.append(
                "- every identity step was checked by comparing the whole expressions before and after "
                "(exact component difference zero, and an independent Cartesian evaluation agreeing)"
            )
        if result.integral is not None:
            integral = result.integral
            for iv in integral.values:
                what = "exact" if iv.exact else "NUMERICAL APPROXIMATION (no closed form found)"
                shown = iv.latex if iv.latex is not None else (iv.numeric or "?")
                lines.append(f"- {what}: ${iv.label} = {shown}$")
                if iv.latex is not None:
                    known.append(iv.latex)
                if iv.numeric is not None:
                    lines.append(f"  numerical value {iv.numeric}")
            lines.append(f"- orientation: {integral.orientation}")
            if integral.theorem is not None:
                lines.append(
                    f"- {integral.theorem}: the two sides were computed separately and "
                    f"{'agree' if integral.holds else 'DISAGREE'}. Hypotheses:"
                )
                for h in integral.hypotheses:
                    lines.append(f"  - {h.text}: {h.status} ({h.note})")
                lines.append(
                    "  'checked' is a finite scan, never a proof of smoothness: do not say the "
                    "hypotheses were proved"
                )
            if integral.method == "numerical":
                lines.append(
                    "- this is a numerical approximation, not an exact value: say so, and give the "
                    "digits only as approximate"
                )
        for eq in result.equations_latex:
            lines.append(f"- derived equation: ${eq}$")
            known.append(eq)
        if result.model_check is not None:
            mc = result.model_check
            lines.append(
                f"- check on exact solutions of the premises: {mc.status}"
                + (f" ({mc.note})" if mc.note else "")
                + ". This is consistency evidence, not a verification: say so."
            )
        if result.em is not None:
            em = result.em
            for item in em.items:
                shown = item.latex if item.latex is not None else (item.numeric or "?")
                lines.append(
                    f"- {item.label}: ${shown}$" + (f" ({item.note})" if item.note else "")
                )
                if item.latex is not None:
                    known.append(item.latex)
            lines.extend(f"- check: {c}" for c in em.checks)
            lines.append(f"- method: {em.method}" + (f"; units: {em.units}" if em.units else ""))
            if em.approximate:
                lines.append(
                    "- this is a NUMERICAL APPROXIMATION agreeing with an independent method, not an "
                    "exact value or a proof: say so"
                )
            if em.holds is False:
                lines.append("- the candidate does NOT satisfy every requirement: say which")
        if result.singular is not None:
            _singular_lines(result, lines, known)
        if result.singular_hint:
            lines.append(
                "- this is the CLASSICAL value, valid away from the source only. The field has a point "
                "source: the full distribution includes a delta term. Call vector_calculus with "
                "action=distributional to get it (never state its coefficient yourself)"
            )
        if result.charge_density_latex:
            domain = "as distributions" if result.singular else "away from the source only"
            lines.append(
                f"- If this is the SI electric field, Gauss's law gives ({domain}): "
                f"${result.charge_density_latex}$. Quote this exact row when reporting charge density."
            )
            known.append(result.charge_density_latex)
        for a in result.applicable:
            suffix = f" BLOCKED: {a.note}" if a.blocked else ""
            lines.append(
                f"- match: {a.rule_id}{' (right to left)' if a.reverse else ''} at path {a.path}: "
                f"${a.part_latex}$ -> ${a.result_latex}$ (needs {', '.join(a.needs) or 'nothing'}){suffix}"
            )
        v = result.verification
        if result.derivation == "radial_weak_form" and v:
            lines.append(
                f"- The classical term was sampled at {v.points_agreed} points. The point coefficient comes from the limiting flux and exact weak pairings."
            )
        elif v and v.method == "inverse_power_weak_pairings":
            lines.extend([result.message, v.note])
        elif (
            v is not None
            and not result.steps
            and result.integral is None
            and result.singular is None
        ):
            lines.append(
                f"- numerically checked at {v.points_agreed} sample points against an independent "
                "evaluation; NO symbolic proof: say 'numerically checked', never 'proved'"
            )
        lines.extend(f"- convention: {c}" for c in result.conventions)
        lines.extend(f"- assumption: {a}" for a in result.assumptions_used)
        if result.restrictions_latex:
            lines.append(
                "- valid only where "
                + ", ".join(f"${r}$" for r in result.restrictions_latex)
                + ("" if result.restrictions_complete else " (and possibly elsewhere)")
                + ". These are where the coordinates break down, not statements about the field."
            )
            known.extend(result.restrictions_latex)
    else:
        for b in result.blocked:
            lines.append(
                f"- blocked: needs {b.needs} smoothness of {', '.join(b.fields)}: {b.note}. Ask the "
                "user whether the field is that smooth; do not declare it yourself."
            )
        if result.needs_premises:
            lines.append(
                "- needs these field equations as premises (the user adopts them; do not assume them): "
                + "; ".join(f"`{n}`" for n in result.needs_premises)
            )
        if result.undeclared:
            lines.append(
                "- undeclared: "
                + ", ".join(result.undeclared)
                + " (declare as a field or constant)"
            )
        for a in result.applicable:
            lines.append(
                f"- candidate: {a.rule_id} at path {a.path}: ${a.part_latex}$ (choose one with `path`)"
            )
    if result.input_latex:
        known.append(result.input_latex)
    if request.action == "em_compute":
        lines.append(
            "Keep the requested sign, orientation and units. For changed inputs rerun electromagnetism."
        )
    else:
        lines.append(
            "to compute more about THESE fields call vector_calculus again with the same coordinates, "
            "fields, constants and premises."
        )
    quoted: list[tuple[str, str]] = []
    if result.evidence == "conditional":
        # a result that holds only given the user's premises is shown, never marked as verified
        condition = (
            "subject to the conditions printed in the weak derivation"
            if result.derivation == "radial_weak_form"
            else "holds only given the premises you supplied"
        )
        if result.given:
            condition += " (" + "; ".join(result.given) + ")"
        quoted = [(x, condition) for x in known]
        known = []
    return ToolOutput(
        card, "\n".join([head + result.message, *lines]), known, result.status.value, quoted
    )


def run_electromagnetism(args: ElectromagnetismArgs, ctx: ToolContext) -> ToolOutput:
    from minerva_engine.vector.em import PLANNED, TEMPLATES, describe

    if args.action == "integral_law":
        from .integral_laws import LAW_GUIDE, read_law

        problem = read_law(ctx.user_messages[-1] if ctx.user_messages else "")
        if problem is None or args.model_fields_set != {"action"}:
            return _error("electromagnetism", LAW_GUIDE, "invalid_arguments", arguments_valid=False)
        request = VectorInput(
            expression="", format="text", coordinates="cartesian", action="em_compute", em=problem
        )
        return _vector_output(ctx.engine.vector_calculus(request), request)
    if args.action == "setup":
        options = premise_options(ctx.kb)
        entries = [ctx.kb.get(o.id) for o in options]
        card = Card(
            id=uuid.uuid4().hex[:8],
            tool="electromagnetism",
            type="entries",
            title="Electromagnetism setup",
            data={
                "query": "field equations you may adopt as premises",
                "entries": [summarize(ctx.kb, e).model_dump(mode="json") for e in entries if e],
            },
        )
        lines = [
            "status=ok; these are the electromagnetic derivations Minerva can carry out. Each needs field "
            "equations as PREMISES: ask the user which laws to adopt; never adopt one for them."
        ]
        for t in TEMPLATES.values():
            d = describe(t)
            needs = ", ".join(f"`{n}`" for n in d["needs"]) or "none (an identity)"
            lines.append(
                f"- {d['id']}: {d['title']}. Needs premises: {needs}. Fields: "
                + ", ".join(f"{f['name']} ({f['kind']})" for f in d["fields"])
                + "; constants: "
                + (", ".join(d["constants"]) or "none")
            )
        lines.append(
            "adoptable field equations (premise_ids): "
            + "; ".join(f"{o.id} = {o.equation}" for o in options)
        )
        from .integral_laws import LAW_GUIDE

        lines.append("For oriented SI applications use integral_law. " + LAW_GUIDE)
        lines.append("not available yet: " + "; ".join(PLANNED))
        return ToolOutput(card, "\n".join(lines), [], "ok")
    if args.action != "derive":
        return _em_compute(args, ctx)
    template = TEMPLATES.get(args.derivation or "")
    if template is None:
        return _error(
            "electromagnetism",
            "derive needs `derivation`: " + ", ".join(sorted(TEMPLATES)),
            "invalid_arguments",
            arguments_valid=False,
        )
    try:
        premises = [
            Premise(equation=o.equation, label=o.title)
            for o in resolve_premise_ids(ctx.kb, args.premise_ids)
        ]
    except KeyError as exc:
        return _error(
            "electromagnetism",
            f"{exc.args[0]} is not an adoptable field equation (see setup)",
            "invalid_arguments",
            arguments_valid=False,
        )
    premises += [Premise(equation=p) for p in args.premises]
    fields = [
        FieldDecl(
            name=name,
            kind=kind,
            depends_on=["x", "y", "z", "t"],
            smoothness=args.smoothness if name in template.smooth else None,
        )
        for name, kind in template.fields
    ]
    request = VectorInput(
        expression="",
        format="text",
        coordinates="cartesian",
        fields=fields,
        constants=list(template.constants),
        premises=premises,
        action="em_derive",
        template=template.id,
        rules=vector_identity_rules(ctx.kb),
    )
    return _vector_output(ctx.engine.vector_calculus(request), request)


def _em_compute(args: ElectromagnetismArgs, ctx: ToolContext) -> ToolOutput:
    from minerva_engine.vector.models import (
        BoundaryProblem,
        CheckProblem,
        FaceCondition,
        FieldProblem,
        MultipoleProblem,
        PointCharge,
    )

    def invalid(text: str) -> ToolOutput:
        return _error("electromagnetism", text, "invalid_arguments", arguments_valid=False)

    charges = [PointCharge(q=q, position=(x, y, z)) for q, x, y, z in args.charges]
    region = Region(bounds=args.box) if args.box is not None and len(args.box) == 3 else None
    problem: FieldProblem | MultipoleProblem | BoundaryProblem | CheckProblem
    if args.action == "field":
        if args.point is None:
            return invalid("field needs `point`")
        problem = FieldProblem(
            kind="field", charges=charges, density=args.density, box=region, point=args.point
        )
    elif args.action == "multipole":
        if not charges:
            return invalid("multipole needs `charges`")
        problem = MultipoleProblem(
            kind="multipole", charges=charges, direction=args.direction, order=args.order
        )
    elif args.action == "boundary_value":
        if args.side_a is None or args.side_b is None:
            return invalid("boundary_value needs `side_a` and `side_b`")
        problem = BoundaryProblem(
            kind="boundary_value",
            a=args.side_a,
            b=args.side_b,
            bottom=args.bottom,
            top=args.top,
            left=args.left,
            right=args.right,
            source=args.source,
            points=args.sample_points,
        )
    else:
        if args.potential is None or region is None:
            return invalid("check_solution needs `potential` and `box`")
        try:
            conditions = [FaceCondition(face=f, value=v) for f, v in args.faces]
        except ValidationError:
            return invalid("faces must be (face, value) with face one of x=lo, x=hi, y=lo, ...")
        problem = CheckProblem(
            kind="check_solution",
            potential=args.potential,
            source=args.source or "0",
            box=region,
            conditions=conditions,
        )
    request = VectorInput(
        expression="",
        format="text",
        coordinates="cartesian",
        constants=args.constants,
        action="em_compute",
        em=problem,
    )
    return _vector_output(ctx.engine.vector_calculus(request), request)


def _variation_known(report: Any) -> list[str]:
    """Formulas the engine verified, exactly as printed."""
    known: list[str] = []
    first, second = report.first, report.second
    if first is not None:
        for eq in first.equations:
            if not first.null_lagrangian:
                known += [eq.equation_latex, eq.expression_latex]
        known += [
            first.boundary_form_latex,
            first.first_variation_latex,
            first.delta_integrand_latex,
        ]
        known += [s.integrand_latex for s in first.stages] + [
            s.boundary_latex for s in first.stages
        ]
        for b in first.boundary:
            known.append(b.coefficient_latex)
            if b.natural_condition_latex:
                known.append(b.natural_condition_latex)
        known += list(first.stationarity_latex)
    if second is not None:
        known += [second.quadratic_form_latex, second.legendre_matrix_latex]
    for q in getattr(report, "first_integrals", None) or []:
        if q.numeric.passed:
            known.append(q.latex)
    return [k for k in known if k]


_LABEL_STARTS = ("Assumed by the assistant", "Chosen by the assistant")  # said to the model apart


def _variation_lines(report: Any) -> list[str]:
    lines: list[str] = []
    a = report.analysis
    if a is not None:
        lines.append(f"- functional: ${a.functional_latex}$")
        lines.extend(f"- reading: {r}" for r in a.reading)
        lines.append(
            f"- highest derivative order {a.highest_order}; Legendre matrix determinant "
            f"${a.hessian_det_latex}$ ({a.regularity}); {a.unspecified} boundary condition(s) undeclared"
        )
    f = report.first
    if f is not None:
        lines.append("- first variation (every integration by parts is on the card):")
        lines.append(f"  ${f.first_variation_latex}$")
        for eq in f.equations:
            lines.append(
                f"  Euler-Lagrange for {eq.function}: ${eq.equation_latex}$ (order {eq.order})"
            )
        if f.null_lagrangian:
            lines.append("  the integrand is a total derivative: the variation is pure boundary")
        for b in f.boundary:
            if b.effect == "vanishes_identically":
                continue
            where = "lower" if b.end == "lower" else "upper"
            what = {
                "removed_by_fixed": "removed by the fixed condition",
                "natural_condition": "natural boundary condition",
                "kept_unspecified": "kept: no condition was declared for it",
            }[b.effect]
            lines.append(
                f"  {where} end, {b.function}^({b.order}): coefficient ${b.coefficient_latex}$ - {what}"
            )
        lines.extend(f"  note: {n}" for n in f.notes)
        lines.append(f"  check: {f.checks.statement}")
    if report.action in ("first", "first_integrals"):
        lines.extend(f"- note: {n}" for n in report.notes if not n.startswith(_LABEL_STARTS))
    c = getattr(report, "constraints", None)
    if c is not None:
        lines.append(
            f"- constraints (the user's, with Lagrange multipliers): augmented integrand ${c.augmented_latex}$"
        )
        lines.extend(f"  {st}" for st in c.statements)
        lines.extend(f"  constraint equation: ${eq}$" for eq in c.constraint_equations_latex)
        lines.append(
            "  Minerva never solves for a multiplier or the constraint value, and does not check that the "
            "constraint is normal (qualified): say so if it matters"
        )
    fi = getattr(report, "first_integrals", None)
    if fi is not None:
        if not fi and not any("identically zero" in n for n in report.notes):
            lines.append(
                "- first integrals: none of the two kinds searched (the energy/Beltrami integral of an integrand "
                "without explicit dependence on the variable, the momentum of a function absent from the "
                "integrand); this does not say none exists"
            )
        for q in fi:
            lines.append(
                f"- first integral ({q.kind.replace('_', ' ')}): ${q.name_latex} = {q.latex}$, constant along every "
                f"solution of the Euler-Lagrange equations (not along arbitrary paths); numerical check along "
                f"{q.numeric.points} random paths: {'passed' if q.numeric.passed else 'FAILED'} (evidence, not a proof)"
            )
    s = report.second
    if s is not None:
        lines.append(
            f"- second variation: ${s.quadratic_form_latex}$ (convention ${s.convention_latex}$)"
        )
        lines.append(f"  check: {s.checks.statement}")
        if s.numeric is not None:
            n = s.numeric
            lines.append(f"  stationary along the tested perturbations: {n.stationary}")
            lines.extend(f"  fact: {x}" for x in n.facts)
            lines.extend(f"  not established: {x}" for x in n.not_established)
    e = report.evaluation
    if e is not None:
        for t in e.trials:
            lines.append(
                f"- action of {t.label}: {t.action} (quadrature disagreement {t.quadrature_error:.1e})"
            )
            lines.extend(
                f"  condition {c.function}^({c.order}) at {c.end}: need {c.required}, path has {c.found}"
                for c in t.conditions
                if not c.met
            )
        lines.extend(f"  note: {n}" for n in e.notes)
        if e.ordering:
            lines.append("- order of these paths by action value: " + " < ".join(e.ordering))
        lines.append(f"- {e.statement}")
    v = report.verification
    if v is not None:
        lines.append(f"- finite-difference verification ({v.route}): {v.verdict}. {v.statement}")
    sol = report.solution
    if sol is not None:
        for m in sol.methods:
            lines.append(f"- method {m.method}: converged={m.converged} {m.note}")
        for p in sol.paths:
            lines.append(
                f"- stationary path ({p.method}): action {p.action}; stationarity residual "
                f"{p.stationarity.residual:.1e}"
            )
        lines.append(f"- {sol.statement}")
        lines.extend(f"- note: {n}" for n in sol.notes)
    return lines


_FORMAT_ADVICE = re.compile(
    r",? or use format [`']?text\b[`']?(?: for names such as \w+| ?\((?:[^()]|\([^()]*\))*\))?"
)


def run_variation(args: VariationArgs, ctx: ToolContext) -> ToolOutput:
    request = variation_input(args, ctx)
    report = ctx.engine.variation(request)
    log_variation(report)  # the action, the status and counters only
    # The engine's advice to change the format is for its other callers: this tool reads LaTeX and has no such field.
    report.message = _FORMAT_ADVICE.sub("", report.message)
    shown = {k: v for k, v in args.model_dump().items()}
    who, mine = path_provenance(args, ctx)
    label = provenance_label(who, mine)
    if label:
        report.notes.insert(0, label)
    features = ["variation", *(["variation:second"] if report.second is not None else [])]
    methods = (
        ctx.kb.search(SearchQuery(features=features, chapter="physics.mechanics", limit=6))
        if report.status.value == "ok"
        else []
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    data: dict[str, Any] = {
        "report": report.model_dump(mode="json"),
        "request": shown,
        "methods": method_data,
    }
    if label:
        data |= {"values_chosen_by": who, "assistant_values": mine}
    if report.analysis is not None:
        data["functional_latex"] = report.analysis.functional_latex
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="variation",
        type="variation",
        title="Variational calculus",
        data=data,
    )
    head = f"action={report.action}; status={report.status.value}; "
    if report.input_latex:
        head += f"input_as_read=${report.input_latex}$; "
    lines = [head + report.message]
    note = _provenance_note(who, mine)
    if note:
        lines.append(note)
    if report.status.value in ("ok", "unchanged"):
        lines.extend(_variation_lines(report))
    elif args.action == "evaluate":
        lines.append("no action value was established: do not give one yourself")
    if report.analysis is not None:
        steps = ", ".join(
            s.id + (f" (needs {', '.join(s.needs)})" if s.needs else "")
            for s in report.analysis.next_steps
        )
        lines.append(f"- suggested next steps: {steps}")
        lines.append(
            "numerical steps need numbers only the USER can choose: the interval, endpoint conditions, "
            "parameter values, trial paths. Never choose them; ask. `evaluate` is yours to call with the "
            "user's path; for the finite-difference check and stationary paths the card has a form."
        )
    known = _variation_known(report)
    if method_data:
        lines.append(
            "handbook methods: "
            + "; ".join(f"{m['id']} ({m['title']}, {m['verification']})" for m in method_data)
        )
        known.extend(m["statement_latex"] for m in method_data)
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def run_matrix_calculus(args: MatrixCalculusArgs, ctx: ToolContext) -> ToolOutput:
    # gradients, Jacobians and Hessians read the plain-text syntax (transpose, inv, tr, det, logdet)
    plain = args.action in {"gradient", "jacobian", "hessian", "identity"}
    request = MatrixCalculusInput(
        expression=ExpressionInput(
            input=args.latex, format="text" if plain else "latex", assumptions=args.assumptions
        ),
        matrices=args.matrices,
        commuting=args.commuting,
        invertible=args.invertible,
        self_commuting=args.self_commuting,
        action=args.action,
        variable=args.variable,
        lower=args.lower,
        upper=args.upper,
        definitions=args.definitions,
    )
    result = ctx.engine.matrix_calculus(request)
    methods = (
        ctx.kb.search(SearchQuery(features=result.features, chapter="math.methods", limit=4))
        if result.features
        else []
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="matrix_calculus",
        type="matrix",
        title="Matrix calculus",
        data={
            "result": result.model_dump(mode="json"),
            "methods": method_data,
            "request": request.model_dump(mode="json", exclude={"expression", "trace_id"}),
        },
    )
    shown = result.status.value == "ok"
    head = (
        f"status={result.status.value}; action={result.action}; {_as_read(result.input_latex)}"
        if result.input_latex
        else f"status={result.status.value}; action={result.action}; "
    )
    if shown:
        head += f"method={result.method}; kind={result.result_kind}; "
        if result.result_kind == "numeric":
            head += (
                "evaluated=NO (a numerical approximation on the given span, not a closed form and "
                "not a proof; say so); "
            )
        else:
            head += (
                "evaluated=yes; "
                if result.evaluated
                else "evaluated=NO (do not call this an evaluated result); "
            )
        if result.result_latex:
            head += f"result=${result.result_latex}$; "
        if result.derivative is not None:
            d = result.derivative
            head += (
                f"derivative={d.kind}; constraint={d.constraint}; convention={d.convention}; "
                "real field (a transpose, not a conjugate transpose); "
            )
            for alt in d.alternatives:
                head += (
                    f"alternative ({alt.convention}, verified {alt.points_agreed}/{alt.points_checked}): "
                    f"${alt.latex}$; "
                )
        if result.equation_latex:
            head += f"equation=${result.equation_latex}$; "
    v = result.verification
    if v and shown:
        head += (
            f"verified: numeric {v.points_agreed}/{v.points_checked}"
            + (
                f", exact series check {'passed' if v.symbolic_zero else 'not run'}"
                if v.symbolic_zero is not None
                else ", no exact check was run"
            )
            + " (checks, not a proof: say 'checked', never 'proved'); "
        )
    lines = [head + result.message]
    if result.structure:
        lines.append(f"- structure: {result.structure}")
    known: list[str] = [
        x for x in (result.input_latex, result.result_latex, result.equation_latex) if x
    ]
    if shown:
        for s in result.steps[:6]:
            parts = [f"- step ({s.method}): {s.title}"]
            if s.before_latex:
                parts.append(f"${s.before_latex}$")
                known.append(s.before_latex)
            if s.after_latex:
                parts.append(f"-> ${s.after_latex}$")
                known.append(s.after_latex)
            if s.note:
                parts.append(f"({s.note})")
            lines.append(" ".join(parts))
        lines.extend(f"- assumption used: {a}" for a in result.assumptions_used)
    lines.extend(
        f"- NOT APPLIED ({b.title}): needs {b.needs}" + (f" for ${b.latex}$" if b.latex else "")
        for b in result.blocked
    )
    quoted_blocked = [(b.latex, NOT_APPLIED) for b in result.blocked if b.latex]
    lines.extend(f"- note: {n}" for n in result.notes)
    if method_data:
        lines.append(
            "handbook methods: "
            + "; ".join(f"{m['id']} ({m['title']}, {m['verification']})" for m in method_data)
        )
        known.extend(m["statement_latex"] for m in method_data if m.get("statement_latex"))
    return ToolOutput(
        card, "\n".join(lines), known, result.status.value, quoted_latex=quoted_blocked
    )


def run_distribution(args: DistributionArgs, ctx: ToolContext) -> ToolOutput:
    request = DistributionInput(
        expression=_expr(args),
        action=args.action,
        variable=args.variable,
        lower=args.lower,
        upper=args.upper,
        endpoint=args.endpoint,
        notation=ctx.notation,
    )
    result = ctx.engine.distribution(request)
    log_distribution(result)
    cited = list(
        dict.fromkeys([s.entry_id for s in result.steps] + [b.entry_id for b in result.blocked])
    )
    entries = [e for entry_id in cited if (e := ctx.kb.get(entry_id)) is not None]
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in entries]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="distribution",
        type="distribution",
        title="Delta and step functions",
        data={
            "result": result.model_dump(mode="json"),
            "methods": method_data,
            # Everything a card button needs to ask again with the user's answer (the expression too).
            "request": {
                **request.model_dump(mode="json", exclude={"expression", "notation"}),
                "latex": args.latex,
                "assumptions": args.assumptions,
            },
        },
    )
    shown = result.status.value == "ok"
    head = f"status={result.status.value}; action={result.action}; "
    if result.questions:
        names = ", ".join(q.name for q in result.questions)
        head += (
            f"needs_user_confirmation={names} (is it a Dirac delta or step function? ONLY the user "
            "answers, with the buttons on the card; do not answer for them and do not rewrite the "
            "input with the explicit names unless they said so in words); "
        )
    if result.notation:
        head += (
            "notation_confirmed_by_user="
            + ",".join(f"{n}:{r}" for n, r in sorted(result.notation.items()))
            + "; "
        )
    if result.reason:
        head += f"reason={result.reason}; "
    if result.input_latex:
        head += f"{_as_read(result.input_latex)}"
    if shown:
        head += f"result=${result.result_latex}$; "
        head += (
            "equality=value (an ordinary number or expression); "
            if result.equality == "value"
            else "equality=AS DISTRIBUTIONS (not pointwise); "
        )
        if result.endpoint:
            head += f"endpoint_convention={result.endpoint} (chosen by the user); "
    v = result.verification
    if v and shown:
        head += (
            "conditions established exactly: "
            + ("yes" if v.conditions_established else "NO")
            + f"; {v.pairings_agreed}/{v.pairings_checked} test-function pairings agree "
            "(supporting evidence, not a proof); "
        )
    lines = [head + result.message]
    known: list[str] = [x for x in (result.input_latex, result.result_latex) if x]
    if shown:
        for s in result.steps:
            lines.append(
                f"- step ({s.entry_id}): {s.title}: ${s.before_latex}$ -> ${s.after_latex}$"
            )
            known.extend([s.before_latex, s.after_latex])
            for c in s.conditions:
                lines.append(f"  - condition ${c.latex}$ ({c.how})")
                known.append(c.latex)
    lines.extend(f"- NOT APPLIED ({b.entry_id}): {b.detail} [{b.reason}]" for b in result.blocked)
    lines.extend(f"- note: {n}" for n in result.notes)
    if method_data:
        lines.append(
            "handbook entries: "
            + "; ".join(f"{m['id']} ({m['title']}, {m['verification']})" for m in method_data)
        )
        known.extend(m["statement_latex"] for m in method_data if m.get("statement_latex"))
    return ToolOutput(card, "\n".join(lines), known, result.status.value)


def run_identities(args: IdentitiesArgs, ctx: ToolContext) -> ToolOutput:
    result = find_identities(ctx.kb, ctx.engine, _expr(args), text=args.query)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="find_identities",
        type="identities",
        title="Identities",
        data=result.model_dump(mode="json"),
    )
    lines = [f"status={result.status.value}; {_as_read(result.input_latex)}{result.message}"]
    known: list[str] = [result.input_latex] if result.input_latex else []
    for m in result.matches[:8]:
        a = m.application
        line = f"- {m.entry.id} ({m.entry.title}): {a.applicability.value}; statement=${m.entry.statement_latex}$"
        known.append(m.entry.statement_latex)
        if a.rewritten_latex:
            line += f"; rewritten=${a.rewritten_latex}$ (numerically checked)"
            known.append(a.rewritten_latex)
            if a.restrictions_latex:
                line += "; valid only where " + ", ".join(f"${r}$" for r in a.restrictions_latex)
                known.extend(a.restrictions_latex)
        if a.unmet_conditions:
            line += "; unmet: " + ", ".join(
                f"{c.variable} {c.assumption}" for c in a.unmet_conditions
            )
        lines.append(line)
    return ToolOutput(card, "\n".join(lines), known, result.status.value)


def run_tensor(args: TensorArgs, ctx: ToolContext) -> ToolOutput:
    try:
        data = TensorInput(input=args.expression, tensors=args.tensors, dimension=args.dimension)
    except ValidationError as exc:
        return _error("tensor_canonicalize", exc.errors()[0]["msg"])
    result = ctx.engine.tensor_canonicalize(data)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="tensor_canonicalize",
        type="tensor",
        title="Tensor canonical form",
        data=result.model_dump(mode="json"),
    )
    text = f"status={result.status.value}; result={result.result_text}; {result.message}"
    return ToolOutput(
        card, text, [result.result_latex] if result.result_latex else [], result.status.value
    )


def run_solve(args: SolveArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.solve(args.equation, args.variable, args.assumptions)
    methods = (
        ctx.kb.search(SearchQuery(features=report.features, chapter="math.methods", limit=6))
        if report.features
        else []
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="solve_polynomial",
        type="solve",
        title="Solve",
        data={"report": report.model_dump(mode="json"), "methods": method_data},
    )
    lines = [f"status={report.status.value}; equation=${report.equation_latex}$; {report.message}"]
    known: list[str] = [report.equation_latex] if report.equation_latex else []
    for f in report.factors:
        exact = ", ".join(f"${r}$" for r in f.exact_roots_latex)
        lines.append(
            f"- factor ${f.factor_latex}$ (degree {f.degree}, multiplicity {f.multiplicity}): "
            f"radicals={f.radicals} ({f.radicals_reason})"
            + (f"; exact roots: {exact}" if exact else "")
        )
        known.append(f.factor_latex)
        known.extend(f.exact_roots_latex)
    if report.roots:
        shown = ", ".join(r.numeric + (" (real)" if r.real else "") for r in report.roots[:8])
        lines.append(f"numerical roots: {shown}")
    if report.verification:
        v = report.verification
        lines.append(
            f"verified: substitution={v.roots_substituted_back}, count={v.count_matches_degree}, "
            f"vieta={v.vieta_holds}"
        )
    lines.extend(f"note: {n}" for n in report.notes)
    if method_data:
        lines.append(
            "handbook methods: "
            + "; ".join(f"{m['id']} ({m['title']}, {m['verification']})" for m in method_data)
        )
        known.extend(m["statement_latex"] for m in method_data)
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def _right_side(latex: str) -> list[str]:
    """The right side of a verified `name = expression` row, as a list of one (empty if there is none).

    The model often writes the bare expression (`**Angular momentum ($C_1$):** $m r^2 \\dot{\\theta}$`), so the
    right side of a row the tool verified is as known as the row (the same as `run_geometry`). Text match only
    (`normalize`): a reordered or re-typed expression stays unchecked. Rows whose right side is a plain number
    (`... = 0`) give nothing: a lone `0` would be known for every statement."""
    if latex.count("=") != 1 or re.search(r"[<>]|\\(?:le|ge|neq)(?![A-Za-z])", latex):
        return []
    left, right = (part.strip() for part in latex.split("=", 1))
    if not left or re.fullmatch(r"-?[0-9.]*", right):
        return []
    return [right]


_ARBITRARY_FUNCTION = re.compile(
    r"(?<![\w\\])(?P<name>[A-Za-z][A-Za-z0-9_]{0,31})"
    r"(?:\([^()\n]{1,48}\))?[$\x60]?\s+(?:is|be|denotes)\s+(?:an?\s+)?(?:arbitrary|any)"
    r"(?:\s+[\w-]+){0,6}\s+(?:function|potential)\b",
    re.IGNORECASE,
)
_FUNCTION_SPACING = r"(?:\s|\\[!,:;]|\\(?:left|bigl|Bigl|biggl|Biggl|quad|qquad)\b)*"
_FUNCTION_DEFINITION = re.compile(
    r"(?:(?<![\w\\])(?P<applied>[A-Za-z][A-Za-z0-9_]{0,31})\([^()\n]{1,48}\)"
    r"|\b(?:take|set|define|choose|use|specialize\s+to)\s+[$\x60]?"
    r"(?P<named>[A-Za-z][A-Za-z0-9_]{0,31}))[$\x60]?\s*=(?!=)"
    r"\s*[$\x60]?\s*(?=[^$\x60\s])",
    re.IGNORECASE,
)


def _declared_lagrangian_call(source: str, user_messages: Sequence[str]) -> tuple[str, bool] | None:
    """Find a user's declared function in the call and whether they later gave its formula."""
    defined: set[str] = set()
    for text in reversed(user_messages):
        definitions = {
            match["applied"] or match["named"]: match.start()
            for match in _FUNCTION_DEFINITION.finditer(text)
        }
        for match in reversed(list(_ARBITRARY_FUNCTION.finditer(text))):
            name = match["name"]
            if re.search(rf"(?<![\w\\]){re.escape(name)}{_FUNCTION_SPACING}\(", source):
                return name, name in defined or definitions.get(name, -1) > match.start()
        defined.update(definitions)
    return None


def _lagrangian_function_refusal(tool: str, args: BaseModel, ctx: ToolContext) -> ToolOutput | None:
    lagrangian = getattr(args, "lagrangian", None)
    if not isinstance(lagrangian, str) or not ctx.user_messages:
        return None
    declared_call = _declared_lagrangian_call(lagrangian, ctx.user_messages)
    if declared_call is None:
        return None
    name, defined = declared_call
    latest = ctx.user_messages[-1]
    if defined:
        why = f"You supplied a formula for {name}. This tool requires that formula written out in the declared coordinates."
        suggestion = f"Substitute the user's stated formula for {name} before calling again"
    else:
        why = (
            f"You declared {name} an arbitrary function or potential. This tool cannot read that "
            "application as a function. Do not replace it with multiplication or choose a particular potential."
        )
        if re.search(r"\bradial\b", latest, re.IGNORECASE) and re.search(
            r"\brotat\w*\b", latest, re.IGNORECASE
        ):
            suggestion = (
                "For the radial rotation, use check_identity to verify the separate variations of "
                "the squared radius and squared speed, then the signed momentum contraction. The radial "
                "invariance follows from those checks and the chain rule, without deriving equations of motion"
            )
        else:
            suggestion = "Ask for an explicit formula, or check the structural identities that do not need one"
    return reference_refusal(
        tool,
        f"{why} {suggestion}.",
        InputDiagnostic(
            code=InputCode.AMBIGUOUS_NOTATION,
            field="lagrangian",
            symbols=[name],
            suggestions=[suggestion],
            recoverable=True,
        ),
    )


def run_lagrangian(args: AnalyzeLagrangianArgs, ctx: ToolContext) -> ToolOutput:
    source = strip_assignment(args.lagrangian, "L")
    report = ctx.engine.analyze_lagrangian(
        source,
        args.coordinates,
        args.time,
        args.assumptions,
        format=resolve_syntax(source, args.format),
    )
    methods = (
        ctx.kb.search(SearchQuery(features=report.features, chapter="physics.mechanics", limit=8))
        if report.features
        else []
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="analyze_lagrangian",
        type="lagrangian",
        title="Lagrangian",
        data={
            "report": report.model_dump(mode="json"),
            "methods": method_data,
            "restrictions_latex": report.restrictions_latex,
            # What was analysed, so the card's numerical-solution form can resend exactly this. A
            # Lagrangian given in text goes back as the LaTeX Minerva printed (the form posts LaTeX).
            "request": {
                "lagrangian": (
                    args.lagrangian
                    if resolve_syntax(source, args.format) == "latex"
                    else report.lagrangian_latex or args.lagrangian
                ),
                "coordinates": args.coordinates,
                "time": args.time,
                "assumptions": args.assumptions,
            },
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    if report.lagrangian_latex:
        lines.append(f"input_as_read=${report.lagrangian_latex}$")
    known: list[str] = [report.lagrangian_latex] if report.lagrangian_latex else []
    quoted: list[tuple[str, str]] = []
    roles: dict[str, str] = {}
    for e in report.equations:
        lines.append(f"equation of motion ({e.coordinate}): ${e.latex}$")
        known.append(e.latex)
        roles[e.latex] = "equation_of_motion"
    for m in report.momenta:
        lines.append(f"momentum: ${m.latex}$")
        known.append(m.latex)
        roles[m.latex] = "momentum"
        known.extend(_right_side(m.latex))
    for a in report.accelerations:
        lines.append(f"acceleration: ${a.latex}$")
        known.append(a.latex)
        roles[a.latex] = "acceleration"
        known.extend(_right_side(a.latex))
    for c in report.conserved:
        flag = "verified on the equations of motion" if c.verified else "NOT verified"
        lines.append(f"conserved ({c.kind}, {flag}): {c.name}: ${c.expression_latex}$; {c.reason}")
        if c.verified:
            known.append(c.expression_latex)
            roles[c.expression_latex] = "conserved"
            known.extend(_right_side(c.expression_latex))
        else:
            quoted.append((c.expression_latex, NOT_VERIFIED))
    lines.extend(f"tested, not found: {t}" for t in report.tested)
    lines.extend(
        f"NOT searched (time limit; say it was not checked, never that there is none): {t}"
        for t in report.not_searched
    )
    lines.extend(f"note: {n}" for n in report.notes)
    if report.restrictions_latex:
        lines.append(
            "valid only where "
            + ", ".join(f"${r}$" for r in report.restrictions_latex)
            + " (the accelerations divide by the mass matrix; at these points the formulas say nothing)"
        )
        known.extend(report.restrictions_latex)
    elif not report.restrictions_complete:
        lines.append("domain restrictions could not be fully determined")
    if report.accelerations:
        lines.append(
            "Answer what was asked. Numerical integration (integrate_motion) only if the user asks; it "
            "needs their parameter values, initial conditions and time span, never yours."
        )
    if method_data:
        lines.append(
            "handbook methods: "
            + "; ".join(f"{m['id']} ({m['title']}, {m['verification']})" for m in method_data)
        )
        known.extend(m["statement_latex"] for m in method_data)
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        report.status.value,
        quoted_latex=quoted,
        formula_roles=roles,
        variables=tuple(report.coordinates),
    )


# What the model is told about the held momentum and a renaming the user may want (#153: the maintainer's choice).
ROUTH_SYMBOL_NOTE = (
    "each momentum stays the symbol shown (p_{c}); a value or another name (for example E = -p_t) is the user's "
    "own step: offer `substitute` with their relation, never rename it yourself; "
)


def run_routh_reduce(args: RouthReduceArgs, ctx: ToolContext) -> ToolOutput:
    source = strip_assignment(args.lagrangian, "L")
    syntax = resolve_syntax(source, args.format)
    report = ctx.engine.routh_reduce(
        source, args.coordinates, args.cyclic, args.time, args.assumptions, format=syntax
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="routh_reduce",
        type="routh",
        title="Routh reduction",
        data={
            **report.model_dump(mode="json"),
            "request": {
                "lagrangian": args.lagrangian if syntax == "latex" else report.lagrangian_latex,
                "coordinates": args.coordinates,
                "cyclic": args.cyclic,
                "time": args.time,
                "assumptions": args.assumptions,
            },
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = []
    if report.status.value == "ok" and report.result_latex:
        lines.append(
            f"Routhian (a Lagrangian for {', '.join(report.remaining)}, time {report.time}): "
            f"$R = {report.result_latex}$"
        )
        known.append(report.result_latex)
        for held in report.held_fixed:
            lines.append(f"held fixed: ${held.latex}$ ({held.reason})")
            known.append(held.latex)
        for rebuilt in report.reconstruction:
            lines.append(f"velocity of the removed coordinate: ${rebuilt.latex}$")
            known.append(rebuilt.latex)
        if report.restrictions_latex:
            lines.append(
                "valid only where "
                + ", ".join(f"${r}$" for r in report.restrictions_latex)
                + " (the momenta are solved for the velocities there)"
            )
            known.extend(report.restrictions_latex)
        elif not report.restrictions_complete:
            lines.append("domain restrictions could not be fully determined")
        checks = report.checks
        lines.append(
            "evidence: Euler-Lagrange residual of R on motions of L at "
            + ", ".join(
                f"{v.numeric_points_agreed}/{v.numeric_points_checked}"
                for v in checks.euler_lagrange
            )
            + " points, velocities rebuilt at "
            + ", ".join(
                f"{v.numeric_points_agreed}/{v.numeric_points_checked}"
                for v in checks.reconstruction
            )
            + (
                f", R = L - sum p c_dot at {checks.definition.numeric_points_agreed}/"
                f"{checks.definition.numeric_points_checked}"
                if checks.definition
                else ""
            )
            + f"; symbolic leg: {checks.symbolic_note or 'not run'}"
        )
        lines.append(f"convention: {report.convention}")
        lines.append(ROUTH_SYMBOL_NOTE + "the result id names R, with its restrictions.")
    elif report.reason:
        lines.append(f"reason: {report.reason}")
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        report.status.value,
        variables=tuple(report.remaining),
    )


def effective_potential_request(args: EffectivePotentialArgs) -> EffectivePotentialInput:
    """The engine request; `format: auto` picks one strict parser for the metric and the fixed values as written."""
    cells = [str(c) for row in args.metric for c in row] + list(args.fixed.values())
    syntax = resolve_syntax(" ".join(cells), args.format)
    return EffectivePotentialInput(**args.model_dump(exclude={"format"}), format=syntax)


def run_effective_potential(args: EffectivePotentialArgs, ctx: ToolContext) -> ToolOutput:
    request = effective_potential_request(args)
    report = ctx.engine.effective_potential(request)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="effective_potential",
        type="effective_potential",
        title="Effective potential",
        data={**report.model_dump(mode="json"), "request": request.model_dump(mode="json")},
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = []
    if report.status.value == "ok" and report.result_latex:
        lines.append(f"normalisation (the user's): ${report.normalisation_latex}$")
        lines.append(f"radial equation: ${report.result_latex}$")
        known.append(report.result_latex)
        if report.veff_latex:
            lines.append(f"effective potential: ${report.veff_latex}$")
            known.append(report.veff_latex)
        for held in report.held_fixed:
            lines.append(f"held fixed: ${held.latex}$ ({held.reason})")
            known.append(held.latex)
        if report.fixed:
            lines.append(
                "restricted to "
                + ", ".join(f"${f}$" for f in report.fixed)
                + " after computing that the geodesic equations keep it there ("
                + "; ".join(
                    f"{c.coordinate}: acceleration {'exactly 0' if c.symbolic else 'numerically 0'}"
                    for c in report.consistency
                )
                + ")"
            )
        if report.restrictions_latex:
            lines.append(
                "valid only where "
                + ", ".join(f"${r}$" for r in report.restrictions_latex)
                + " (restrictions on the coordinates, not statements about singularities)"
            )
            known.extend(report.restrictions_latex)
        elif not report.restrictions_complete:
            lines.append("domain restrictions could not be fully determined")
        checks = report.checks

        def agreed(v: Verification | None) -> str:
            return f"{v.numeric_points_agreed}/{v.numeric_points_checked}" if v else "not run"

        lines.append(
            "evidence: r_dot^2 + V_eff - alpha p^2 at "
            f"{agreed(checks.normalisation)} points of the whole system on g(v, v) = kappa; the radial "
            f"acceleration of the full geodesic equations equals -V_eff'/2 at {agreed(checks.radial_acceleration)}; "
            f"symbolic leg: {checks.symbolic_note or 'not run'}. "
            + (
                "Proved symbolically and checked numerically."
                if report.verification and report.verification.symbolic_zero
                else "NO symbolic proof of every leg: say 'checked numerically', never 'proved'."
            )
        )
        lines.append(f"convention: {report.convention}")
        lines.append(
            ROUTH_SYMBOL_NOTE
            + "the result id names the radial equation, with its restrictions; V_eff is a numbered row (a name)."
        )
    elif report.reason:
        lines.append(f"reason: {report.reason}")
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        report.status.value,
        variables=tuple(args.coordinates),
    )


def run_expand_motion(args: ExpandMotionArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.expand_motion(
        args.lagrangian,
        args.coordinates,
        args.time,
        args.assumptions,
        args.equilibrium,
        args.order,
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="expand_motion",
        type="expansion",
        title="Expansion about an equilibrium",
        data={
            "report": report.model_dump(mode="json"),
            "request": {
                "lagrangian": args.lagrangian,
                "coordinates": args.coordinates,
                "time": args.time,
                "assumptions": args.assumptions,
            },
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = [report.lagrangian_latex] if report.lagrangian_latex else []
    quoted: list[tuple[str, str]] = []
    if report.equilibrium:
        lines.append(
            "equilibrium: " + ", ".join(f"{e.name} = ${e.latex}$" for e in report.equilibrium)
        )
    if report.accelerations_at_point:
        lines.append(
            "accelerations at this point at zero velocity (from the checked equations of motion): "
            + ", ".join(f"{a.name}: ${a.latex}$" for a in report.accelerations_at_point)
        )
        lines.append(
            "A point is an equilibrium only where every acceleration is zero; Minerva does not search for "
            "equilibria. Do not write a linearisation about this point yourself."
        )
        quoted.extend((a.latex, NOT_VERIFIED) for a in report.accelerations_at_point)
    for e in report.equations:
        ok = e.verification is not None and e.verification.passed
        lines.append(
            f"expansion ({e.coordinate}, {'verified' if ok else 'NOT verified'}): ${e.full_latex}$"
        )
        if ok:
            known.append(e.full_latex)
            known.extend(t.latex for t in e.terms)
        else:
            quoted.append((e.full_latex, NOT_VERIFIED))
            quoted.extend((t.latex, NOT_VERIFIED) for t in e.terms)
    if report.stiffness_latex:
        lines.append(f"linear part, A (uddot = A u + B v): ${report.stiffness_latex}$")
        known.append(report.stiffness_latex)
    if report.velocity_latex:
        lines.append(f"velocity terms, B: ${report.velocity_latex}$")
        known.append(report.velocity_latex)
    if report.characteristic_latex:
        lines.append(f"characteristic polynomial: ${report.characteristic_latex}$")
        known.append(report.characteristic_latex)
    for m in report.modes:
        claim = {
            "positive": "omega^2 provably positive",
            "negative": "omega^2 provably negative (linearised equations only)",
            "zero": "omega^2 is zero",
            "unknown": "sign not decided by the declared assumptions",
        }[m.sign]
        lines.append(
            f"normal mode (verified={m.verified}; {claim}): ${m.omega_squared_latex}$"
            + (f"; ${m.omega_latex}$" if m.omega_latex else "")
            + (f"; eigenvector ${m.eigenvector_latex}$" if m.eigenvector_latex else "")
        )
        known.append(m.omega_squared_latex)
        known.extend(x for x in (m.omega_latex, m.eigenvector_latex) if x)
    lines.extend(f"note: {n}" for n in report.notes)
    if report.status.value == "ok":
        lines.append(
            "The expansion is local: it says nothing about motion far from the equilibrium. "
            "Do not state stability unless a mode's sign is marked provable."
        )
    return ToolOutput(card, "\n".join(lines), known, report.status.value, quoted_latex=quoted)


def run_perturbation(args: PerturbationArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.perturbation_solve(
        args.lagrangian,
        args.coordinates,
        args.time,
        args.assumptions,
        args.small_parameter,
        args.equilibrium,
        args.order,
        args.compare,
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="perturbation_solve",
        type="perturbation",
        title="Perturbation solution",
        data={
            "report": report.model_dump(mode="json"),
            # What was solved, so the card's comparison form can resend exactly this with the user's numbers.
            "request": {
                "lagrangian": args.lagrangian,
                "coordinates": args.coordinates,
                "time": args.time,
                "assumptions": args.assumptions,
                "small_parameter": args.small_parameter,
                "equilibrium": args.equilibrium,
                "order": args.order,
            },
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = [report.lagrangian_latex] if report.lagrangian_latex else []
    for label, value in (
        ("unperturbed frequency", report.linear_frequency_latex),
        ("frequency", report.frequency_latex),
        ("period ratio", report.period_ratio_latex),
        ("solution", report.solution_latex),
    ):
        if value:
            lines.append(f"{label}: ${value}$")
            known.append(value)
    for o in report.orders:
        known.append(o.shape_latex)
        if o.frequency_latex:
            known.append(o.frequency_latex)
    if report.verification:
        v = report.verification
        lines.append(
            f"verified: residual falls at the claimed order={v.residual_passed} "
            f"({v.parameter_sets_checked} parameter set(s)), initial conditions={v.initial_conditions_passed}, "
            f"bounded (no secular term)={v.bounded}"
        )
    if report.comparison:
        c = report.comparison
        if c.status.value == "ok":
            lines.append(
                f"comparison with the verified numerical solution (a measurement on this span only): "
                f"max error {c.max_error:.3g} at the given small parameter, {c.max_error_half:.3g} at half; "
                f"observed order {c.observed_order if c.observed_order is None else round(c.observed_order, 2)}"
                f" (predicted {c.predicted_order}); error scaling: {c.scaling}"
            )
        else:
            lines.append(f"comparison not shown ({c.status.value}): {c.message}")
    lines.extend(f"note: {n}" for n in report.notes)
    if report.status.value == "ok" and report.comparison is None:
        lines.append(
            "To see how well it holds, ask the user for numbers (every parameter, the small parameter or "
            "amplitude, an end time) and call again with `compare`; never choose them yourself. The series "
            "is local to small values of the small parameter and says nothing about large ones."
        )
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def run_discovery(args: DiscoveryArgs, ctx: ToolContext) -> ToolOutput:
    pins = None
    if any(
        x is not None for x in (args.degree, args.power_bound, args.harmonics, args.time_degree)
    ):
        pins = Pins(
            degree=args.degree,
            power_bound=args.power_bound,
            harmonics=args.harmonics,
            time_degree=args.time_degree,
        )
    system = "hamiltonian" if args.hamiltonian is not None else "lagrangian"
    source = args.hamiltonian if args.hamiltonian is not None else str(args.lagrangian)
    source = strip_assignment(source, "H" if system == "hamiltonian" else "L")
    report = ctx.engine.discover_invariants(
        source,
        args.coordinates,
        system,
        args.momenta,
        args.angles,
        args.budget,
        pins,
        args.time,
        args.assumptions,
        format=resolve_syntax(source, args.format),
    )
    log_search_events(report.events)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="find_conserved_quantities",
        type="discovery",
        title="Conserved quantities",
        data={"report": report.model_dump(mode="json")},
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = [report.function_latex] if report.function_latex else []
    if report.reduction is not None:
        # Issue #152: the search ran on the Routh-reduced system (the reduction verified by its own check).
        red = report.reduction
        lines.append(
            f"reduced first by the cyclic coordinates {', '.join(red.cyclic)}: the families below are "
            f"families of the reduced system of {', '.join(red.remaining)}, with the held momenta as "
            f"parameters; Routhian $R = {red.routhian_latex}$"
        )
        known.append(red.routhian_latex)
        for held in red.held_fixed:
            lines.append(f"held fixed: ${held.latex}$")
            known.append(held.latex)
        if red.restrictions_latex:
            lines.append(
                "the reduction holds only where "
                + ", ".join(f"${r}$" for r in red.restrictions_latex)
            )
            known.extend(red.restrictions_latex)
    if report.angles:
        lines.append("treated as angles (cos and sin): " + ", ".join(report.angles))
    searched = [t for t in report.tiers if t.outcome == "searched"]
    if searched:
        lines.append(
            f"searched {len(searched)} families, from: {searched[0].description}; up to: "
            f"{searched[-1].description}"
        )
    roles: dict[str, str] = {}
    for c in report.constants:
        label = "already known" if c.kind == "known" else "new, verified on the equations of motion"
        lines.append(f"{c.id} ({label}; {c.independence}): ${c.expression_latex}$")
        known.append(c.expression_latex)
        if c.verified:  # the model's later `C_{4} = ...` is compared with it (claim_evidence)
            roles[c.expression_latex] = "conserved"
            known.extend(
                _right_side(c.expression_latex)
            )  # the bare expression, as the model restates it
    if report.independence:
        ind = report.independence
        lines.append(
            f"functionally independent: {ind.rank_lower}"
            + (" (proved)" if ind.rank_proved else f" to {ind.rank_upper} (lower bound proved)")
            + (f"; at most {ind.max_possible} are possible" if ind.max_possible else "")
        )
        for rel in ind.relations:
            lines.append(f"algebraic relation (exact): ${rel.latex}$")
            known.append(rel.latex)
        lines.extend(f"note: {n}" for n in ind.notes)
    if report.unexplored:
        lines.append("not searched: " + "; ".join(report.unexplored[:4]))
    lines.extend(f"note: {n}" for n in report.notes)
    lines.extend(f"limit: {n}" for n in report.limitations)
    if report.status.value == "ok" and not report.new_constants:
        lines.append(
            "No additional constant was found within the explored families. Say exactly that: it does "
            "not mean the system has none."
        )
    if report.new_constants:
        lines.append(
            "These are constants in the searched families only. Naming one (for example as the "
            "Laplace-Runge-Lenz vector) is a recognition you may offer, not something this result proves."
        )
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        report.status.value,
        formula_roles=roles,
        variables=tuple(report.coordinates),
    )


def run_invariants(args: InvariantArgs, ctx: ToolContext) -> ToolOutput:
    source = strip_assignment(args.lagrangian, "L")
    report = ctx.engine.search_invariants(
        source,
        args.coordinates,
        args.angles,
        args.degree,
        args.power_bound,
        args.harmonics,
        args.time,
        args.assumptions,
        format=resolve_syntax(source, args.format),
    )
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="search_invariants",
        type="invariants",
        title="Search for more constants of motion",
        data={"report": report.model_dump(mode="json")},
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = [report.lagrangian_latex] if report.lagrangian_latex else []
    roles: dict[str, str] = {}
    if report.ansatz:
        lines.append(f"searched: {report.ansatz}")
    if report.known:
        lines.append("already known and factored out: " + "; ".join(report.known))
    for c in report.found:
        lines.append(
            f"new constant of motion (verified on the equations of motion): ${c.expression_latex}$"
        )
        known.append(c.expression_latex)
        roles[c.expression_latex] = "conserved"
        known.extend(_right_side(c.expression_latex))
    lines.extend(f"note: {n}" for n in report.notes)
    if report.found:
        lines.append(
            "These are constants in the searched family only. Naming them (for example as the "
            "Laplace-Runge-Lenz vector) is a recognition you may offer, not something this result proves."
        )
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        report.status.value,
        formula_roles=roles,
        variables=tuple(report.coordinates),
    )


def _motion_summary(report: Any) -> list[str]:
    lines: list[str] = []
    values = ", ".join(f"{k}={v:g}" for k, v in report.parameters.items()) or "no parameters"
    lines.append(
        f"values as read: {values}; q(0)={report.initial_positions}; qdot(0)={report.initial_velocities}; "
        f"t from {report.t_start:g} to {report.t_end:g}"
        + (f"; sweeping {report.sweep_name}" if report.sweep_name else "")
    )
    for run in report.runs:
        label = (
            f"{report.sweep_name}={run.parameter_value:g}"
            if run.parameter_value is not None
            else "run"
        )
        v = run.verification
        if run.status.value == "ok":
            ranges = "; ".join(
                f"{name}: min {min(row):.4g}, max {max(row):.4g}, final {row[-1]:.4g}"
                for name, row in zip(report.coordinates, run.q, strict=True)
            )
            lines.append(
                f"- {label}: ok; {ranges}; verified: method difference {v.method_difference:.1e}, "
                f"reversal error {v.reversal_error:.1e}, constants of motion followed {v.drift_checked}"
                + (f", max drift {v.max_drift:.1e}" if v.max_drift is not None else "")
            )
        else:
            lines.append(f"- {label}: {run.status.value}; {run.message}")
    return lines


def _user_wrote(value: float, written: frozenset[float]) -> bool:
    return any(abs(value - w) <= 1e-12 * max(1.0, abs(value)) for w in written)


def values_provenance(texts: list[str], ctx: ToolContext) -> tuple[str, list[str]]:
    """Who chose the numbers of a numerical run: `user` (typed by them, or on the card form),
    `assistant_delegated` (they told the assistant to choose) or `assistant` (the model supplied numbers
    that are in none of the user's messages). The listed values are the ones the user did not write. A
    label, never a refusal: a number the user wrote another way (`10^3` for 1000) is listed too."""
    if ctx.user_numbers is None:
        return "user", []
    if ctx.numbers_delegated:
        return "assistant_delegated", texts
    mine = [t for t in texts if not all(_user_wrote(x, ctx.user_numbers) for x in numbers_in(t))]
    return ("assistant" if mine else "user"), mine


def _provenance_note(who: str, values: list[str]) -> str | None:
    shown = ", ".join(values[:12]) + (" ..." if len(values) > 12 else "")
    if who == "assistant_delegated":
        return (
            "values chosen by the assistant because the user asked it to choose: "
            f"{shown}. Tell the user exactly these values."
        )
    if who == "assistant":
        return (
            "values the user did not write: "
            f"{shown}. The card says so. Tell the user these were not theirs and ask them to confirm "
            "or change them."
        )
    return None


def _ode_value_texts(args: OdeNumericArgs) -> list[str]:
    texts: list[str] = []
    for item in args.conditions:
        if isinstance(item, str):
            texts.append(item)
        else:
            prime = "'" * item.order
            texts.append(f"{item.unknown}{prime}({item.at}) = {item.value}")
    texts.extend(f"{k} = {v:g}" for k, v in args.parameters.items())
    if args.t_end is not None:
        texts.append(f"t_end = {args.t_end:g}")
    return texts


def _motion_value_texts(args: MotionArgs) -> list[str]:
    texts = [f"{k} = {v:g}" for k, v in args.parameters.items()]
    for name, q, v in zip(
        args.coordinates, args.initial_positions, args.initial_velocities, strict=True
    ):
        texts.append(f"{name}(t_start) = {q:g}")
        texts.append(f"d{name}/dt(t_start) = {v:g}")
    if args.t_start != 0:
        texts.append(f"t_start = {args.t_start:g}")
    texts.append(f"t_end = {args.t_end:g}")
    if args.sweep is not None:
        texts.append(f"{args.sweep.name} in " + ", ".join(f"{v:g}" for v in args.sweep.values))
    return texts


def run_motion(args: MotionArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.integrate_motion(args)
    who, mine = values_provenance(_motion_value_texts(args), ctx)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="integrate_motion",
        type="motion",
        title="Numerical solution",
        data={
            "report": report.model_dump(mode="json"),
            "request": args.model_dump(mode="json"),
            "values_chosen_by": who,
            "assistant_values": mine,
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    note = _provenance_note(who, mine)
    if note:
        lines.append(note)
    known: list[str] = []
    if report.lagrangian_latex:
        lines.append(f"Lagrangian: ${report.lagrangian_latex}$")
        known.append(report.lagrangian_latex)
    for a in report.accelerations:
        lines.append(f"acceleration: ${a}$")
        known.append(a)
    if report.runs:
        lines.extend(_motion_summary(report))
    lines.extend(f"note: {n}" for n in report.notes)
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def _ode_status(result: OdeAnalysis | OdeSolution | OdeNumericReport) -> str:
    return result.status.value


def _ode_card(
    tool: str,
    kind: Literal["ode_analysis", "ode_solution", "ode_numeric"],
    title: str,
    result: OdeAnalysis | OdeSolution | OdeNumericReport,
    request: OdeInput,
) -> Card:
    return Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type=kind,
        title=title,
        data={"report": result.model_dump(mode="json"), "request": request.model_dump(mode="json")},
    )


def _ode_reading(
    result: OdeAnalysis | OdeSolution | OdeNumericReport,
) -> tuple[list[str], list[tuple[str, str]]]:
    """How the equation was read, for the model; the equations are the user's input, so they are
    quoted and never marked as verified."""
    meaning = result.interpretation
    if meaning is None:
        return [], []
    lines = [
        "read as: unknowns "
        + ", ".join(meaning.unknowns)
        + f"; independent variable {meaning.independent}; parameters "
        + (", ".join(meaning.parameters) or "none")
    ]
    lines.extend(f"equation as read: ${eq}$" for eq in meaning.equations_latex)
    lines.extend(f"condition as read: ${c}$" for c in meaning.conditions_latex)
    lines.extend(f"note: {n}" for n in meaning.notes)
    quoted = [(eq, QUOTED_INPUT) for eq in [*meaning.equations_latex, *meaning.conditions_latex]]
    return lines, quoted


def run_ode_analyze(args: OdeAnalyzeArgs, ctx: ToolContext) -> ToolOutput:
    request = OdeAnalyzeInput(**args.model_dump())
    result = ctx.engine.ode_analyze(request)
    log_ode("ode_analyze", _ode_status(result), result.diagnostics, result.duration_ms)
    card = _ode_card("ode_analyze", "ode_analysis", "Differential equation", result, request)
    lines = [f"status={result.status.value}; {result.message}".rstrip("; ")]
    reading, quoted = _ode_reading(result)
    lines.extend(reading)
    known: list[str] = []
    s = result.structure
    if s is not None:
        lines.append(
            f"structure: {s.kind}, order {s.order}, {s.state_dimension} first-order states; "
            f"linear={s.linear}; homogeneous={s.homogeneous}; constant coefficients="
            f"{s.constant_coefficients}; autonomous={s.autonomous}; solved for the highest "
            f"derivative={s.solved_for_highest}"
        )
        lines.append(
            "classes (SymPy's classification; each solver verifies its own result): "
            + (", ".join(result.classes) or "none recognised")
        )
        for solved in result.solved_latex:
            lines.append(f"solved form: ${solved}$")
            known.append(solved)
        for restriction in result.restrictions_latex:
            lines.append(f"valid where ${restriction}$")
            known.append(restriction)
        if result.problem_kind == "general":
            lines.append("conditions: none given")
        else:
            lines.append(f"conditions: {result.problem_kind}")
        if result.conditions_needed:
            lines.append("still needed: " + ", ".join(result.conditions_needed))
    ranked = [m for m in result.methods if m.applicable]
    for m in ranked:
        needs = "; ".join(m.requires)
        lines.append(
            f"{m.rank}. {m.id} (tool {m.tool}{', ' + m.action if m.action else ''}): {m.reason}"
            + (f". Needs: {needs}" if needs else "")
        )
    skipped = [m for m in result.methods if not m.applicable]
    if skipped:
        lines.append("not applicable: " + "; ".join(f"{m.id} ({m.reason})" for m in skipped))
    q = result.qualitative
    if q is not None:
        lines.append(
            f"equilibria and local stability: status={q.status.value}; {q.message}".rstrip("; ")
        )
        for e in q.equilibria:
            lam = ", ".join(f"${x}$" for x in e.eigenvalues_latex) or ", ".join(
                e.eigenvalues_numeric
            )
            lines.append(
                f"- equilibrium ${', '.join(e.point_latex)}$; eigenvalues {lam or 'not given'}; "
                f"{e.classification_text}"
            )
            known.extend(e.point_latex)
        if q.status.value == "ok":
            lines.append(
                f"equilibria found by solving f = 0 exactly (complete list: {q.complete}); each confirmed by "
                "substitution; the Jacobian was checked against numerical differences. "
                + q.local_note
            )
            if q.direction_field is not None:
                lines.append(
                    "a direction field was computed on the user's window (a picture of f, not of a solution)"
                )
        lines.extend(f"note: {n}" for n in q.notes)
    lines.extend(f"note: {n}" for n in result.notes)
    if result.status.value == "ok":
        lines.append(
            "If you list methods, offer only the applicable ones, in this order, in these words. 'Applicable' means Minerva "
            "will try and check it, not that it will succeed. For a numerical solution the USER must give "
            "every initial value, parameter value and the end of the interval: ask; the card has a form "
            "(only if the user tells you to choose them may you pick them, and say which)."
        )
    return ToolOutput(
        card,
        "\n".join(lines),
        known,
        result.status.value,
        quoted,
        choices=tuple(m.id for m in ranked) if result.status.value == "ok" else (),
    )


def run_ode_symbolic(args: OdeSymbolicArgs, ctx: ToolContext) -> ToolOutput:
    request = OdeSolveInput(**args.model_dump())
    result = ctx.engine.ode_solve_symbolic(request)
    log_ode("ode_solve_symbolic", _ode_status(result), result.diagnostics, result.duration_ms)
    card = _ode_card("ode_solve_symbolic", "ode_solution", "Closed-form solution", result, request)
    lines = [f"status={result.status.value}; {result.message}".rstrip("; ")]
    reading, quoted = _ode_reading(result)
    lines.extend(reading)
    known: list[str] = []
    for item in result.solutions:
        v = item.verification
        proof = (
            "also proved by a symbolic zero test"
            if v.symbolic_zero
            else "NO symbolic proof (say 'numerically checked', never 'proved')"
        )
        family = {
            "general": "general family",
            "particular": "particular solution",
            "partial": "family with fewer independent constants than the order",
        }[item.family]
        where = "" if item.evaluated else "; an integral remains unevaluated (a representation)"
        if item.expansion is not None:
            how = (
                "the truncated result, put into the equation as written, leaves a residual that falls "
                f"at the claimed order ({v.points_agreed} of {v.points_checked} confirmations); "
                "a numerical check, not a proof"
            )
        else:
            how = (
                f"numerically checked at {v.points_agreed} of {v.points_checked} points, derivatives "
                f"taken numerically; {proof}"
            )
        lines.append(
            f"solution ({item.kind}, {family}{', constants ' + ', '.join(item.constants) if item.constants else ''}"
            f"{where}): {how}"
        )
        for equation in item.equations_latex:
            lines.append(f"  ${equation}$")
            known.append(equation)
            known.append(equation.split(" = ", 1)[-1])
        if item.expansion is not None:
            e = item.expansion
            lines.append(
                f"  {e.kind.replace('_', ' ')} to order {e.order}"
                + (f" about ${e.point_latex}$" if e.point_latex else "")
                + f". {e.validity}"
            )
            if e.secular_orders:
                lines.append(
                    "  terms that grow with the variable at order(s) "
                    + ", ".join(map(str, e.secular_orders))
                    + ": valid only on bounded intervals; do not call it valid for long times"
                )
        for c in item.conditions:
            lines.append(
                f"  condition ${c.latex}$: {'satisfied' if c.satisfied else 'NOT satisfied'}"
            )
        if item.restrictions_latex:
            lines.append(
                "  valid only where " + ", ".join(f"${r}$" for r in item.restrictions_latex)
            )
            known.extend(item.restrictions_latex)
    if result.dropped:
        lines.append(f"{result.dropped} candidate(s) failed their checks and are NOT shown")
    lines.extend(f"note: {n}" for n in result.notes[-2:])
    if result.status.value != "ok":
        lines.append(
            "Nothing is claimed about whether a closed form exists. Say what the status means, and "
            "offer the numerical method if the user can give the numbers."
        )
    return ToolOutput(card, "\n".join(lines), known, result.status.value, quoted)


def _series_summary(report: OdeNumericReport) -> list[str]:
    lines = []
    for s in report.series:
        values = s.values
        lines.append(
            f"{s.label_latex}: min {min(values):.6g}, max {max(values):.6g}, "
            f"at the start {values[0]:.6g}, at the end {values[-1]:.6g}"
        )
    return lines


def run_ode_numeric(args: OdeNumericArgs, ctx: ToolContext) -> ToolOutput:
    request = OdeNumericInput(**args.model_dump())
    report = ctx.engine.ode_solve_numerical(request)
    log_ode("ode_solve_numerical", _ode_status(report), report.diagnostics, report.duration_ms)
    card = _ode_card("ode_solve_numerical", "ode_numeric", "Numerical solution", report, request)
    who, mine = values_provenance(_ode_value_texts(args), ctx)
    card.data["values_chosen_by"] = who
    card.data["assistant_values"] = mine
    lines = [f"status={report.status.value}; {report.message}".rstrip("; ")]
    note = _provenance_note(who, mine)
    if note:
        lines.append(note)
    reading, quoted = _ode_reading(report)
    lines.extend(reading)
    known: list[str] = []
    if report.method_used:
        lines.append(
            f"method: {report.method_used} ({report.method_reason}); "
            f"{report.steps or 0} steps, {report.evaluations or 0} evaluations of the equation"
        )
    if report.status.value == "ok":
        lines.append(
            f"interval [{report.t_start:g}, {report.t_end:g}]; rtol {report.rtol:g}, atol {report.atol:g}; "
            "initial values: "
            + ", ".join(f"{i.label_latex}={i.value:g}" for i in report.initial)
            + (
                "; parameters: " + ", ".join(f"{k}={v:g}" for k, v in report.parameters.items())
                if report.parameters
                else ""
            )
            + (
                " (all supplied by the user)"
                if who == "user"
                else " (not all supplied by the user: see above)"
            )
        )
        lines.extend(_series_summary(report))
    if report.verification is not None:
        for c in report.verification.checks:
            detail = (
                f" ({c.value:.2e} against {c.tolerance:.1e})"
                if c.value is not None and c.tolerance
                else ""
            )
            lines.append(f"check {c.name.replace('_', ' ')}: {c.status}{detail}")
        if report.verification.first_integral_latex:
            known.append(report.verification.first_integral_latex)
            lines.append(
                f"conserved quantity checked: ${report.verification.first_integral_latex}$"
            )
    comparison = report.comparison
    if comparison is not None:
        if comparison.status.value == "ok" and comparison.max_difference is not None:
            lines.append(
                f"compared with the closed form given: largest difference {comparison.max_difference:.2e} "
                "(relative to the size of the closed form); two separately verified results, a "
                "measurement and not a bound on either's error"
            )
        else:
            lines.append(f"comparison with the closed form not made: {comparison.message}")
    if report.warnings:
        lines.append("warnings: " + ", ".join(report.warnings))
    if report.status.value == "ok":
        lines.append(
            "This is a numerical approximation on the interval given: not exact, not valid beyond it. "
            "The checks are measurements, not an error bound."
        )
    else:
        lines.append("No trajectory is shown. Do not describe or estimate one.")
    return ToolOutput(card, "\n".join(lines), known, report.status.value, quoted)


def run_dimensional(args: DimensionalArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.dimensional_analysis(
        args.quantities,
        args.unknown,
        args.repeating,
        constant_candidates(ctx.kb) if args.unknown else [],
    )
    methods = (
        ctx.kb.search(SearchQuery(features=report.features, chapter="physics.methods", limit=4))
        if report.features
        else []
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="dimensional_analysis",
        type="dimensional",
        title="Dimensional analysis",
        data={"report": report.model_dump(mode="json"), "methods": method_data},
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = []
    if report.quantities:
        lines.append(
            "units as read: "
            + "; ".join(f"{q.name} = [{q.dimension_text}]" for q in report.quantities)
        )
    for g in report.groups:
        lines.append(f"group ${g.label}$ = ${g.latex}$ (dimensionless, verified)")
        known.append(g.latex)
    if report.closure:
        lines.append(f"closure={report.closure}")
    if report.relation_latex:
        lines.append(
            f"relation: ${report.relation_latex}$ (C and f are not determined by dimensions)"
        )
        known.append(report.relation_latex)
    if report.cannot_enter:
        lines.append("cannot enter by dimensions alone: " + ", ".join(report.cannot_enter))
    if report.missing:
        m = report.missing
        lines.append(
            f"MISSING: a quantity with dimension [{m.missing_dimension_text}] "
            f"(unbalanced base units: {', '.join(m.unbalanced)}); {m.explanation}"
        )
        for sug in m.suggestions:
            lines.append(
                f"- adding {' and '.join(sug.ids)} closes it ({sug.closure}): ${sug.relation_latex}$"
            )
            if sug.relation_latex:
                known.append(sug.relation_latex)
        if not m.suggestions:
            lines.append("no single constant or pair of handbook constants closes it")
    lines.extend(report.tested)
    lines.extend(f"note: {n}" for n in report.notes)
    if method_data:
        lines.append(
            "handbook methods: "
            + "; ".join(f"{x['id']} ({x['title']}, {x['verification']})" for x in method_data)
        )
        known.extend(x["statement_latex"] for x in method_data)
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def _assumed_units(report: UnitsCheckReport, ctx: ToolContext) -> list[str]:
    """The quantities of the call whose unit the user did not state (`unit_statements`): a label on the card
    and in the tool text, never a refusal and never an input to the computation. `ctx.user_messages` is None
    outside a chat turn, where the numbers are the user's own."""
    if ctx.user_messages is None:
        return []
    pairs = [(q.name, q.dimension_text) for q in report.quantities if q.origin == "given"]
    return assumed_quantities(pairs, list(ctx.user_messages))


def run_units_check(args: UnitsCheckArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.check_units(args.equation, args.quantities, args.unknown)
    assumed = _assumed_units(report, ctx)
    methods = ctx.kb.search(
        SearchQuery(features=["dimensional:units-check"], chapter="physics.methods", limit=3)
    )
    method_data = [summarize(ctx.kb, e).model_dump(mode="json") for e in methods]
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="check_units",
        type="units",
        title="Unit check",
        data={
            "report": report.model_dump(mode="json"),
            "methods": method_data,
            "assumed_units": assumed,
        },
    )
    lines = [f"status={report.status.value}; {report.message}"]
    known: list[str] = []
    if report.equation_latex:
        lines.append(f"equation_as_read=${report.equation_latex}$")
        known.append(report.equation_latex)
    for i, side in enumerate(report.sides, start=1):
        lines.append(f"part {i}: ${side.latex}$ has dimension [{side.dimension_text}]")
    if report.consistent is not None:
        lines.append(f"consistent={report.consistent}")
    for d in report.derived:
        lines.append(f"dimension of {d.name}, given these inputs: [{d.dimension_text}]")
    if report.undetermined:
        lines.append(
            f"not determined: {', '.join(report.undetermined)} stay free (the equation fixes only "
            "combinations of them); say so and ask for a unit, never pick one"
        )
    for r in report.quantities:
        if r.origin == "time_derivative":
            lines.append(f"read {r.name} as {r.given}: [{r.dimension_text}]")
    if assumed:
        lines.append(
            "units not stated by the user (assumed by the assistant): "
            f"{', '.join(assumed)}. The card says so. Tell the user these were assumed, that the "
            "result holds given them, and ask them to confirm or correct them."
        )
    if report.missing_factor_text:
        lines.append(f"missing factor dimension: [{report.missing_factor_text}]")
    if report.problem:
        lines.append(
            f"problem: {report.problem}"
            + "".join(f"; ${t.latex}$ is [{t.dimension_text}]" for t in report.problem_terms)
        )
    lines.extend(f"note: {n}" for n in report.notes)
    return ToolOutput(card, "\n".join(lines), known, report.status.value)


def _entry_card_data(ctx: ToolContext, entry_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for entry_id in entry_ids:
        e = ctx.kb.get(entry_id)
        if e is not None:
            out.append(summarize(ctx.kb, e).model_dump(mode="json"))
    return out


def run_search(args: SearchArgs, ctx: ToolContext) -> ToolOutput:
    found = ctx.kb.search(
        SearchQuery(text=args.query, chapter=args.chapter, kind=args.kind, limit=args.limit)
    )
    ids = [e.id for e in found]
    entries = _entry_card_data(ctx, ids)
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="search_handbook",
        type="entries",
        title=f"Handbook: {args.query}",
        data={"query": args.query, "entries": entries},
    )
    if not entries:
        return ToolOutput(
            card,
            "no handbook entry matched this query. The handbook may simply not cover it: say so. "
            "Try different words at most once; never describe an entry that was not returned.",
            [],
            "no_results",
        )
    lines = [
        f"- {e['id']} ({e['title']}; verification={e['verification']}): ${e['statement_latex']}$"
        + (f" Valid: {e['validity']}" if e["validity"] else "")
        for e in entries
    ]
    if (
        len(entries) == 1
        and entries[0]["kind"] == "theorem"
        and entries[0]["verification"] == "stated"
    ):
        lines.append(f"For the derivation notes and source, call get_entry with id {ids[0]}.")
    return ToolOutput(card, "\n".join(lines), [e["statement_latex"] for e in entries])


def run_get_entry(args: EntryArgs, ctx: ToolContext) -> ToolOutput:
    entry = ctx.kb.get(args.id)
    if entry is None:
        return _error("get_entry", f"no handbook entry with id {args.id!r}; use search_handbook")
    data = summarize(ctx.kb, entry).model_dump(mode="json")
    data["symbols"] = [s.model_dump() for s in entry.symbols]
    data["notes"] = entry.notes
    card = Card(
        id=uuid.uuid4().hex[:8], tool="get_entry", type="entry", title=entry.title, data=data
    )
    text = (
        f"{entry.id}: {entry.title}; verification={entry.verification}; statement=${data['statement_latex']}$; "
        f"valid: {entry.validity or 'not restricted'}; notes: {entry.notes or '-'}"
    )
    if entry.verification == "stated":
        text += "\nEvidence: stated in the handbook. This lookup performed no mathematical check."
        if entry.reference:
            text += f" Source: {entry.reference.source}"
            if entry.reference.locator:
                text += f", {entry.reference.locator}"
    return ToolOutput(card, text, [data["statement_latex"]])


def run_load_tools(args: LoadToolsArgs, ctx: ToolContext) -> ToolOutput:
    """Ask for the tools of one or more groups. The loop adds them to the next request."""
    found = requested_groups({"groups": args.groups})
    unknown = [g for g in args.groups if str(g).strip().lower() not in found]
    if not found:
        return _error(
            "load_tools",
            f"unknown tool group(s) {', '.join(map(repr, args.groups))}; groups: {', '.join(GROUPS)}",
            "invalid_arguments",
            arguments_valid=False,
        )
    tools = [t for g in found for t in GROUP_TOOLS[g]]
    message = (
        f"Loaded the {' and '.join(found)} group(s); the tools are now available. Call them by "
        f"exactly these names, nothing before or after: {', '.join(tools)}."
    )
    if unknown:
        message += f" Unknown groups ignored: {', '.join(map(str, unknown))}."
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="load_tools",
        type="note",
        title="Tools loaded",
        data={"message": message, "groups": found},
    )
    return ToolOutput(card, message, [])


# --- controlled steps: substitute, rewrite one part, isolate a variable -----------------------------
class SubstituteArgs(SimplifyArgs):
    relations: list[str] = Field(
        min_length=1,
        max_length=4,
        description="Relations to use, each `left = right` in LaTeX, e.g. y^2 = 1 - x^2. They come "
        "from the user: never invent one. The left side is replaced by the right side.",
    )
    order: Literal["given", "simultaneous"] | None = Field(
        default=None,
        description="Only if the user said how several relations combine: `given` applies them one after "
        "another in the order listed, `simultaneous` all at once. Leave empty otherwise: the tool refuses "
        "when the order would change the result, and then you must ask the user.",
    )


class RewritePartArgs(SimplifyArgs):
    action: Literal["simplify", "expand", "factor", "cancel", "collect", "rule"] = Field(
        description="The move to apply to the chosen part. `rule` applies the handbook identity `rule_id`."
    )
    rule_id: str | None = Field(
        default=None, max_length=128, description="Handbook entry id when action is `rule`."
    )
    reverse: bool = Field(default=False, description="Read the identity right to left.")
    part: str | None = Field(
        default=None,
        max_length=400,
        description="The part of the expression to change, in LaTeX. Empty: the whole expression.",
    )
    occurrence: int | None = Field(
        default=None,
        ge=1,
        le=1000,
        description="Which occurrence, when the part appears more than once. Ask the user; never guess.",
    )
    by: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="For `collect`: the variables or parts to collect by.",
    )


class IsolateArgs(BaseModel):
    equation: str = Field(
        max_length=MAX_INPUT,
        description="The equation `left = right` in LaTeX, e.g. s = u t + \\frac{1}{2} a t^2",
    )
    variable: str = Field(max_length=32, description="The unknown to solve for, e.g. t")
    assumptions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Properties of symbols: real, positive, negative, nonnegative, nonpositive, nonzero, "
        "integer, rational.",
    )


def _step_card(tool: str, title: str, operation: str, result: Any) -> Card:
    return Card(
        id=uuid.uuid4().hex[:8],
        tool=tool,
        type="step",
        title=title,
        data={"operation": operation, "result": result.model_dump(mode="json")},
    )


def _step_known(result: Any) -> list[str]:
    """Every formula in a step result that the model may quote."""
    known = [x for x in (result.input_latex, result.result_latex) if x]
    for step in result.steps:
        known += [step.before_latex, step.after_latex, *step.conditions_latex]
        if step.display_latex:
            known.append(step.display_latex)
        if step.matched_latex:
            known.append(step.matched_latex)
    for premise in result.given:
        known.append(premise.latex)
        known += [side for side in premise.latex.split(" = ") if side]
    known += [*result.conditions_latex, *result.restrictions_latex]
    return known


def _probe_cut_note(v: Any) -> str:
    """Said when the targeted probes were stopped by the clock before their point cap (V-017): the check is
    incomplete, which is not a disagreement, and it did not pass."""
    if not getattr(v, "probes_cut_short", False):
        return ""
    return (
        "; check incomplete: the targeted probes were cut short by the time limit (not a disagreement), "
        "so this is not verified"
    )


def _evidence_clause(result: Any) -> str:
    v = result.verification
    if v is None:
        return ""
    return (
        f"checked numerically at {v.numeric_points_agreed}/{v.numeric_points_checked} points; "
        f"symbolic_zero={v.symbolic_zero}{_probe_cut_note(v)}"
    )


def run_substitute(args: SubstituteArgs, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.substitute(_expr(args), args.relations, order=args.order)
    card = _step_card("substitute", "Substitute", "substitute", result)
    head = f"status={result.status.value}; input_as_read=${result.input_latex}$"
    lines = []
    if result.status.value == "ok":
        head += f"; result=${result.result_latex}$; evidence={result.evidence}"
        if result.evidence == "conditional":
            head += (
                "; the result HOLDS GIVEN the user's relations "
                + ", ".join(f"${p.latex}$" for p in result.given)
                + ". Minerva did not check that they are true: say 'given', never 'proved'"
            )
        head += f"; {_evidence_clause(result)}"
        for i, step in enumerate(result.steps, start=1):
            shown = (
                f" (written ${step.display_latex}$ before combining)" if step.display_latex else ""
            )
            lines.append(f"- step {i}: ${step.before_latex}$ -> ${step.after_latex}${shown}")
        if result.restrictions_latex:
            head += "; valid only where " + ", ".join(f"${r}$" for r in result.restrictions_latex)
        if result.order_dependent:
            head += "; ANOTHER ORDER of the relations would give a different expression"
    else:
        head += f"; result=none ({result.reason.value if result.reason else result.message})"
        if result.reason is not None and result.reason.value in {
            "order_dependent",
            "cyclic",
            "deadline",
        }:
            head += (
                ". Ask the user whether to apply the relations in the order listed or all at once"
            )
    return ToolOutput(
        card, "\n".join([head, result.message, *lines]), _step_known(result), result.status.value
    )


def run_rewrite_part(args: RewritePartArgs, ctx: ToolContext) -> ToolOutput:
    rule = None
    if args.action == "rule":
        entry = ctx.kb.get(args.rule_id or "")
        if entry is None or entry.rule is None:
            return _error(
                "rewrite_part", "that handbook entry is not an identity that can be applied"
            )
        rule = entry.rule
    result = ctx.engine.rewrite_at(
        _expr(args),
        args.action,
        part=args.part,
        occurrence=args.occurrence,
        rule=rule,
        reverse=args.reverse,
        by=args.by,
    )
    card = _step_card("rewrite_part", "Change one part", "rewrite", result)
    head = f"status={result.status.value}; {_as_read(result.input_latex)}action={args.action}"
    lines: list[str] = []
    if result.status.value == "ok":
        head += f"; result=${result.result_latex}$; {_evidence_clause(result)}"
        for step in result.steps:
            head += f"; applied {step.name} to the part ${step.matched_latex}$"
        if result.restrictions_latex:
            head += "; valid only where " + ", ".join(f"${r}$" for r in result.restrictions_latex)
    elif result.status.value == "conditions_not_satisfied":
        needs = ", ".join(f"{c.variable} {c.assumption}" for c in result.unmet_conditions)
        head += f"; NOT APPLIED: the identity matches this part but needs {needs}. Ask whether they hold"
    else:
        head += "; result=none"
        if result.reason is not None and result.reason.value == "ambiguous_selection":
            for sub in result.subterms[:8]:
                lines.append(
                    f"- occurrence {sub.occurrence} of {sub.occurrences}: ${sub.latex}$ in ${sub.highlight_latex}$"
                )
            head += ". The part occurs more than once: ask the user which occurrence, then call again with `occurrence`"
    known = (
        _step_known(result)
        + [s.latex for s in result.subterms]
        + [s.highlight_latex for s in result.subterms]
    )
    return ToolOutput(card, "\n".join([head, result.message, *lines]), known, result.status.value)


def run_isolate(args: IsolateArgs, ctx: ToolContext) -> ToolOutput:
    result = ctx.engine.isolate(
        ExpressionInput(input=args.equation, format="latex", assumptions=args.assumptions),
        args.variable,
    )
    card = _step_card("isolate_variable", "Solve for a variable", "isolate", result)
    head = f"status={result.status.value}; equation_as_read=${result.equation_latex}$; unknown={args.variable}"
    known: list[str] = [x for x in [result.equation_latex] if x]
    lines: list[str] = []
    if result.status.value == "ok":
        if not result.solutions:
            head += "; NO SOLUTION (every candidate was excluded by a condition)"
        for i, sol in enumerate(result.solutions[:12], start=1):
            value = sol.latex.split(" = ", 1)[-1]
            needs = (
                f"; needs {', '.join(f'${c}$' for c in sol.conditions_latex)}"
                if sol.conditions_latex
                else ""
            )
            family = f"; family: {sol.branch}" if sol.branch else ""
            lines.append(f"- solution {i}: ${sol.latex}${needs}{family}")
            known += [sol.latex, value, *sol.conditions_latex]
        if result.conditions_latex:
            head += "; ALL solutions need " + ", ".join(f"${c}$" for c in result.conditions_latex)
        if result.excluded_latex:
            head += "; the equation itself excludes " + ", ".join(
                f"${c}$" for c in result.excluded_latex
            )
        if result.exceptional:
            head += (
                "; NOT COVERED when "
                + ", ".join(f"${c}$" for c in result.exceptional)
                + " (the equation degenerates there: say so)"
            )
        if result.assumption_note:
            head += f"; {result.assumption_note}"
        head += f"; every solution was substituted back; complete={result.complete}"
        known += [*result.conditions_latex, *result.excluded_latex, *result.exceptional]
    else:
        head += "; result=none (do not offer a partial answer)"
        if result.status.value == "unsupported":
            lines.append(
                "If the user asked about branches as a named parameter varies, check whether that "
                "parameter enters linearly. If it does, isolate the parameter in the same equation "
                "to describe the branch and keep the returned division conditions. This does not "
                "solve for the original unknown."
            )
    return ToolOutput(card, "\n".join([head, result.message, *lines]), known, result.status.value)


def _without_titles(schema: Any, names: bool = False) -> Any:
    """A JSON schema without Pydantic's generated `title`s, which repeat the field names and take window that the
    conversation needs. `names`: the keys of this object are field names, where `title` would be one."""
    if isinstance(schema, list):
        return [_without_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    return {
        key: _without_titles(value, not names and key in ("properties", "$defs"))
        for key, value in schema.items()
        if names or key != "title"
    }


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Any, ToolContext], ToolOutput]

    def schema(self) -> dict[str, Any]:
        params = _without_titles(self.args_model.model_json_schema())
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "search_handbook",
            "Search the handbook of verified formulas, identities, integrals, series, physics equations and constants.",
            SearchArgs,
            run_search,
        ),
        Tool(
            "get_entry",
            "Read one handbook entry by id (statement, validity conditions, how it was verified).",
            EntryArgs,
            run_get_entry,
        ),
        Tool(
            "simplify",
            "Simplify, expand, factor or rewrite an expression. Searches chains of handbook identities and "
            "SymPy moves toward the goal and verifies every step; the result lists the identities used "
            "(quote them by id), what was checked numerically versus symbolically, and identities that "
            "match but whose conditions are not provable from the declared assumptions (nothing is applied "
            "then). Reports 'unchanged' if nothing better was found, which does not show that none exists.",
            SimplifyToolArgs,
            run_simplify,
        ),
        Tool(
            "check_identity",
            'Is ONE equation the user stated an identity? For "is it true that A = B?". Returns proved equal, '
            "numerically equal (evidence), true only under a stated assumption, or not an identity with the "
            "point where the sides differ. Refuses definitions, equations of motion, matrix, vector and sum "
            "statements. With `along` it instead checks a relation `d/dt F = G` (or F conserved) along the "
            "solutions of an ODE the user stated: holds along (proved only with a symbolic zero), numerically "
            "holds, does not hold, or undecided; the symbolic and numeric legs are reported apart.",
            CheckIdentityArgs,
            run_check_identity,
        ),
        Tool(
            "substitute",
            "Replace the left side of the user's relation(s) `left = right` by the right side in an "
            "expression, step by step (for example x^2 + y^2 with y^2 = 1 - x^2 gives 1). The relations "
            "are the user's premises: Minerva does not check them, so a result that depends on them holds "
            "'given' them; say so, never 'proved'. If several relations give different results in "
            "different orders, or rewrite each other, the tool refuses until the user states the order.",
            SubstituteArgs,
            run_substitute,
        ),
        Tool(
            "rewrite_part",
            "Apply ONE move (a handbook identity by id, expand, factor, cancel, simplify, or collect terms "
            "by chosen variables) to one part of an expression and leave the rest alone; the whole "
            "expression is verified. Name the part in LaTeX, and the occurrence if it appears more than "
            "once (ask the user, never guess). An identity whose conditions are not provable from the "
            "assumptions is reported and not applied.",
            RewritePartArgs,
            run_rewrite_part,
        ),
        Tool(
            "isolate_variable",
            "Solve an equation for one variable: lists EVERY solution and the conditions each needs "
            "(for example a != 0), values the equation excludes, and parameter values where it degenerates. "
            "Covers polynomial and rational equations, and a variable that occurs once inside powers, "
            "roots, exp and log (a family with an integer k_1 where the logarithm is multi-valued). "
            "Each solution is substituted back and a separate check shows none was dropped. Periodic "
            "inverses (sin, cos), higher-degree symbolic polynomials and several occurrences of the "
            "variable in other forms are 'unsupported': report that, never a partial answer.",
            IsolateArgs,
            run_isolate,
        ),
        Tool(
            "differentiate",
            "Differentiate an expression symbolically with respect to one or more variables, to any "
            "order up to 10 (mixed partials too). Every step is checked against an independent "
            "numerical derivative. Reports 'unsupported' where no complex derivative exists (for "
            "example |x| for a complex x: declare x real; \\operatorname{Re}/\\operatorname{Im} of real "
            "variables are written out). By a vector or matrix: matrix_calculus "
            "(gradient/jacobian/hessian).",
            DifferentiateArgs,
            run_differentiate,
        ),
        Tool(
            "series",
            "Taylor expansion of an expression in one variable about a finite real point, to order 1-12. "
            "Coefficients are re-derived by an independent Cauchy-integral estimate and the remainder "
            "order measured; shown only if both agree. 'unsupported' for poles, branch points, logs "
            "and |x| (no Laurent, Puiseux or asymptotic series). Several variables: `approximation`, "
            "method `multivariable`. For a physical system, expand its equations of motion, not the answer.",
            SeriesArgs,
            run_series,
        ),
        Tool(
            "integrate",
            "Integrate an expression in one variable. Without bounds: an antiderivative, shown only "
            "if an independent numerical derivative of it matches the integrand. With both bounds "
            "(numbers, oo / -oo, or in declared parameters): a definite integral, shown only if "
            "independent numerical quadrature agrees at sampled parameter values; with `parameter`, "
            "its derivative by it (Leibniz rule); improper ones get a convergence verdict. Reports "
            "'conditions_not_satisfied' when convergence needs assumptions that were not declared "
            "(ask the user), and 'unsupported' when no closed form is found (that does not prove "
            "none exists).",
            IntegrateArgs,
            run_integrate,
        ),
        Tool(
            "matrix_calculus",
            "Calculus with noncommuting matrices and their exponentials: evaluate (explicit entries), "
            "simplify, differentiate, integrate or evolve; identity checks a stated equation with "
            "inverses and transposes on random matrices of the declared sizes.Differentiate \\exp(X(t)) for noncommuting "
            "X and X' (the Frechet derivative integral, never assumed to equal X' exp(X)), including "
            "time-dependent matrices A(t); integrate products such as \\exp(wA)\\exp(-wB) and Duhamel "
            "integrals \\exp((t-s)A) B \\exp(sA); evolve dU/dt = A(t)U with U(0)=I (closed form "
            "exp of the integral only when the generator commutes with itself at all times; explicit "
            "entries on a span the user gives are solved numerically). Declare every matrix (a size, "
            "or explicit entries). The method is chosen from the structure and the result is shown "
            "only if independent checks pass. A Sylvester equation, a block-matrix or integral "
            "representation is NOT an evaluated result and a numerical solution is an approximation "
            "on its span, not a closed form: say so. Matrices are never assumed to commute or to be "
            "invertible; ask the user before declaring either.",
            MatrixCalculusArgs,
            run_matrix_calculus,
        ),
        Tool(
            "geometry",
            "Differential geometry in explicit coordinates: give the coordinates and the metric once and "
            "ask for the inverse metric, determinant, Christoffel symbols, Riemann, Ricci and Einstein "
            "tensors, the Ricci scalar, Kretschmann and Ricci-squared invariants, symbolic geodesic "
            "equations, and covariant derivatives or index raising/lowering of a tensor field. Conventions "
            "are fixed and returned. Every quantity is shown only if independent numerical checks pass "
            "(metric compatibility, curvature symmetries, Bianchi identities, Euler-Lagrange); a symbolic "
            "proof is reported separately. The signature is never assumed, a degenerate or asymmetric "
            "metric is refused, and where the coordinates break down is reported. The geometry is not "
            "remembered: resend it with every call.",
            GeometryArgs,
            run_geometry,
        ),
        Tool(
            "vector_calculus",
            "Vector calculus in Cartesian, cylindrical or spherical coordinates: gradient, divergence, curl, "
            "Laplacian (scalar and vector), dot, cross and triple products, directional derivatives, partial "
            "derivatives with respect to a coordinate or time, the Jacobian of a coordinate system, and "
            "conversion of explicit fields between systems, and line, flux and volume integrals with the "
            "gradient, divergence and Stokes theorems over a domain the USER gives (action integrate). "
            "Declare each field (scalar or vector, arbitrary "
            "or explicit) and each constant. A result is shown only if an independent Cartesian "
            "finite-difference evaluation agrees (numerically checked, not a proof). Nothing is assumed "
            "smooth: a result that needs mixed partial derivatives to commute is withheld until the USER "
            "states the smoothness. The origin and axes are reported as restrictions, never analysed. "
            "The declarations are not remembered: resend them with every call.",
            VectorCalculusArgs,
            run_vector_calculus,
        ),
        Tool(
            "electromagnetism",
            "Derivations in electromagnetism from field equations the USER adopts as premises (Maxwell's "
            "equations in SI, potentials, statics): the wave equations for E and B in vacuum, charge "
            "conservation, Poynting's theorem, gauge invariance of the fields, Poisson's and Laplace's "
            "equations. `setup` lists them with the premises each needs. Each derivation is a set of routes "
            "found by general vector-calculus steps and checked step by step; the result is evaluated on "
            "exact solutions of its premises. A result that used a premise is CONDITIONAL on it and is never "
            "called an identity, a proof or unconditional; only gauge invariance needs no premise. "
            "Minerva never checks that a premise is true. Cartesian coordinates, fields depend on x, y, z, t. "
            "Also electrostatics with numbers the USER gives: `field` (potential and E of point charges or a "
            "density, two methods must agree), `multipole` (moments and a measured far-field error), "
            "`boundary_value` (Laplace/Poisson on a rectangle by a series, a numerical approximation shown "
            "only if a finite-difference solve agrees) and `check_solution` (does a candidate potential "
            "satisfy the equation and the face values). Not available: Fourier/Laplace transforms, "
            "retarded Green's functions, FEM or FDTD, general PDE solving.",
            ElectromagnetismArgs,
            run_electromagnetism,
        ),
        Tool(
            "variation",
            "Variational calculus for a functional S = integral of L(t, x, x', x'', ...) dt of one or "
            "several functions, with derivatives of any order up to four and fixed bounds. action=first "
            "derives the first variation with every integration by parts listed, the Euler-Lagrange "
            "equations (sum of (-1)^k d^k/dt^k of dL/dx^(k)), the complete boundary form, which "
            "boundary terms the declared conditions remove, and the natural boundary conditions; "
            "action=second gives the second variation; action=analyze reports the structure and "
            "suggests next steps. Fixing a value does not fix its derivative: undeclared conditions "
            "are never assumed and their boundary terms are kept. Every result is shown only if finite "
            "differences of the action itself agree (numerical evidence, not a proof). action=evaluate "
            "gives the value of the integral along explicit paths the USER plugs in (smooth, piecewise, "
            "parametric, singular at an end; two quadratures must agree). Finite-difference checks and "
            "stationary paths are run from the card's form, not by you; never choose an interval, an "
            "endpoint condition, a parameter value or a trial path. The functional is not remembered: "
            "resend it with every call.",
            VariationArgs,
            run_variation,
        ),
        Tool(
            "distribution",
            "Calculus with Dirac delta and Heaviside (step) functions: simplify a delta of a polynomial "
            "(scaling, translation, several simple roots, a continuous factor taking its value), integrate "
            "against deltas over given limits, or differentiate steps (d/dx of a step is a delta). Equality "
            "is as distributions, never pointwise. Each step cites a handbook identity with the conditions "
            "that were established; the result is shown only if independent test-function pairings agree. "
            "Declare the variable and every symbol in a delta or step real. Refuses (with a reason) repeated "
            "roots, unknown signs or zero scales, a delta on an integration limit without a convention the "
            "USER chose, products of distributions and derivatives of deltas. If the input uses \\delta(...) "
            "or \\theta(...) the card asks the user whether it is a Dirac delta or a step function and "
            "nothing is computed until they answer.",
            DistributionArgs,
            run_distribution,
        ),
        Tool(
            "solve_polynomial",
            "Solve a polynomial equation: factors it, says whether a formula in radicals exists "
            "(Galois criterion, Abel-Ruffini), gives exact roots where possible and verified numerical "
            "roots, and suggests handbook methods. Not for non-polynomial equations.",
            SolveArgs,
            run_solve,
        ),
        Tool(
            "analyze_lagrangian",
            "Given a Lagrangian and its generalised coordinates, derive the Euler-Lagrange equations, "
            "conjugate momenta and accelerations, and find verified constants of motion (cyclic "
            "coordinates, energy, rotations). States which symmetries were not searched for.",
            AnalyzeLagrangianArgs,
            run_lagrangian,
        ),
        Tool(
            "routh_reduce",
            "Routh reduction: remove cyclic coordinates the user names (for example t of a static metric, or "
            "an angle) by holding their conserved momenta fixed as symbols p_{c}. Returns the Routhian R, a "
            "Lagrangian for the remaining coordinates, what was held fixed, the velocities of the removed "
            "coordinates, and where it is valid; each momentum is verified conserved and R is checked "
            "against the motion of the original Lagrangian. Refuses a coordinate L depends on.",
            RouthReduceArgs,
            run_routh_reduce,
        ),
        Tool(
            "effective_potential",
            "The radial effective potential of geodesics as one verified result: for a metric given in explicit "
            "coordinates, the cyclic coordinates held fixed (verified conserved momenta p_{t}, p_{phi}), a plane "
            "the geodesic stays on (`theta = pi/2`, refused unless the geodesic equations are computed to keep it "
            "there) and the normalisation g(v, v) = kappa THE USER states (never choose it: -1 timelike, 0 null), "
            "it returns r_dot^2 + V_eff(r) = p_t^2 (the general form for a static, spherically symmetric metric), "
            "checked against the full geodesic equations, with where it is valid.",
            EffectivePotentialArgs,
            run_effective_potential,
        ),
        Tool(
            "time_derivative",
            "The TOTAL time derivative of a quantity along a motion: coordinates, velocities and time all "
            "change (chain rule; accelerations appear). Use it for d/dt of a momentum, an energy, an "
            "angular momentum or any candidate constant, never `differentiate` (that is a partial "
            "derivative and holds velocities fixed). With a Lagrangian it also evaluates the result on "
            "its equations of motion and says whether it is zero there.",
            TimeDerivativeArgs,
            run_time_derivative,
        ),
        Tool(
            "expand_motion",
            "Expand the equations of motion of a Lagrangian about an equilibrium the user gives "
            "(default: every coordinate 0): the accelerations as a series in the deviations, up to a chosen "
            "degree (1 = linearised), the linear matrix, and for up to two coordinates without damping the "
            "normal-mode frequencies. Every expansion is verified independently of SymPy; a point that is "
            "not an equilibrium is refused. Use this to approximate, not to solve; the result is local.",
            ExpandMotionArgs,
            run_expand_motion,
        ),
        Tool(
            "perturbation_solve",
            "Perturbation solution (Poincare-Lindstedt) of a one-degree-of-freedom oscillator whose "
            "acceleration depends on the position only: the frequency shift, the period series and the "
            "periodic solution as a series in a small parameter (a named parameter of L, or the amplitude). "
            "Verified by putting the truncated solution into the unexpanded equation of motion and checking "
            "that the residual falls at the claimed order. Optionally compares with the verified numerical "
            "solution for numbers the user gives. Not for damping, driving or several coordinates.",
            PerturbationArgs,
            run_perturbation,
        ),
        Tool(
            "find_conserved_quantities",
            "Find the conserved quantities of a Lagrangian or Hamiltonian system without being told where "
            "to look: searches a deterministic ladder of larger and larger families (polynomials in the "
            "velocities or momenta times powers of the coordinates, cos and sin of angles, powers of t), "
            "solves the conservation condition exactly in each, verifies every constant on the equations "
            "of motion, removes products of what is known, and reports which are functionally independent "
            "(with exact relations such as |A|^2 in terms of the energy and angular momentum). Use this "
            "for 'find the conserved quantities', 'is there a hidden symmetry', 'more constants of "
            "motion'. Reports exactly which families were searched and which were not; finding nothing "
            "means nothing within them, never that the list is complete. Not for square roots (Cartesian Kepler); more than 3 coordinates is refused (nothing is searched).",
            DiscoveryArgs,
            run_discovery,
        ),
        Tool(
            "search_invariants",
            "Look for constants of motion of a Lagrangian beyond cyclic coordinates, energy and rotations "
            "(hidden symmetries such as the Laplace-Runge-Lenz vector): solves exactly for combinations "
            "of functions of the coordinates times velocity monomials, and shows only those verified on "
            "the equations of motion. Needs the coordinates and which of them are angles. Reports the "
            "exact family searched; finding none proves nothing outside it. Not for time-dependent "
            "Lagrangians or ones with square roots.",
            InvariantArgs,
            run_invariants,
        ),
        Tool(
            "integrate_motion",
            "Solve the equations of motion of a Lagrangian numerically for given parameter values, initial "
            "conditions and time span, optionally sweeping one parameter over 2-6 values. Every run is "
            "verified (second method, time reversal, constants of motion) and shown only if it passes. "
            "The numbers come from the USER: ask. Choose them yourself only if the user explicitly told "
            "you to choose; then say which values you used.",
            MotionArgs,
            run_motion,
        ),
        Tool(
            "ode_analyze",
            "Read an ordinary differential equation or system and describe it: the unknowns, the "
            "independent variable, order, linearity, constant coefficients, autonomy, whether it can be "
            "solved for its highest derivative, the equation class (separable, linear, exact, Bernoulli, "
            "homogeneous, Euler-Cauchy, ...), whether conditions make it an initial-value or "
            "boundary-value problem, and a RANKED list of approaches that can be tried, each with what "
            "it needs and its limits. Call this first for any differential equation and use ITS method "
            "names and order; do not classify the equation or choose a method yourself. It solves "
            "nothing. detail=qualitative also gives, for an autonomous system of at most three states, "
            "its equilibria (each confirmed), the Jacobian, eigenvalues and a classification that is "
            "LOCAL and from the linearisation only (never say 'globally stable'; a zero real part or "
            "unknown parameters leave it undecided), and with a `window` a direction field. The "
            "parameter values and the window come from the USER: ask, never choose. Ask the user "
            "which variable is independent if the equation does not say.",
            OdeAnalyzeArgs,
            run_ode_analyze,
        ),
        Tool(
            "ode_solve_symbolic",
            "Solve an ordinary differential equation or system analytically. method=closed_form (default): "
            "a formula from SymPy, accepted only if the equation as the user wrote it holds when it is put "
            "in (derivatives taken numerically); conditions are applied afterwards and checked separately. "
            "method=series: a Taylor polynomial about the point of the initial values, which the user must "
            "give in full; local, with no radius of convergence claimed. method=perturbation: an expansion "
            "in a small parameter the USER names (never choose it); with an `equilibrium` it is the "
            "Poincare-Lindstedt method for periodic motion about it (y'' = a(y) only), without one a "
            "regular expansion that needs every initial value and may show terms that grow with time. "
            "Every result says what it is and where it can be trusted. A failure means nothing was "
            "found, never that no solution exists.",
            OdeSymbolicArgs,
            run_ode_symbolic,
        ),
        Tool(
            "ode_solve_numerical",
            "Solve an ordinary differential equation or system numerically. kind=ivp (default): an "
            "initial-value problem; higher orders become first-order systems and the integrator "
            "(explicit or stiff) is chosen from measured behaviour. kind=bvp: conditions at two points, "
            "the interval is between them. A result is shown only if independent checks pass (a different "
            "integrator or shooting, refinement, the equation's residual, boundary values, a verified "
            "conserved quantity). It is an approximation on the interval given; a boundary-value "
            "solution is one of possibly several. Every number (conditions, parameter values, the end "
            "of the interval for ivp) comes from the USER: ask. Choose them yourself only if the user "
            "explicitly told you to choose; then say which values you used.",
            OdeNumericArgs,
            run_ode_numeric,
        ),
        Tool(
            "dimensional_analysis",
            "Dimensional analysis from the quantities of a problem (each with a unit or kind) and optionally "
            "the unknown: finds the independent dimensionless groups (Buckingham Pi), says whether the "
            "unknown is fixed by dimensions alone, and if its units cannot be built from the knowns, "
            "which dimension is missing and which handbook constants would supply it. Ask the user for "
            "any unit you are unsure of; never guess groups yourself.",
            DimensionalArgs,
            run_dimensional,
        ),
        Tool(
            "check_units",
            "Check an equation for dimensional consistency given the unit of each symbol: reports whether "
            "all terms and both sides agree, and the dimension of the factor missing when they do not. To find "
            'the unit of a quantity ("what are the units of C_3?"), give its equation and put the name in '
            "`unknown`; its dimension is derived from the other symbols' units, never worked out in prose.",
            UnitsCheckArgs,
            run_units_check,
        ),
        Tool(
            "find_identities",
            "Find handbook identities that match parts of an expression, check their validity conditions against the declared assumptions, and apply them with verification.",
            IdentitiesArgs,
            run_identities,
        ),
        Tool(
            "tensor_canonicalize",
            "Canonical form of a tensor expression using declared index symmetries (symmetric, antisymmetric, riemann). Applies monoterm symmetries only.",
            TensorArgs,
            run_tensor,
        ),
    ]
}


TOOLS["load_tools"] = Tool(
    "load_tools",
    "Load tools from the groups described in the system prompt. The selected tools are available on the next step.",
    LoadToolsArgs,
    run_load_tools,
)


def schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in TOOLS.values()]


# Examples of the usual wrong shapes. An example is shown only if it validates against the very field
# that failed (`_shape_hint`): the same field name has different shapes in different tools (`quantities`
# is a list of objects for the unit tools and a list of names for `geometry`), and a hint that teaches a
# key the schema does not have makes the model repeat the same wrong call.
_SHAPE_EXAMPLES: dict[str, Any] = {
    "assumptions": {"x": ["positive"]},
    "quantities": [{"name": "F", "unit": "N"}],
    "matrices": [{"name": "A", "rows": 2}],
    "variables": ["x", "y"],
    "conditions": ["y(0) = 1", {"unknown": "y", "order": 0, "at": "0", "value": "1"}],
    # `statistical_mechanics`: a system is an object with a `kind`, then that kind's own keys
    "system": {
        "kind": "levels",
        "levels": [{"energy": "0"}, {"energy": "epsilon", "degeneracy": "2"}],
    },
}
_SHAPE_MAX_KEYS = 8


def _shape_of(schema: dict[str, Any], defs: dict[str, Any], depth: int = 0) -> str:
    """The shape a JSON schema asks for, in words, with the schema's own key names."""
    if "$ref" in schema:
        schema = defs.get(str(schema["$ref"]).rsplit("/", 1)[-1], {})
    if "anyOf" in schema:
        parts = [_shape_of(s, defs, depth) for s in schema["anyOf"] if s.get("type") != "null"]
        return " or ".join(dict.fromkeys(parts))
    if "enum" in schema:
        return "one of " + ", ".join(f'"{v}"' for v in schema["enum"])
    if "oneOf" in schema and isinstance(schema.get("discriminator"), dict):
        return _tagged_shape(schema, defs, depth)
    kind = schema.get("type")
    if kind == "array":
        item = _shape_of(schema.get("items", {}), defs, depth)
        if item.startswith("an object with"):
            item = "objects, each with" + item[len("an object with") :]
        return "a list of " + item
    if kind == "object":
        props = schema.get("properties")
        if props and depth < 2:
            required = [k for k in props if k in set(schema.get("required", []))]
            others = [k for k in props if k not in required]
            keys = []
            for key in (required + others)[:_SHAPE_MAX_KEYS]:
                tag = ", required" if key in required else ""
                keys.append(f"{key} ({_shape_of(props[key], defs, depth + 1)}{tag})")
            more = len(props) - len(keys)
            tail = f", and {more} more" if more > 0 else ""
            return "an object with the keys " + ", ".join(keys) + tail
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            return "an object mapping names to " + _shape_of(extra, defs, depth)
        return "an object"
    words = {
        "string": "text",
        "integer": "an integer",
        "number": "a number",
        "boolean": "true or false",
    }
    return words.get(str(kind), "a value")


def _tagged_shape(schema: dict[str, Any], defs: dict[str, Any], depth: int) -> str:
    """A union chosen by a tag (`kind`): each tag with the keys that member needs, so a model that sent the
    wrong tag, or keys of another member, can see what each one is made of."""
    disc = schema["discriminator"]
    tag = str(disc.get("propertyName", "kind"))
    members = []
    for name, ref in (disc.get("mapping") or {}).items():
        member = defs.get(str(ref).rsplit("/", 1)[-1], {})
        props = member.get("properties") or {}
        required = [k for k in props if k in set(member.get("required", [])) and k != tag]
        optional = [k for k in props if k not in required and k != tag]
        keys = ", ".join(
            [f"{k} ({_shape_of(props[k], defs, depth + 1)}, required)" for k in required]
            + [f"{k} ({_shape_of(props[k], defs, depth + 1)})" for k in optional[:3]]
        )
        members.append(f'"{name}": {keys or "no other keys"}')
    return f'an object whose "{tag}" is one of these, each with its own keys: ' + "; ".join(members)


def _model_of(candidates: list[Any], value: dict[str, Any]) -> type[BaseModel] | None:
    """The model a dict is meant to be: the only candidate, or the one whose `kind` default or const matches."""
    models = [c for c in candidates if isinstance(c, type) and issubclass(c, BaseModel)]
    if len(models) == 1:
        return models[0]
    for tp in models:
        info = tp.model_fields.get("kind")
        if info is not None and value.get("kind") == info.default:
            return tp
    return None


def _unknown_keys(
    candidates: list[Any], value: Any, path: str, found: list[tuple[str, list[str], list[str]]]
) -> None:
    """Keys the model sent that the schema does not have, with the keys it does have (names from the
    schema; the unknown ones are the model's own and are shown back to it only)."""
    if isinstance(value, list):
        item_types = [
            a for c in candidates if get_origin(c) in (list, tuple) for a in get_args(c)[:1]
        ]
        for item in value[:3]:
            _unknown_keys(
                [t for it in item_types for t in _candidates(it)], item, path + "[]", found
            )
        return
    if not isinstance(value, dict):
        return
    tp = _model_of(candidates, value)
    if tp is None:
        return
    valid = [k for k in tp.model_fields if k != "kind"]
    extra = [str(k) for k in value if k not in tp.model_fields and k != "kind"]
    if extra:
        found.append((path or "(top level)", extra[:6], valid[:10]))
    for key, sub in value.items():
        info = tp.model_fields.get(str(key))
        if info is not None:
            _unknown_keys(
                _candidates(info.annotation), sub, f"{path}.{key}" if path else key, found
            )


def _unknown_key_note(model: type[BaseModel], arguments: dict[str, Any]) -> str:
    found: list[tuple[str, list[str], list[str]]] = []
    _unknown_keys([model], arguments, "", found)
    return "".join(
        f" Unknown key{'s' if len(extra) > 1 else ''} in {where}: {', '.join(f'`{k}`' for k in extra)}"
        f" (ignored; the keys there are {', '.join(f'`{k}`' for k in valid)})."
        for where, extra, valid in found[:2]
    )


def _ignored_line(model: type[BaseModel], arguments: dict[str, Any]) -> str | None:
    """The keys of a valid call that the tool does not have (names only): validation drops them, so the result is
    for the call without them, and the model must not speak as if they had counted."""
    found: list[tuple[str, list[str], list[str]]] = []
    _unknown_keys([model], arguments, "", found)
    names = dict.fromkeys(k[:40] for _, extra, _ in found for k in extra)
    if not names:
        return None
    shown = ", ".join(f"`{n}`" for n in list(names)[:8])
    return (
        f"ignored arguments: {shown} (this tool has no such argument; the result does not take "
        f"{'it' if len(names) == 1 else 'them'} into account, so do not say it does)"
    )


def _focused_hint(model: type[BaseModel], field: str, value: Any) -> str | None:
    """For a tagged union whose tag the model got right: only that member's keys, not every member's."""
    if not isinstance(value, dict):
        return None
    schema = model.model_json_schema()
    prop = schema.get("properties", {}).get(field) or {}
    disc = prop.get("discriminator")
    if "oneOf" not in prop or not isinstance(disc, dict):
        return None
    tag = str(disc.get("propertyName", "kind"))
    ref = (disc.get("mapping") or {}).get(str(value.get(tag)))
    if ref is None:
        return None
    member = schema.get("$defs", {}).get(str(ref).rsplit("/", 1)[-1], {})
    props = {k: v for k, v in (member.get("properties") or {}).items() if k != tag}
    keys = ", ".join(
        f"{k} ({_shape_of(v, schema.get('$defs', {}), 1)}{', required' if k in member.get('required', []) else ''})"
        for k, v in props.items()
    )
    return f'an object with "{tag}": "{value[tag]}" and the keys {keys}'


def _shape_hint(model: type[BaseModel], field: str) -> str | None:
    """What `field` of `model` must look like, from the schema itself, plus an example that validates."""
    info = model.model_fields.get(field)
    if info is None:
        return None
    schema = model.model_json_schema()
    prop = schema.get("properties", {}).get(field)
    if prop is None:
        return None
    structured = '"$ref"' in json.dumps(prop) or '"properties"' in json.dumps(prop)
    example = _SHAPE_EXAMPLES.get(field)
    if example is not None and info.annotation is not None:
        try:
            TypeAdapter(info.annotation).validate_python(example)
        except ValidationError:
            example = None
    if example is None and not structured:
        return None
    described = _shape_of(prop, schema.get("$defs", {}))
    if example is None and described in ("a value", "an object"):
        return None  # nothing the model could act on
    return f"{described}, e.g. {json.dumps(example)}" if example is not None else described


def _coerce_numbers(model: type[BaseModel], arguments: dict[str, Any]) -> dict[str, Any]:
    """A number where the schema wants text (`point: 0`) is the same thing written differently."""
    fields = model.model_fields
    out = dict(arguments)
    for key, value in arguments.items():
        field_info = fields.get(key)
        if (
            field_info is not None
            and isinstance(value, int | float)
            and not isinstance(value, bool)
            and field_info.annotation in (str, str | None)
        ):
            out[key] = str(value)
    return out


_REASON_CODE = re.compile(r"[a-z][a-z_]{0,39}")
_UNION_NOISE = ("function-after", "function-before", "function-wrap", "json-or-python")


def _candidates(annotation: Any) -> list[Any]:
    """The concrete types an annotation allows (the members of a union, without `None`)."""
    if get_origin(annotation) in (Union, UnionType):
        return [a for a in get_args(annotation) if a is not type(None)]
    return [annotation]


def _step(candidates: list[Any], segment: Any) -> tuple[str | None, list[Any]] | None:
    """Follow one segment of a validation error's location through the argument model.

    Returns `(text to log or None, the types at the next level)`, or `None` when the segment cannot be
    placed in the schema. Only names of the model's own fields are ever logged: an index or a
    dictionary key (which can be a symbol the user chose) becomes `*`."""
    for tp in candidates:
        origin = get_origin(tp)
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            if isinstance(segment, str) and segment in tp.model_fields:
                return segment, _candidates(tp.model_fields[segment].annotation)
        elif origin in (list, set, frozenset, tuple):
            if isinstance(segment, int):
                inner = get_args(tp)
                return "*", _candidates(inner[0]) if inner else []
        elif origin is dict:
            inner = get_args(tp)
            return "*", _candidates(inner[1]) if len(inner) > 1 else []
    # a union member's own name (`OdeCondition`, `str`) or a validator wrapper is not a path segment
    names = {getattr(tp, "__name__", None) for tp in candidates}
    if isinstance(segment, str) and (segment in names or segment.startswith(_UNION_NOISE)):
        return None, candidates
    return None


def _safe_path(model: type[BaseModel], loc: tuple[Any, ...]) -> str:
    """`loc` as a schema path that cannot hold user data, cut with `*` where it cannot be placed."""
    parts: list[str] = []
    candidates: list[Any] = [model]
    for segment in loc:
        step = _step(candidates, segment)
        if step is None:
            parts.append("*")
            break
        label, candidates = step
        if label is not None:
            parts.append(label)
    return ".".join(parts) or "*"


def _validation_fields(
    exc: ValidationError, model: type[BaseModel]
) -> tuple[str | None, tuple[str, ...]]:
    """A fixed reason code and the schema paths of the failed fields, for the log."""
    code: str | None = None
    paths: list[str] = []
    for err in exc.errors():
        path = _safe_path(model, tuple(err["loc"]))
        if path not in paths:
            paths.append(path)
        kind = str(err.get("type", ""))
        if code is None and _REASON_CODE.fullmatch(kind):
            code = kind
    return code, tuple(paths[:6])


# Fixed advice appended when a field of a tool fails validation, for mistakes the benchmark showed repeating.
# Text only: nothing is rewritten, and no value of the call is quoted.
_FIELD_HINTS: dict[tuple[str, str], str] = {
    ("NumericArgs", "action"): (
        ' For the numerical value of a single expression, send action="evaluate" with latex. '
        'For a root, send action="root" with the unknown and the supplied bracket.'
    ),
    ("StatMechArgs", "quantities"): (
        " Heat capacity, pressure and other derivatives are not quantities: put them in `partials`, for "
        'example heat capacity is {"of": "U", "variable": "T", "held_fixed": [], "label": "C"}.'
    ),
}


def _validation_message(
    exc: ValidationError, model: type[BaseModel], arguments: dict[str, Any] | None = None
) -> str:
    """Every distinct problem (up to three) with the fix for the usual wrong shapes.

    A list of four conditions that all lack the same key is one problem, not four, and the error of
    the branch of a union (`OdeCondition | str`) that the value never tried to be is noise."""
    problems: dict[tuple[str, str], list[Any]] = {}
    for err in exc.errors():
        loc = [p for p in err["loc"] if p not in ("OdeCondition", "str")]
        given = err.get("input")
        union_noise = (err["loc"][-1:] == ("str",) and isinstance(given, dict)) or (
            "OdeCondition" in err["loc"] and not isinstance(given, dict)
        )
        if union_noise:
            continue
        where = ".".join("*" if isinstance(p, int) else str(p) for p in loc)
        entry = problems.setdefault((where, err["msg"]), [err, 0])
        entry[1] += 1
    shown = list(problems.items())[:3]
    parts: list[str] = []
    hints: list[str] = []
    for (where, msg), (err, count) in shown:
        first = ".".join(str(p) for p in err["loc"] if p not in ("OdeCondition", "str"))
        label = first if count == 1 else f"{where} ({count} items, e.g. {first})"
        parts.append(f"{label}: {msg}")
        top = str(err["loc"][0]) if err["loc"] else None
        hint = (
            _focused_hint(model, top, (arguments or {}).get(top)) if top and arguments else None
        ) or (_shape_hint(model, top) if top else None)
        if hint and hint not in hints:
            hints.append(hint)
    more = len(problems) - len(shown)
    text = "; ".join(parts) + (f"; and {more} more" if more > 0 else "")
    refused = any(err["type"] == "value_error" and not err["loc"] for _, (err, _) in shown)
    # a tool that refuses its own unknown arguments by name has said it: they are not "ignored"
    named = refused and ARGUMENT_REFUSED in text
    unknown = _unknown_key_note(model, arguments) if arguments and not named else ""
    advice = "".join(
        dict.fromkeys(
            _FIELD_HINTS.get((model.__name__, str(err["loc"][0])), "")
            for _, (err, _) in shown
            if err["loc"]
        )
    )
    if model is DifferentiateArgs and any(
        err["type"] == "too_long" and err["loc"] == ("variables",) for _, (err, _) in shown
    ):
        advice += (
            " This list requests a single mixed partial. For a gradient, request each component"
            " separately. For backpropagation through specified network layers, load ml_models"
            " and use neural_network with action forward_backward. Preserve the supplied inputs."
        )
    if model is CheckIdentityArgs and any(
        err["type"] == "string_too_long" for _, (err, _) in shown
    ):
        advice += " " + TOO_LONG_HINT
    return (
        f"invalid arguments ({text})"
        + "".join(f" It must be {hint}." for hint in hints)
        + unknown
        + advice
    )


CARD_MESSAGE_MAX = 300


def _card_message(full: str) -> str:
    """The user-facing part of a validation message: what was wrong, without the schema hints for the model."""
    head = full.split(" It must be ", 1)[0]
    return head if len(head) <= CARD_MESSAGE_MAX else head[: CARD_MESSAGE_MAX - 1] + "…"


# After a calculation that ran out of time or memory. The same call would run out again, and the
# model used to spend the rest of the turn on calls that answered a different question.
RESOURCE_LIMIT_HINT = (
    "hint: this calculation is too large for the limit; the same call will fail again, so do not "
    "repeat it. Only make another call if it is a smaller version of what the user asked for. "
    "Otherwise stop calling tools and tell the user that it could not be computed within the limit."
)
RESOURCE_LIMIT_HINTS = {
    "expand_motion": (
        "hint: this expansion is too large for the limit; the same call will fail again, so do not "
        "repeat it. If `order` was above 1 and the user asked for small oscillations or a "
        "linearisation, `order: 1` is the smaller call. Otherwise stop calling tools and tell the "
        "user that the expansion could not be computed within the limit. Do not replace it with "
        "an expansion in one variable unless that is what the user asked for."
    ),
}


_SUM_OVER_SET = re.compile(r"\\(?:sum|prod)_\{?\s*[A-Za-z][A-Za-z_0-9]*\s*\}?(?![\w^=\\])")
_ORDER_RELATION = re.compile(r"\\(?:leq?|geq?|neq|ne)(?![A-Za-z])|(?<![<>])(?:<=|>=|<|>)(?![=>])")
_IFF_RELATION = re.compile(r"\\iff(?![A-Za-z])")


def _inequality_followup(arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Suggest a matching inequality-tool call after the identity checker refuses an inequality.

    This does not run or rewrite the call. A single order relation or one `\\iff` between two single
    inequalities is supported; chains and equivalences over finite domains are left without a suggestion.
    The complete input and every destination-compatible domain/assumption are copied and schema-validated.
    """
    if set(arguments) - {"latex", "format", "domain", "assumptions", "finite_domains"}:
        return None
    if arguments.get("format", "latex") != "latex":
        return None
    latex = arguments.get("latex")
    if not isinstance(latex, str) or not latex.strip():
        return None
    # Treat a single equivalence as two clauses, each containing exactly one order relation. Never split the
    # user's input in the suggestion: the engine's equivalence check needs both inequalities together.
    equivalences = list(_IFF_RELATION.finditer(latex))
    if equivalences:
        if len(equivalences) != 1:
            return None
        halves = [latex[: equivalences[0].start()], latex[equivalences[0].end() :]]
        if any(len(_ORDER_RELATION.findall(part)) != 1 for part in halves):
            return None
    elif len(_ORDER_RELATION.findall(latex)) != 1:
        return None

    suggested = {key: value for key, value in arguments.items() if key != "format"}
    # Do not silently drop an argument. `format=latex` is the identity tool's default, and the inequality tool
    # reads the same LaTeX field; every other argument must exist in the destination schema unchanged.
    try:
        TOOLS["check_inequality"].args_model.model_validate(suggested)
    except ValidationError:
        return None
    if equivalences and suggested.get("finite_domains"):
        return None  # the engine does not check equivalences over finite_domains
    return {"tool": "check_inequality", "arguments": suggested}


# `\\frac{d}{dx}`, `\\frac{d f}{d x}`, `\\frac{\\partial}{\\partial x}`: an equation with a derivative operator in it.
_LEIBNIZ_OPERATOR = re.compile(
    r"\\[dt]?frac\s*\{\s*(?:\\mathrm\{d\}|\\partial|d)[^{}]*\}\s*\{\s*(?:\\mathrm\{d\}|\\partial|d)"
)
# Tools whose `latex` is one expression: an equation `E = ...` sent there is the model's slip, never rewritten.
_EXPRESSION_ONLY_TOOLS = frozenset({"differentiate", "integrate", "series", "simplify"})
# A bare name on the left of `=`: a letter or a Greek command, with an optional simple subscript.
_BARE_NAME = re.compile(r"(?:[A-Za-z]|\\[A-Za-z]+)(?:_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9]))?")


def _relation_hints(name: str, arguments: dict[str, Any], output: ToolOutput) -> list[str]:
    """What to send instead when a tool that reads one expression was given an equation, or a notation it does not
    read. Text for the model only; nothing is reinterpreted and nothing is run."""
    hints: list[str] = []
    latex = arguments.get("latex")
    equation = isinstance(latex, str) and split_equation(latex) is not None
    if name == "expectation" and output.status == "parse_error" and equation:
        hints.append(
            "hint: expectation takes ONE expression (its `expand` action expands E, Var and Cov in it), not an "
            "equation `left = right`, and it has no check action. To compare the two sides of a statement, call "
            "expectation on each side separately and compare the results; do not say the statement was checked."
        )
    if name == "sums" and output.status == "parse_error":
        action = arguments.get("action") or "expand"
        if equation:
            hints.append(
                f"hint: sums took action `{action}`, which reads ONE expression with a sum or product, not an "
                "equation `left = right`. Send each side as its own call."
            )
        elif isinstance(latex, str) and _SUM_OVER_SET.search(latex):
            hints.append(
                f"hint: sums took action `{action}`. A sum or product needs bounds `\\sum_{{i=1}}^{{n}}` with the "
                "index and its first value; a sum over a set or a sample space (`\\sum_{x}`) is not read."
            )
    if (
        name == "check_identity"
        and output.status in ("parse_error", "unsupported")
        and isinstance(latex, str)
    ):
        suggestion = _inequality_followup(arguments)
        if suggestion is not None and _ORDER_RELATION.search(latex):
            hints.append(
                "next-call suggestion (not run): if checking the same claim, call exactly this tool with these "
                "arguments; it preserves the full statement and stated constraints: "
                + json.dumps(suggestion, ensure_ascii=False, sort_keys=True)
            )
        elif _IFF_RELATION.search(latex) and _ORDER_RELATION.search(latex):
            hints.append(
                "hint: this is one equivalence between inequality statements. `check_inequality` can check that "
                "whole `\\iff` statement only when each side has one inequality and the domain is stated; do not "
                "split it, drop a side, or use it for an equivalence with `finite_domains`."
            )
        if re.search(r"\\prod(?![a-zA-Z])", latex) and "\\mid" in latex:
            hints.append(
                "hint: check_identity reads neither a conditional probability (`\\mid`) nor a product over an "
                "index (`\\prod`); a finite product or sum is the `sums` tool (one expression, bounds written as "
                "`\\prod_{i=1}^{n}`)."
            )
        elif re.search(r"\\(?:prod|sum)(?![a-zA-Z])", latex):
            hints.append(
                "hint: check_identity checks an equation with `\\sum` or `\\prod` only with bounds written as "
                "`\\sum_{i=1}^{N}` (a sum over a set or sample space is not read), a declared integer positive "
                "upper bound, no primed indices and no applied functions `q(x_i)` (write the terms out)."
            )
        elif re.search(r"\\mid(?![a-zA-Z])", latex):
            hints.append(
                "hint: `\\mid` (a conditional probability, a divisibility sign) is not read by check_identity; "
                "Minerva has no probability-of-events notation."
            )
        if output.status == "unsupported" and _LEIBNIZ_OPERATOR.search(latex):
            hints.append(
                "hint: to check a claimed derivative, call `differentiate` on the function itself (its result is "
                "verified); then, if a comparison is still needed, call check_identity on `<that result> = <the "
                "claimed derivative>` with no derivative notation. Do not state the derivative as checked before "
                "a tool result shows it."
            )
    if name in _EXPRESSION_ONLY_TOOLS and output.status == "parse_error" and isinstance(latex, str):
        parts = split_equation(latex)
        if parts is not None and _BARE_NAME.fullmatch(parts[0].strip()):
            hints.append(
                f"hint: {name} takes ONE expression, not an equation `name = ...`: send only the right side "
                "(the name on the left, a reserved one such as E included, is then not part of the input)."
            )
    return hints


def _add_hints(name: str, arguments: dict[str, Any], output: ToolOutput) -> None:
    """Fixed advice for the model on failures it keeps repeating. It only ever adds text for the
    model; the card and the input are unchanged, and nothing is reinterpreted."""
    text = " ".join(text for _, text in _argument_texts(arguments))
    hints: list[str] = []
    if output.status == "parse_error" and "reserved" in output.for_model:
        hints.append(
            "hint: in text syntax E, I, pi and oo are reserved names. Lowercase e is Euler's "
            "number in both syntaxes. If a name denotes a user-defined "
            "quantity, use a distinct name consistently in the expression and declarations: `En` or "
            "`Ik` are single names in text syntax. (In LaTeX a bare E or I is an ordinary symbol and "
            "plain `En` or `Ik` is a product of letters; use `E_{n}` or `I_{k}` with assumption keys "
            "`E_n` or `I_k`.)"
        )
    if name == "differentiate" and output.status == "parse_error" and "\\int" in text:
        hints.append(
            "hint: `differentiate` does not read an integral. To differentiate a definite integral of an "
            "explicit integrand with respect to a parameter, call `integrate` with the integrand, both "
            "bounds and `parameter` (Leibniz rule); an integral over an unknown function is a "
            "functional, and `variation` gives its Euler-Lagrange equation. Do not carry out the "
            "differentiation yourself."
        )
    if name == "integrate" and str(arguments.get("variable", "")).strip() in ("\\pi", "pi", "\\Pi"):
        hints.append(
            "hint: `\\pi` is the constant 3.14159..., never a variable of integration. Name the variable "
            "with another letter (for a probability, `p`) in `variable` and in the integrand, and say so to the user."
        )
    if name == "tensor_canonicalize" and output.status == "parse_error":
        hints.append(
            "hint: write each index as a call, with - for a lower index. Preserve the user's "
            "index positions: S_{ab} A^{ab} is S(-a,-b)*A(a,b), while S^{ab} A_{ab} "
            "is S(a,b)*A(-a,-b). LaTeX subscripts are not read."
        )
    if (
        name == "integrate"
        and output.status in ("unsupported", "not_verified")
        and "a base that contains a parameter has zeros" in output.for_model
    ):
        hints.append(
            "hint: a bound the USER stated on the parameter decides this (they wrote 0 < r < 1): send it as "
            '`assumptions`: {"r": [">0", "<1"]}. Never invent one; ask when they gave none.'
        )
    if (
        name == "integrate"
        and output.status in ("unsupported", "conditions_not_satisfied", "not_verified")
        and arguments.get("lower") is not None
        and arguments.get("upper") is not None
    ):
        hints.append(
            "hint: if this integrand depends on a parameter (besides the integration variable) and "
            "is a product of rational functions, powers and exponentials, `creative_telescoping` "
            "may derive a verified differential equation for the integral."
        )
    hints += _relation_hints(name, arguments, output)
    if (reading := phi_hint(name, arguments)) is not None:
        hints.append(reading)
    if output.status == "resource_limit":
        hints.append(RESOURCE_LIMIT_HINTS.get(name, RESOURCE_LIMIT_HINT))
    if hints:
        output.for_model += "\n" + "\n".join(hints)


# Tools whose engine treats every symbol as a commuting number: on a declared matrix they would give a
# plausible but wrong answer, which the loop would then mark as verified.
SCALAR_TOOLS = frozenset(
    {
        "simplify",
        "stochastic_process",
        "spacetime_kinematics",
        "poisson_counts",
        "free_field_kernel",
        "differentiate",
        "time_derivative",
        "series",
        "integrate",
        "isolate_variable",
        "solve_polynomial",
        "find_identities",
        # decides whether one stated equation holds by sampling commuting numbers: on `(A+B)^2 = A^2 + 2AB + B^2`
        # with A and B matrices it "proved" a false identity and the loop marked it verified (A-009)
        "check_identity",
        # an inequality on a stated domain: sampling commuting numbers decides nothing for a declared matrix
        "check_inequality",
        # one equation compared with another by exact solution sets: a declared matrix has no solution set here
        "check_equation_step",
        "distribution",
        "ode_analyze",
        "ode_solve_symbolic",
        "ode_solve_numerical",
        "variation",
        "creative_telescoping",
        "approximation",
        # evaluates its `latex` with every symbol replaced by a number: a declared matrix would be read as one
        "evaluate_numeric",
        # samples parameters as commuting numbers to check the candidate limit against the original expression
        "limit",
        # the defining integral of the function, evaluated numerically: a declared matrix would be read as a number
        "integral_transform",
        # coefficients sampled as commuting numbers; a declared matrix would be read as a number
        "green_function",
        # coefficients, sizes and data sampled as commuting numbers; a declared matrix would be read as a number
        "pde",
        # samples parameters as commuting numbers to check the closed form against the iterated recurrence
        "solve_recurrence",
        # solves and substitutes commuting unknowns: a declared matrix would be read as a number
        "solve_conditions",
    }
)
_EXPRESSION_FIELDS = MATH_FIELDS

# Additional strict text fields in the field tools. They get matrix checking but do not use
# the general LaTeX transport/hint pipeline.
_FIELD_EXPRESSIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "green_function": (("a2", "a1", "a0", "lower", "upper"), ()),
    "pde": (
        (
            "diffusivity",
            "wave_speed",
            "length",
            "height",
            "radius",
            "initial",
            "initial_velocity",
            "boundary_data",
            "speed",
            "rate",
            "forcing",
        ),
        (),
    ),
    "perturbation_series": ((), ("proposed", "frequencies")),
    "stochastic_process": (
        ("drift_linear", "drift_offset", "drift", "diffusion", "initial_value"),
        ("sample_times", "source_weights"),
    ),
    "free_field_kernel": (("mass", "gauge_parameter"), ("momentum",)),
    "solve_conditions": ((), ("side_conditions",)),
    "field_quantization": (
        ("kinetic", "mass_squared", "gradient_coefficient", "hbar"),
        ("momentum",),
    ),
}


# These tools embed text-syntax scalars alongside frame, event and worldline labels. A wildcard
# visits values of a named mapping or list, never the keys or unrelated strings in the payload.
_SCALAR_TEXT_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "spacetime_kinematics": (
        ("boost_velocity",),
        ("light_speed",),
        ("events", "*", "t"),
        ("events", "*", "x"),
        ("worldlines", "*", "before_velocity"),
        ("worldlines", "*", "after_velocity"),
    ),
    "poisson_counts": (("terms", "*", "rate"),),
}


def _scalar_text_leaves(value: object, path: tuple[str, ...]) -> Iterator[str]:
    if not path:
        if isinstance(value, str):
            yield value
        return
    head, *tail = path
    if head == "*":
        if isinstance(value, dict):
            for item in value.values():
                yield from _scalar_text_leaves(item, tuple(tail))
        elif isinstance(value, list):
            for item in value:
                yield from _scalar_text_leaves(item, tuple(tail))
    elif isinstance(value, dict):
        yield from _scalar_text_leaves(value.get(head), tuple(tail))


def _text_names(text: str) -> Iterator[str]:
    # Work on tokens before evaluating anything, so A-A cannot hide a declared matrix. Python's
    # identifier normalization matches the AST which the strict text parser reads.
    with contextlib.suppress(tokenize.TokenError, IndentationError, SyntaxError):
        for token in tokenize.generate_tokens(StringIO(text.strip()).readline):
            if token.type == tokenize.NAME:
                yield normalize_unicode("NFKC", token.string)


def _declared_text_names(
    paths: tuple[tuple[str, ...], ...], payload: BaseModel, ctx: ToolContext
) -> list[str]:
    data = payload.model_dump()
    tokens = {
        token
        for path in paths
        for value in _scalar_text_leaves(data, path)
        for token in _text_names(value)
    }
    hit = []
    for name in ctx.matrices:
        normalized = normalize_unicode("NFKC", name)
        prefix = normalized + "_"
        if normalized in tokens or any(
            token.startswith(prefix)
            and (name not in ctx.vector_names or token[len(prefix) :] not in COMPONENT_SUBSCRIPTS)
            for token in tokens
        ):
            hit.append(name)
    return sorted(hit)


# Every other tool, and why a declared matrix cannot make it show a wrong result as verified. A new tool must be in exactly one
# of `SCALAR_TOOLS`, `NONCOMMUTATIVE_AWARE_TOOLS`, `MATRIX_ONLY_TOOLS` or here, with a reason
# (`test_tool_matrix_classes.py`): the holes of A-009 were tools nobody had asked the question of.
MATRIX_SAFE: dict[str, str] = {
    "quantum_perturbation": "matrices are typed text entries of the tool's own grammar with declared positive scalars, never a conversation's matrix names; every result is compared with a numerical solution of the full problem",
    "hamiltonian_mechanics": "coordinates, momenta and parameters are declared scalar symbols of one Hamiltonian system, differentiated and sampled as commuting numbers by design; a conversation's declared matrix named like a coordinate is not read as one",
    "markov_chain": "typed state names and a finite grid of exact numbers or declared-parameter formulas read by the engine; a declared matrix name cannot enter it",
    "convert_units": "a unit conversion of plain numbers; a conversation's matrix names are not read",
    "four_vectors": "components are exact numbers or declared mass symbols of the tool's own grammar; no conversation matrix is read",
    "check_formula": "the formula is a scalar relation whose symbols the call gives units to; a declared matrix would be refused by its dimensional check",
    "quantum_operators": "operators are atoms of the tool's own closed notation (a conversation's matrix named x or a is not read as one) and scalars are declared by the call as positive symbols; nothing is sampled as a commuting number",
    "dirac_algebra": "gamma-matrix words, momenta and scalars are atoms of the tool's own closed notation (a conversation's matrix names are not read) and every convention is typed by the user; nothing is sampled as a commuting symbol",
    "wkb": "a scalar potential in one coordinate with declared positive parameters; a declared matrix name is refused by the strict reader and nothing is sampled as a commuting matrix",
    "lda_collapsed": "finite token ID rows and rational concentration vectors are typed counts and priors, without scalar expressions or matrix algebra",
    "classic_problem": "serves the stored text of a problem from the collection and computes nothing, so a declared matrix cannot make it show a wrong result as verified",
    "matrix_calculus": "the matrix tool itself: matrices are noncommutative symbols there",
    "vector_calculus": "typed vector fields; refuses what it cannot type",
    "check_units": "compares dimensions only; it makes no claim that two sides are equal",
    "dimensional_analysis": "dimensions of the declared quantities only",
    "expectation": "random variables the caller declares; a matrix is not one and undeclared symbols are refused",
    "statistical_model": "families and parameters typed by their own schema",
    "spin_multiplets": "spins and weights are read as exact half-integers from a closed grammar; no name in the call is a matrix",
    "finite_probability": "probabilities are exact numbers and events are arithmetic on sampled outcome values; a declared matrix name has no value to take",
    "lie_algebra": "irreps are named by dimension, Dynkin labels or spin in the tool's own closed grammar; the engine refuses any other text, so a declared matrix or vector name is never treated as an irrep",
    "group_theory": "finite groups of order at most 720 given by name or permutation generators: the engine reads a closed list of notations and refuses any other symbol, so a declared matrix or vector name is refused, never treated as a group",
    "galois_group": "a polynomial in one variable with rational coefficients only: the engine refuses any other symbol, so a declared matrix or vector name is refused, never treated as a number",
    "minimal_polynomial": "numbers only: the engine refuses every free symbol (`not an exact algebraic number`), so a declared matrix or vector name is refused, never treated as a number",
    "complex_plane": "every symbol other than the variable must have a number (the engine refuses others as `not_numeric`) and `run_complex_plane` refuses a declared matrix or vector by name, so a matrix is never sampled as a number",
    "plot": "every symbol other than the plotted variable must have a number (the engine refuses others as `not_numeric`) and `run_plot` refuses a declared matrix or vector by name, so a matrix is never sampled as a number; a family is typed by its own schema",
    "hypothesis_test": "bounded numeric observations, counts and sampling premises; no expression input",
    "random_variable_transform": "own typed schema with numeric constants only; the engine refuses any free symbol",
    "logistic_regression": "explicit scalar entries in a finite numeric design, with separate coefficient names",
    "optimisation": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "information_theory": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "bayesian_computation": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "time_series": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "causal_inference": "graph nodes and table labels are names, not matrix symbols; every entry is an exact number",
    "ranking": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "classifier": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "tree_ensemble": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "neural_network": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "transformer": "explicit exact numbers and named conventions only; a symbol where a number is expected is refused as a parse error",
    "linear_algebra": "explicit matrices of exact numbers; a name is refused as a parse error, so a declared matrix is never sampled",
    "linear_gaussian": "takes grids of exact numbers and rejects symbolic entries",
    "multivariate_normal": "a Normal of two to four components typed by its own schema: the entries of the mean and covariance are scalars of a distribution, and the engine refuses an asymmetric or non positive definite covariance",
    "gaussian_functional": "uses an explicit finite rational kernel, independent of chat declarations",
    "nuclear_forces": "operators in sigma, tau and the call's own declared vectors and scalars, a partial-wave name, or no formula at all; a conversation's matrix names are not read",
    "feynman_diagrams": "field and coupling names are declared symbols of its own closed term grammar, independent of chat declarations",
    "statistical_mechanics": "systems typed by their own schema; refuses what it cannot build",
    "geometry": "explicit coordinates and metric components; the quantities are numbers or functions of them",
    "curve_motion": "coordinates, a metric and a potential typed by its own schema; every symbol needs a number in a numeric action (the engine refuses `value_missing`), so a matrix is never sampled as a number",
    "effective_potential": "explicit coordinates and metric components, as `geometry`; refuses a declared function",
    "electromagnetism": "its own typed charges, fields and premises",
    "tensor_canonicalize": "abstract-index tensors by index structure only, never by sampled values",
    "search_handbook": "retrieval; no mathematics is evaluated",
    "get_entry": "retrieval; no mathematics is evaluated",
    "load_tools": "widens the toolset; evaluates nothing",
}


# The fields that hold the system a quantity lives in, not the quantity itself. A Lagrangian in a vector's
# coordinates and components (`r`, `theta`) is the ordinary case, and the Lagrangian tools already answer it
# (`MATRIX_ONLY_TOOLS`); `time_derivative` refused the same Lagrangian for an expression without `r` in it.
_SYSTEM_FIELDS = frozenset({"lagrangian", "hamiltonian"})


def _argument_texts(arguments: dict[str, Any]) -> list[tuple[str, str]]:
    """(field, text) for the strings in a call that hold mathematics: expression fields, and for a
    differential equation its equations and written conditions."""
    texts = [(f, arguments[f]) for f in _EXPRESSION_FIELDS if isinstance(arguments.get(f), str)]
    for field_name in ("equations", "conditions"):
        value = arguments.get(field_name)
        if isinstance(value, list):
            texts.extend((field_name, item) for item in value if isinstance(item, str))
    paths = arguments.get("paths")
    for path in paths if isinstance(paths, list) else ():  # `check_trajectory`: q(t) and p(t)
        for held in (path.get("q"), path.get("p")) if isinstance(path, dict) else ():
            if isinstance(held, dict):
                texts.extend(("paths", item) for item in held.values() if isinstance(item, str))
    return texts


# Tools that can work with noncommuting symbols, but only if the call declares them `noncommutative` in its
# assumptions (substitute, rewrite_part: polynomial expressions, exact). A matrix a conversation declared in words
# or through `matrix_calculus` is not that declaration: without it these tools read A and B as commuting numbers,
# expanded `(A+B)^2` to `A^2 + 2AB + B^2` and called it checked at 20/20 points (A-009).
NONCOMMUTATIVE_AWARE_TOOLS = frozenset({"substitute", "rewrite_part"})

# Tools that treat symbols as commuting numbers but are also used with a vector's coordinates and components
# (`r`, `r_i`): only a declared matrix makes them wrong. `sums` expanded `sum (A_i + B_i)^2` to
# `2 sum A_i B_i + sum A_i^2 + sum B_i^2` and called it agreed on explicit instances; the Lagrangian tools
# solved `A x'' + B x = 0` for `x'' = -B x / A` with a matrix `A` (A-009).
MATRIX_ONLY_TOOLS = frozenset(
    {
        "sums",
        "field_quantization",
        "analyze_lagrangian",
        "routh_reduce",
        "expand_motion",
        "perturbation_solve",
        "perturbation_series",
        "check_trajectory",
        "find_conserved_quantities",
        "search_invariants",
        "integrate_motion",
    }
)


def _declared_noncommutative(arguments: dict[str, Any]) -> set[str]:
    declared = arguments.get("assumptions")
    if not isinstance(declared, dict):
        return set()
    return {
        str(n)
        for n, items in declared.items()
        if isinstance(items, list) and "noncommutative" in items
    }


def _matrix_refusal(
    name: str, arguments: dict[str, Any], args: BaseModel, ctx: ToolContext
) -> ToolOutput | None:
    aware = name in NONCOMMUTATIVE_AWARE_TOOLS
    matrix_only = name in MATRIX_ONLY_TOOLS
    if not (name in SCALAR_TOOLS or aware or matrix_only) or not ctx.matrices:
        return None
    if paths := _SCALAR_TEXT_PATHS.get(name):
        hit = _declared_text_names(paths, args, ctx)
    else:
        texts = _argument_texts(arguments)
        fields, lists = _FIELD_EXPRESSIONS.get(name, ((), ()))
        texts.extend(
            (field, value) for field in fields if isinstance(value := arguments.get(field), str)
        )
        for list_field in lists:
            items = arguments.get(list_field)
            if isinstance(items, list):
                texts.extend((list_field, value) for value in items if isinstance(value, str))
        if (
            name == "stochastic_process"
            and isinstance(isotropic := arguments.get("isotropic"), dict)
            and isinstance(diffusivity := isotropic.get("diffusivity"), str)
        ):
            texts.append(("isotropic.diffusivity", diffusivity))
        declared_here = _declared_noncommutative(arguments) if aware else set()
        # Only a declared matrix makes a Lagrangian or Hamiltonian wrong; a declared vector blocks the
        # expression fields of a scalar tool and nothing else.
        matrices_only = ctx.matrices - ctx.vector_names
        hit = sorted(
            n
            for n in ctx.matrices
            if n not in declared_here
            and any(
                (mentions_name if n in matrices_only else mentions_vector_name)(text, {n})
                for field_name, text in texts
                if n in matrices_only or not (matrix_only or field_name in _SYSTEM_FIELDS)
            )
        )
    if not hit:
        return None
    sources = "; ".join(
        f"{n} comes from {ctx.matrix_sources[n]}" for n in hit if n in ctx.matrix_sources
    )
    return _error(
        name,
        f"{', '.join(hit)} was declared as a matrix, operator or vector field in this conversation"
        + (f" ({sources})" if sources else "")
        + f"; `{name}` treats symbols as commuting numbers and would give a wrong answer for it"
        + (
            " unless the call declares the name `noncommutative` in its assumptions. "
            if aware
            else ". "
        )
        + "Use `matrix_calculus` for a matrix (it needs its size or entries; action `identity` checks an "
        "equation between matrix expressions on random matrices of the declared sizes), `vector_calculus` for a "
        "vector field, or say that this is not supported. If it is only a scalar, tell the user the "
        'name was read as a matrix or vector and that saying "<name> is a scalar" clears it (so does '
        "defining it as a norm, `r = |\\mathbf{r}|`); do not compute it yourself.",
        "unsupported",
    )


def _redeclare_refusal(name: str, args: Any, ctx: ToolContext) -> ToolOutput | None:
    """`matrix_calculus` remembers no declaration between calls (every call is replayable on its own): a name
    the conversation declared as a matrix, used here without being declared here, would be read as a scalar
    by the gradient actions, and a gradient or identity of the wrong object would be "verified"."""
    if name != "matrix_calculus" or not ctx.matrices:
        return None
    here = {d.name for d in args.matrices} | set(args.definitions)
    used = sorted(
        n for n in ctx.matrices - ctx.vector_names - here if mentions_name(args.latex, {n})
    )
    if not used:
        return None
    message = (
        f"{', '.join(used)} was declared as a matrix earlier in this conversation but not in this call: "
        "`matrix_calculus` keeps no declaration between calls, so each call lists every matrix it uses "
        "with its size or entries (ask the user if a size was never given)"
    )
    return reference_refusal(
        name,
        message,
        InputDiagnostic(
            code=InputCode.UNDECLARED_MATRIX_NAME,
            field="matrices",
            symbols=used,
            suggestions=[f"add {n} to matrices with rows and cols (or entries)" for n in used],
            recoverable=True,
        ),
    )


def execute(name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
    """Validate and run one tool call. Never raises: problems become an error result the model can read."""
    tool = TOOLS.get(name)
    if tool is None:
        return _error(
            name,
            f"unknown tool {name!r}. Call a tool by exactly its name, with no group or namespace "
            f"in front of it. Tools: {', '.join(TOOLS)}.",
            "unknown_tool",
            arguments_valid=False,
        )
    try:
        args = tool.args_model(**_coerce_numbers(tool.args_model, arguments))
    except ValidationError as exc:
        full = _validation_message(exc, tool.args_model, arguments)
        invalid = _error(name, full, "invalid_arguments", arguments_valid=False)
        # The model gets the shape the field must have (it can be a whole schema); the card shows the user
        # only which argument was wrong, never the schema.
        invalid.card.data["message"] = _card_message(full)
        invalid.reason_code, invalid.invalid_fields = _validation_fields(exc, tool.args_model)
        return invalid
    except TypeError:
        return _error(name, "invalid arguments", "invalid_arguments", arguments_valid=False)
    refused = (
        _matrix_refusal(name, arguments, args, ctx)
        or _redeclare_refusal(name, args, ctx)
        or _lagrangian_function_refusal(name, args, ctx)
    )
    if refused is not None:
        return refused
    try:
        output = tool.run(args, ctx)
    except ValidationError as exc:
        return _error(
            name,
            f"invalid arguments: {exc.errors()[0]['msg']}",
            "invalid_arguments",
            arguments_valid=False,
        )
    except (
        Exception
    ) as exc:  # a bug in one tool must not end the turn; the text is fixed, never the cause
        failed = _error(name, "the tool failed unexpectedly")
        failed.error_site = error_fields(exc)  # class and code location only, never the message
        return failed
    # What the engine established, read from its own result: the model has no say in it.
    with contextlib.suppress(Exception):
        output.evidence = evidence_for(name, output.status, output.card.data)
    category = category_for(output.status)
    output.error_category = category.value if category else None
    _classify_known(name, output)
    _add_hints(name, arguments, output)
    reading, diagnostic = input_record(output.card.data)
    if (
        name == "differentiate"
        and diagnostic is not None
        and diagnostic.code == InputCode.DERIVATIVE_NOTATION_NOT_READ
    ):
        # Inside `differentiate` the fix is mechanical: send the operand alone and name the variable
        # (QA 2026-12-16: three identical refusals used up the tool's budget). Nothing is rewritten.
        diagnostic = diagnostic.model_copy(update={"recoverable": True})
        output.for_model += (
            "\nhint: `differentiate` takes the expression to differentiate in `latex`, without "
            "\\frac{d}{dx} or \\frac{d^n}{dx^n} in front of it; name the variable and its order in "
            '`variables`, e.g. [{"name": "x", "order": 2}].'
        )
    lines, code = input_lines(output.status, reading, diagnostic)
    if lines:
        output.for_model = "\n".join([output.for_model, *lines])
    if code and output.reason_code is None:
        output.reason_code = code
    if (ignored := _ignored_line(tool.args_model, arguments)) is not None:
        output.for_model = f"{output.for_model}\n{ignored}"
    if ctx.input_notes:
        line = transport_line(ctx.input_notes)
        if line is not None:
            output.for_model = f"{output.for_model}\n{line}"
        output.card.data["input_cleaned"] = [n.model_dump(mode="json") for n in ctx.input_notes]
    if asks_user(diagnostic):
        output.for_model = f"{output.for_model}\n{ASK_USER_INSTRUCTION}"
    elif wants_retry(output.status, diagnostic, output.for_model):
        # last line, always the same: a refusal that can be fixed by respelling is not the end of the turn
        output.for_model = f"{output.for_model}\n{RETRY_INSTRUCTION}"
    return output


# Fields of a result that hold the user's own input as Minerva read it (not something it computed).
# `equation_latex` is an input for solve and check_units, but a computed result for matrix_calculus.
_INPUT_FIELDS = (
    "input_latex",
    "lagrangian_latex",
    "notation_latex",
    "metric_latex",
    "functional_latex",
)
_EQUATION_IS_INPUT = frozenset({"solve_polynomial", "check_units"})
QUOTED_INPUT = "your input, as read by Minerva"
QUOTED_STATED = "a handbook entry that is only stated, not machine-checked"
QUOTED_UNVERIFIED = "part of a result that was not verified"


def _walk(value: Any, depth: int = 0) -> Any:
    """Every dict inside a card's data (depth-limited)."""
    if depth > 6:
        return
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item, depth + 1)


def _classify_known(tool: str, output: ToolOutput) -> None:
    """Keep in `known_latex` only the formulas that a verified result produced.

    A formula the user typed (echoed as "input as read"), a handbook statement that is only `stated`, or
    anything from a result that was not accepted is *quoted*: the model may repeat it, but it is not shown
    as verified. Only the result's own fields decide; nothing is parsed from the model's words.
    """
    data = output.card.data
    inputs: set[str] = set()
    stated: set[str] = set()
    input_fields = (
        (*_INPUT_FIELDS, "equation_latex") if tool in _EQUATION_IS_INPUT else _INPUT_FIELDS
    )
    for node in _walk(data):
        for key in input_fields:
            value = node.get(key)
            if isinstance(value, str) and value:
                inputs.add(normalize(value))
        statement = node.get("statement_latex")
        if isinstance(statement, str) and node.get("verification") == "stated":
            stated.add(normalize(statement))
    accepted = output.evidence.accepted if output.evidence else False
    verified: list[str] = []
    quoted: dict[str, str] = {normalize(x): why for x, why in output.quoted_latex if x}
    for formula in output.known_latex:
        key = normalize(formula)
        if not key:
            continue
        if key in inputs:
            quoted.setdefault(key, QUOTED_INPUT)
        elif key in stated:
            quoted.setdefault(key, QUOTED_STATED)
        elif accepted and key not in quoted:
            verified.append(formula)
        else:
            quoted.setdefault(key, QUOTED_UNVERIFIED)
    output.known_latex = verified
    output.quoted_latex = list(quoted.items())  # (normalised formula, reason)


def check_arguments(name: str, arguments: dict[str, Any]) -> bool:
    """Would `execute` accept these arguments? Validation only: nothing is computed."""
    tool = TOOLS.get(name)
    if tool is None:
        return False
    try:
        tool.args_model(**_coerce_numbers(tool.args_model, arguments))
    except (ValidationError, TypeError):
        return False
    return True


def known_formulas(outputs: list[ToolOutput]) -> set[str]:
    """Normalised formulas that verified results (or machine-checked handbook entries) contain."""
    return {normalize(x) for o in outputs for x in o.known_latex if x}


def quoted_formulas(outputs: list[ToolOutput]) -> dict[str, str]:
    """Normalised formulas that appeared in tool output without being a verified result, with why."""
    quoted: dict[str, str] = {}
    for o in outputs:
        for key, why in o.quoted_latex:
            quoted.setdefault(key, why)
    return quoted


def describe_arguments(arguments: dict[str, Any]) -> str:
    return json.dumps(arguments, ensure_ascii=False)[:400]


# The statistics tools live in their own module; they import the helpers above, so they are registered here.
from .stat_tools import (  # noqa: E402
    ExpectationArgs,
    StatModelArgs,
    SumsArgs,
    run_expectation,
    run_poisson_counts,
    run_statistical_model,
    run_sums,
)

TOOLS["sums"] = Tool(
    "sums",
    "Finite sums and products with symbolic bounds: expand by linearity, collect exponential products into one exponential of a sum, closed forms of sums without "
    "data, factor a double sum, log of a product (only for provably positive factors), differentiate "
    "through a sum. Indexed data x_i inside \\sum are separate unknowns. A result is shown only if it "
    "agrees with the original on explicit expansions at several sizes (including n >= 2); it is NOT "
    "a proof for every n and must be worded 'checked for n = ...'. Bounds must be provably non-empty "
    "(declare n an integer and positive); \\sum_{n=1}^{\\infty} is evaluated if it converges.",
    SumsArgs,
    run_sums,
)
TOOLS["expectation"] = Tool(
    "expectation",
    "Expectation, variance and covariance of declared random variables: E[aX+bY+c], Var(X+Y) = "
    "Var X + Var Y + 2 Cov(X, Y), Cov(X, Y) = E[XY] - E[X]E[Y]. INDEPENDENCE IS NEVER ASSUMED: covariance "
    "terms stay unless the USER stated independence, and then the result HOLDS GIVEN it. Verified "
    "against explicit finite joint distributions (dependent unless independence was declared).",
    ExpectationArgs,
    run_expectation,
)
TOOLS["statistical_model"] = Tool(
    "statistical_model",
    "For both Normal mean and variance unknown with a normal-inverse-gamma prior, derive the joint update and its normalized Student t mean and standard deviation marginals. "
    "Probability models derived from their density: moments, moment-generating functions (mgf) with convergence domains, log-likelihood and "
    "score, the maximum-likelihood estimator (with admissibility conditions, boundary cases refused, "
    "and the optimum called global only when concavity is proved), Fisher information, and the "
    "posterior for a prior (found by matching the kernel, never from a table). Ask the USER for the "
    "family, the known parameters, the sample size and WHETHER THE OBSERVATIONS ARE INDEPENDENT; "
    "never pick a prior, a parameter value or concrete data yourself. Refuses (with a reason) "
    "unsupported families, invalid parameters, missing independence, non-regular families such as "
    "Uniform(0, theta), moments that do not exist (Cauchy) and kernels outside the known families.",
    StatModelArgs,
    run_statistical_model,
)

from .lda_tools import run_lda_collapsed  # noqa: E402

TOOLS["lda_collapsed"] = Tool(
    "lda_collapsed",
    "Finite-corpus latent Dirichlet allocation (LDA) with the user's token-by-token topic assignments "
    "and explicit positive rational priors. Derive and check document-topic and topic-word "
    "Dirichlet parameters and means given those assignments. Supply both zero-based held-out indices "
    "only when the user requests one-token collapsed Gibbs probabilities. The engine removes the "
    "token's current assignment and checks the normalized conditional across topics against exact "
    "integrated joint probabilities. For the probability of the next word given a document and the existing "
    "assignments, supply its zero-based predict_document. This predicts word IDs by summing over the new "
    "topic using all existing assignments. The Gibbs conditional instead predicts a topic given an observed "
    "word after its old assignment is removed. Ask for missing assignments or priors. Never infer assignments "
    "from marginal counts or describe these means as marginal over unknown assignments.",
    LdaInput,
    run_lda_collapsed,
)

TOOLS["poisson_counts"] = Tool(
    "poisson_counts",
    "Probability-generating function (PGF) and specified probabilities P(total=n) for a weighted sum "
    "of distinct Poisson counts. Pass all rates and positive integer weights; use symbolic rates "
    "as given. Set dependence=independent only if the USER explicitly assumed mutual independence. "
    "If only marginal laws are given, the tool explains why the total is generally undetermined. "
    "A confirmed calculation holds under the stated model, never proves independence.",
    PoissonCountsInput,
    run_poisson_counts,
)


from minerva_engine import HypothesisInput  # noqa: E402

from .hypothesis_tools import run_hypothesis_test  # noqa: E402

TOOLS["hypothesis_test"] = Tool(
    "hypothesis_test",
    "Derive a classical hypothesis test from supplied data. Read test.<test> with get_entry "
    "for its first-principles derivation, assumptions, null law and scope. For a finite example "
    "provide the samples or counts and confirm the stated premises only on the user's word. "
    "Report the reference law and tail convention. A p-value is conditional on the null. "
    "Other actions: multiple_testing (Holm or Benjamini-Hochberg on the user's p-values and alpha), "
    "power and sample_size (z or t, one or two samples, from the user's effect size, alpha and n or target "
    "power), confidence_interval (mean_z, mean_t, wilson, clopper_pearson at the user's level). "
    "Alpha, level, effect size, power and sample size are the user's: ask, never choose them.",
    HypothesisInput,
    run_hypothesis_test,
)

from minerva_engine import (  # noqa: E402  # noqa: E402
    BayesianComputationInput,
    CausalInferenceInput,
    ClassifierInput,
    InformationInput,
    LinearAlgebraInput,
    LinearGaussianInput,
    LogisticRegressionInput,
    NeuralNetworkInput,
    OptimisationInput,
    RankingInput,
    TimeSeriesInput,
    TransformerInput,
    TreeEnsembleInput,
)

from .linear_gaussian_tools import run_linear_gaussian  # noqa: E402
from .logistic_regression_tools import run_logistic_regression  # noqa: E402
from .ml_tools import (  # noqa: E402
    run_bayesian_computation,
    run_causal_inference,
    run_classifier,
    run_information_theory,
    run_linear_algebra,
    run_neural_network,
    run_optimisation,
    run_ranking,
    run_time_series,
    run_transformer,
    run_tree_ensemble,
)

TOOLS["optimisation"] = Tool(
    "optimisation",
    "Optimisation on the user's explicit function and numbers. Actions: convexity (Hessian definiteness at a point or on a box), stationary (stationary points and their type), lagrange / kkt (equality / inequality constraints, written h(x) = 0 and g(x) <= 0: multipliers, LICQ, second-order verdict), dual (strictly convex quadratic program: primal, dual, duality gap), gradient_descent and newton (exact iterates, at most 50 steps). Step size, step count, start point, box, Q, c, A, b and min/max are the user's: ask for any that is missing.",
    OptimisationInput,
    run_optimisation,
)

TOOLS["information_theory"] = Tool(
    "information_theory",
    "Exact information theory on the user's probabilities. Actions: entropy, cross_entropy, kl, js, mutual_information (from a joint table), relations (chain rule, cross-entropy = entropy + KL, I = H(X)+H(Y)-H(X,Y)). Probabilities must be exact and sum to exactly 1; the log base (2, e or 10) is the user's: ask. Infinite KL (q = 0 where p > 0) is refused. p is the first (weighting) distribution.",
    InformationInput,
    run_information_theory,
)

TOOLS["bayesian_computation"] = Tool(
    "bayesian_computation",
    "Bayesian computation on the user's model and numbers. em_gmm1d: EM steps for a 1-D Gaussian mixture (data, initial weights, means, variances, steps). elbo: ELBO, log evidence and KL for a finite latent variable (prior, likelihood, q). cavi_gaussian: mean-field CAVI for a normal sample with a Normal-Gamma prior. metropolis_finite: exact Metropolis-Hastings kernel, detailed balance and stationary law on <= 6 states. gibbs_bivariate_normal: Gibbs kernel and AR(1) coefficient. hmc_step: leapfrog trajectory for a Gaussian target. Data, starting values, step size, steps and seed are the user's: ask if missing. A simulation is labelled one.",
    BayesianComputationInput,
    run_bayesian_computation,
)

TOOLS["time_series"] = Tool(
    "time_series",
    "Exact time-series computations on the user's series or model. acf: sample autocovariance and autocorrelation (divisor n or n-k: the user's). arma: causality, invertibility, psi-weights and autocovariances of AR(p)/MA(q)/ARMA(p,q), p,q <= 2, phi(z)=1-phi1 z-..., theta(z)=1+theta1 z+.... spectral_density: ARMA spectral density at given frequencies. yule_walker: AR(p) from autocovariances. kalman, rts: Kalman filter and RTS smoother (state and observation dimension <= 2, <= 8 steps). Ask for any missing series, coefficient, variance or matrix.",
    TimeSeriesInput,
    run_time_series,
)

TOOLS["causal_inference"] = Tool(
    "causal_inference",
    "Causal-inference checks on the user's graph or finite table. d_separation, backdoor (criterion and minimal adjustment sets), frontdoor: DAG as [parent, child] edges (<= 10 nodes). adjustment: P(y|do(x)) from a joint table. ate_table, ipw, aipw: potential-outcomes table of <= 8 units. iv_wald: binary instrument. did: 2x2 means. Put in `premises` only assumptions the user states (ignorability, positivity, consistency, exclusion_restriction, instrument_independence, monotonicity, parallel_trends); if one is missing, ask. Results hold given those premises.",
    CausalInferenceInput,
    run_causal_inference,
)

TOOLS["ranking"] = Tool(
    "ranking",
    "Ranking and recommender maths on the user's numbers. action: metrics (DCG, nDCG, ERR, AP, MRR), auc, bradley_terry (MM iterations, MLE existence), feature_bt (logistic on feature differences, L2 to a prior), online_step (decaying-rate SGD), elo, plackett_luce, linucb, ucb1, thompson_beta, off_policy (IPS, SNIPS, clipped, doubly robust), click_model (position-based, cascade), pagerank, matrix_factorisation (ALS), bpr, top_k_group_cap. Every convention (gain, k, identifiability, learning rate, ridge, damping, Elo scale and K, priors, propensities, clip) is the user's: ask.",
    RankingInput,
    run_ranking,
)

TOOLS["classifier"] = Tool(
    "classifier",
    "Exact classifier arithmetic on the user's numbers. Actions: bayes_decision (posterior, Bayes rule and risk), naive_bayes (Laplace alpha), discriminant (lda, qda, fisher), svm_dual (hard/soft margin with C, or a kernel decision from alphas), perceptron (updates, Novikoff bound), knn (k, metric, tie rule), evaluate (confusion counts, ROC/AUC, Brier, calibration bins). Never pick a loss, alpha, margin type, C, k, metric, tie rule or bins: ask.",
    ClassifierInput,
    run_classifier,
)

TOOLS["tree_ensemble"] = Tool(
    "tree_ensemble",
    "Exact tree and ensemble arithmetic on explicit data. Actions: split (gini, entropy with log_base, misclassification, variance; every threshold and the best one), bagging (out-of-bag sets, (1-1/n)^n, OOB error), adaboost (alpha, weights, normalisers, training-error bound), gradient_boosting (squared or logistic loss: gradients, Hessians, leaf values, XGBoost weights, objective and split gain with reg_lambda and gamma_penalty). Criterion, log base, loss, lambda and gamma are the user's: ask.",
    TreeEnsembleInput,
    run_tree_ensemble,
)

TOOLS["neural_network"] = Tool(
    "neural_network",
    "Exact neural-network arithmetic on explicit numbers. Actions: forward_backward (up to 3 layers, one example; mse needs mse_scale, cross_entropy needs a softmax or sigmoid output, a ReLU at 0 needs relu_at_zero), optimiser_steps (sgd, momentum, nesterov, rmsprop, adam), init_variance (Xavier, He), batchnorm and layernorm (epsilon required, with backward pass), softmax_ce. Never choose weights, learning rates or epsilon: ask.",
    NeuralNetworkInput,
    run_neural_network,
)

TOOLS["transformer"] = Tool(
    "transformer",
    "Transformer maths on the user's explicit numbers. Actions: attention (1-2 heads, causal mask, gradients), positional (sinusoidal), rope, counts (parameters, FLOPs, KV cache, GQA, 6ND), layer_norm_residual (pre/post-LN), sampling (temperature, top-k, top-p), sft_loss (masked cross-entropy, perplexity), dpo, ppo_clip (with GAE, KL), lora, kv_cache_decode, ablation (zero, mean, directional, weight orthogonalisation, difference of means). Every convention (scale, base, pairing, tie rule, tying, epsilon, KL estimator) is the user's: ask.",
    TransformerInput,
    run_transformer,
)


TOOLS["linear_algebra"] = Tool(
    "linear_algebra",
    "Exact linear algebra of a matrix the user gives (rows of integers, decimals or fractions, up to 6 x 6): "
    "eigenvalues and eigenvectors (Jordan form if defective), the spectral decomposition and definiteness of a "
    "symmetric matrix, SVD with rank, pseudoinverse and best rank-k approximation, Gram-Schmidt QR, LU, Cholesky, "
    "the projector and four fundamental subspaces, least squares (optionally ridge), PCA of data rows (up to 8), "
    "the Woodbury inverse of A + U C V^T, and norms. Every result is reconstructed exactly and cross-checked by "
    "mpmath. Use only the user's numbers; for pca ask whether the covariance divides by n or n-1.",
    LinearAlgebraInput,
    run_linear_algebra,
)

TOOLS["logistic_regression"] = Tool(
    "logistic_regression",
    "Derive the Bernoulli factors, log likelihood and checked score for binary logistic regression "
    "with fixed sigmoid link and a supplied finite numeric design. Give each design row, the observed binary "
    "outcomes in that order, and the real coefficient names in column order. Set independent_observations "
    "only when the user stated independence; ask for missing data or premises. Include an intercept column "
    "only if the user specified one. Copy the score signs from the checked formula in the tool; this tool "
    "derives likelihood and score and does not fit coefficients.",
    LogisticRegressionInput,
    run_logistic_regression,
)

TOOLS["linear_gaussian"] = Tool(
    "linear_gaussian",
    "Finite linear-Gaussian prediction or conditioning for Kalman filters and Bayesian linear regression. "
    "Give the Gaussian prior/state mean and covariance, affine matrix and offset, and covariance of the zero-mean "
    "Gaussian noise. Declare independent_noise only if the user stated it. For predict, get the next mean and "
    "covariance; for condition, also give the observed vector to get posterior mean and covariance, innovation, "
    "innovation covariance and gain. Reuse the exact state from predict as the prior for condition. The state and "
    "output each have one to eight components; entries are plain-text integers, decimals or fractions, never symbolic. "
    "Prior and conditioning noise covariances must be positive definite; prediction noise can be positive "
    "semidefinite, including zero. Ask for missing data or premises. Say numerically checked, never proved.",
    LinearGaussianInput,
    run_linear_gaussian,
)


from .mvn_tools import MvnArgs, run_multivariate_normal  # noqa: E402

TOOLS["multivariate_normal"] = Tool(
    "multivariate_normal",
    "A Normal distribution of two to four components given by the USER's mean and covariance matrix: its density, "
    "its moments and correlation, the marginal of one or several components (`keep`, comma-separated), the conditional distribution of the "
    "others given the values of some components, the image under a linear map, and the likelihood of independent "
    "pairs from that model (iid_likelihood). A result is shown only after an independent numerical check; word it 'numerically checked', never 'proved'. "
    "Never invent a mean, a covariance entry, a value to condition on or a map, and never read a zero "
    "off-diagonal entry into a covariance the user did not give (that is a claim of no correlation): ask. "
    "Refuses (with a reason) a covariance that is not symmetric and positive definite, a singular one "
    "(no density), a singular map, missing component names and fewer than two or more than four components (the pair likelihood is for two components only). With symbolic "
    "entries whose positive definiteness the declared assumptions do not decide, the result HOLDS GIVEN "
    "that condition.",
    MvnArgs,
    run_multivariate_normal,
)


from .algebraic_tools import MinimalPolynomialArgs, run_minimal_polynomial  # noqa: E402

TOOLS["minimal_polynomial"] = Tool(
    "minimal_polynomial",
    "The minimal polynomial over the rationals (integer coefficients) of an exact algebraic number written in "
    "LaTeX: integers, fractions, radicals, sums and products of those, and cos, sin, tan of a rational "
    "multiple of pi (action `minimal_polynomial`); or the expanded polynomial prod (x - a) over several such "
    "numbers with its exact coefficients and whether they are rational or integers (action `product`). "
    "Shown only if the polynomial vanishes at the number to 120 digits (numerical evidence, not a proof) and "
    "is irreducible by an independent test. A number that is not covered (a symbol, a decimal, cos 1, pi) "
    "is refused with a reason; so is one that is too large. Never state that numbers are roots of an integer "
    "polynomial without it.",
    MinimalPolynomialArgs,
    run_minimal_polynomial,
)


from .galois_tools import GaloisArgs, run_galois_group  # noqa: E402

TOOLS["galois_group"] = Tool(
    "galois_group",
    "The Galois group over Q of ONE polynomial of degree at most 5 with rational coefficients (LaTeX), as "
    "permutations of its numbered numerical roots: the group's name and order, its elements, whether it is "
    "abelian or solvable, its composition series, the discriminant and the invariant relation among the roots "
    "that every element keeps. Decided by resolvents of every transitive subgroup at two precisions and confirmed "
    "by the discriminant criterion and a second algorithm (numerical evidence, not a proof). With `permutation` "
    "(only one the user names, in cycle notation on the root numbers) it says whether that permutation is in "
    "the group and what it does to the roots. A reducible polynomial gets the group of each factor. Never name "
    "a Galois group, a solvability verdict or a composition series without it.",
    GaloisArgs,
    run_galois_group,
)


from .group_tools import GroupArgs, run_group_theory  # noqa: E402

TOOLS["group_theory"] = Tool(
    "group_theory",
    "Finite groups of order at most 720 (S_n for n <= 6, A_n, D_n, C_n, Q8, V4, direct products, or permutation "
    "generators), every claim checked by exhaustive computation and a second route. Actions: describe (orders, "
    "classes, centre, subgroups, normal subgroups, quotients, composition series), subgroup (cosets, normality "
    "with a witness, quotient), cayley_table, cayley_graph, homomorphism (isomorphic or not, or the user's map "
    "checked with kernel, image and the first isomorphism theorem), action (orbits, stabilisers, Burnside "
    "counts for necklaces and the cube), sylow, order (the groups of a given order n <= 60, derived or "
    "looked up and labelled so), character_table (exact irreducible characters, Frobenius-Schur indicators) and "
    "decompose (a permutation representation or the user's character into irreducibles). Never compose permutations, count subgroups, decide normality or identify a "
    "quotient without it. It is checked by exhaustive computation, never a proof for all groups.",
    GroupArgs,
    run_group_theory,
)


from minerva_engine.perturbation_series.models import PerturbationSeriesInput  # noqa: E402

from .perturbation_series_tools import run_perturbation_series  # noqa: E402

TOOLS["perturbation_series"] = Tool(
    "perturbation_series",
    "Perturbation theory for equations of motion, one order at a time: x(t) = x_0(t) + lambda x_1(t) + ... for one to "
    "three unknowns, from the user's equations or a Lagrangian. action=equations: the equation of each order with the "
    "lower orders as sources, unsolved; solve: every order solved in turn and assembled; check: the USER's own "
    "x_0, x_1, ... tested order by order without giving the right term away. Names secular terms. "
    "method=lindstedt expands the frequency too (one oscillator, van der Pol limit cycle) and shows the solvability "
    "condition of each order. Checked numerically against the original equation, never proved.",
    PerturbationSeriesInput,
    run_perturbation_series,
)


from minerva_engine.trajectory import TrajectoryInput  # noqa: E402

from .trajectory_tools import run_check_trajectory  # noqa: E402

TOOLS["check_trajectory"] = Tool(
    "check_trajectory",
    "Test paths the USER proposes, q(t) (and p(t)), in a Lagrangian or a Hamiltonian: does each solve the equations of "
    "motion (which one fails, and its remainder), is its energy constant, and between two times what is its action, "
    "compared with the user's other paths. Pieces and corners are read. reference=true, only when the user asks, "
    "compares with a true motion between the same ends found numerically. It never proposes a path. Checked "
    "numerically against L or H itself.",
    TrajectoryInput,
    run_check_trajectory,
)


from minerva_engine.lie import LieAlgebraInput  # noqa: E402

from .lie_tools import run_lie_algebra  # noqa: E402

TOOLS["lie_algebra"] = Tool(
    "lie_algebra",
    "Irreps of su(N) (N <= 6), so(5..11) and sp(4..10), checked by independent routes. irrep: dimension, "
    "Casimir, Dynkin index, conjugate, N-ality, weights. tensor_product: decomposition of two or three irreps. "
    "Name irreps as the user did (3, 3bar, Dynkin labels, adjoint, j=1/2); never pick among ambiguous ones.",
    LieAlgebraInput,
    run_lie_algebra,
)


from .limit_tools import LimitArgs, run_limit  # noqa: E402

TOOLS["limit"] = Tool(
    "limit",
    "The limit of an expression as a variable tends to a finite point (two-sided, or from the right or left) "
    "or to infinity or minus infinity, and the limit as N tends to infinity of a Riemann sum with symbolic "
    "size, such as (1/N) sum_{k=1}^{N} f(k/N). Send only the expression in `latex` (no \\lim), the variable and "
    "the point. A value is shown only if an independent numerical check of the ORIGINAL expression agrees "
    "(the error shrinks at a measured rate at two precisions; a divergent limit grows monotonically; a "
    "Riemann sum's partial sums at explicit sizes extrapolate to it): word it 'checked numerically', never "
    "'proved'. A two-sided limit is stated only if both one-sided limits were verified and agree; if both "
    "were verified and differ it does not exist. An oscillating expression (sin(1/x)) is never verified, and "
    "a slowly convergent one may not be. `claimed` is a value the USER stated, to be checked: never invent "
    "one. Refuses (with a reason) a point that is not a number or infinity, a sum that is not a Riemann "
    "sum, and a candidate the check did not confirm.",
    LimitArgs,
    run_limit,
)


from .transform_tools import IntegralTransformArgs, run_integral_transform  # noqa: E402

TOOLS["integral_transform"] = Tool(
    "integral_transform",
    "Integral transforms of one function: the generalized Abel integral and its inversion, Riemann-Liouville "
    "fractional integrals and derivatives, Caputo derivatives, the Laplace transform and its inverse, "
    "convolution, and the Fourier transform (fourier, inverse_fourier, fourier_sine, fourier_cosine) of an "
    "absolutely integrable function, also checked against Plancherel's identity. The ORDER, the LOWER TERMINAL, "
    "for a non-integer derivative the KIND (riemann_liouville or caputo: they differ) and, for a Fourier "
    "action, the CONVENTION (unitary_angular, non_unitary_angular or ordinary_frequency) are the USER's: "
    "never invent, default or pick one, ask. A delta, a step, a constant or sin(x) has no ordinary Fourier "
    "transform (a distribution): the tool refuses it. A result is shown only if "
    "an independent numerical check of the DEFINING integral agrees: word it 'checked numerically', never "
    "'proved'. With `candidate` (a result the USER wrote) the tool only checks it and answers agrees, disagrees "
    "or undecided; it never gives the correct formula, and you never write or guess a candidate yourself. "
    "Refuses (with a reason) a missing order, terminal or kind, an integral whose kernel singularity is not "
    "integrable, orders above 4 for derivatives, and forms with no closed form found (which does not say none "
    "exists).",
    IntegralTransformArgs,
    run_integral_transform,
)


from .green_tools import GreenFunctionArgs, run_green_function  # noqa: E402

TOOLS["green_function"] = Tool(
    "green_function",
    "The Green's function G(x, s) of a linear second-order operator L y = a2 y'' + a1 y' + a0 y, with the "
    "convention L_x G = delta(x - s) (so u = integral of G f ds solves L u = f and dG/dx jumps by 1/a2(s)). "
    "kind=boundary_value: on [lower, upper] with a homogeneous Dirichlet, Neumann or Robin condition "
    "(alpha y + beta y' = 0) at each end; kind=initial_value: the causal function from `lower`. Built from two "
    "exact homogeneous solutions and the Wronskian, and shown only if independent numerical checks pass "
    "(quadrature of u = integral of G f ds satisfies L u = f and the boundary conditions, the jump of dG/dx, "
    "symmetry for a self-adjoint operator): word it 'checked numerically', never 'proved'. Every coefficient "
    "(write 0 for a missing one), end, boundary condition and starting point is the USER's: never invent or "
    "default one, ask. A homogeneous problem with a nontrivial solution (a zero mode) has no Green's function "
    "and is refused with that solution. kind=eigen_expansion: the eigenfunction series G = sum phi_n(x) phi_n(s) / "
    "lambda_n of L phi = lambda w phi (needs the user's weight and number of terms; optional forcing f for "
    "L u = w f), constant or Euler coefficients, numbers only.",
    GreenFunctionArgs,
    run_green_function,
)

from .pde_tools import PdeArgs, run_pde  # noqa: E402

TOOLS["pde"] = Tool(
    "pde",
    "Linear PDEs. action=green: the Green's function of the heat equation u_t = D lap u, the wave equation "
    "u_tt = c^2 lap u (retarded, free space) or the Laplace/Poisson equation, in dimension 1, 2 or 3, on all of "
    "space, a half-space (method of images, Dirichlet or Neumann), a disc or ball (Laplace, Dirichlet), an "
    "interval or a rectangle (eigenfunction series with `terms` terms and a measured truncation error); "
    "action=separate: separation of variables for heat or wave on [0, L] with a Dirichlet or Neumann end each "
    "side and the user's initial data, or Laplace on a rectangle with data on the top side; "
    "action=characteristics: u_t + a(x,t) u_x = b(x,t) u + h(x,t) with u(x,0) = f(x). Shown only if independent "
    "numerical checks pass: word it 'checked numerically', never 'proved', and always state the convention. "
    "The equation, dimension, domain, boundary condition, sign convention (L G = delta or -delta), form of the "
    "wave operator, coefficients, sizes, number of terms and data are the USER's: never invent or default one, "
    "ask. Nonlinear equations, variable coefficients in separation, systems and other domains are refused.",
    PdeArgs,
    run_pde,
)

from .curve_tools import CurveMotionArgs, run_curve_motion  # noqa: E402

TOOLS["curve_motion"] = Tool(
    "curve_motion",
    "A point mass released from rest on a frictionless CURVE THE USER PROPOSES, in a conservative potential and a "
    "metric the user gives (Euclidean in Cartesian coordinates if none): arc length; the descent-time integral "
    "FORMULATED and not evaluated (`time_integral`); the verified descent time (`time`, two independent "
    "legs: quadrature and the integrated equation of motion); the times from several user-given starts to one "
    "end (`isochrony`: evidence on those starts, never a proof); and a ranking of up to four user-given "
    "candidate curves with shared endpoints (`compare`: never 'optimal'). The curve, potential, metric, "
    "endpoints, starts and every number are the USER's: never invent, propose or complete one. Curves with "
    "corners or pieces (|u|, min, max, cases), cusps and a vertical start are handled. The tool knows "
    "no named curve. Word times as 'checked numerically'. Refuses (with a reason) a missing value, a start "
    "that is an equilibrium, an end the mass cannot reach from rest, a degenerate metric and candidates that "
    "do not share endpoints.",
    CurveMotionArgs,
    run_curve_motion,
)


from .exploration_tools import ExplorationArgs, run_exploration  # noqa: E402

TOOLS["classic_problem"] = Tool(
    "classic_problem",
    "A classic problem the USER NAMES (tautochrone, brachistochrone, Dido's problem, catenary, minimal surface, "
    "Bertrand, Hamilton-Jacobi, optimal control, ...): pass their name for it as `problem` and Minerva "
    "resolves it. `statement` shows the stored statement (it never names the method or the answer); "
    "`references`, `hint` and `solution` serve the rest. Minerva is a toolkit, not a problem suggester: never "
    "list, browse or propose problems. The server decides what the user's latest message entitles them to: a "
    "hint only when they asked for one (one per message, the level is counted by the server), the solution "
    "only when they explicitly asked for it, references only when they asked about references. There is no "
    "argument for a hint level. Never solve, hint at the method or add an equation of your own to a "
    "statement. A name that is not stored comes back as an answer: help the user formulate the problem "
    "instead. A name that matches several stored problems comes back with their titles: ask which one.",
    ExplorationArgs,
    run_exploration,
)


from .complex_tools import ComplexPlaneArgs as ComplexPlaneArgs  # noqa: E402
from .complex_tools import run_complex_plane  # noqa: E402
from .plot_tools import PlotArgs, run_plot  # noqa: E402

TOOLS["plot"] = Tool(
    "plot",
    "Draw curves: expressions of one variable on a window, or probability densities (mass points for a "
    "discrete family). A plot shows samples; it is not a proof and nothing in it is a verified formula. The "
    "WINDOW, every number of a family and the value of every symbol other than the variable are the USER's: "
    "never invent one, ask. A window is required for an expression; for a family Minerva proposes one and "
    "reports the probability left outside it. Poles, undefined points and non-real values are shown as gaps, "
    "never joined. Refuses (with a reason) a missing window, a symbol with no number and an unknown family.",
    PlotArgs,
    run_plot,
)


TOOLS["complex_plane"] = Tool(
    "complex_plane",
    "The complex plane: a domain-colouring picture of f(z) with its confirmed zeros, poles, essential "
    "singularities, branch points and cuts; a contour (circle, rectangle, keyhole, Bromwich, Hankel ...) with "
    "its winding numbers; the contour integral of f (a value only when quadrature and the residue theorem "
    "agree); the residue of f at a point with its order and Laurent terms; Laurent coefficients in a "
    "user-given annulus (`laurent`); the value of f at a point "
    "(evaluated numerically at two precisions). f may use zeta (Riemann and Hurwitz), polylog, digamma, "
    "gamma, erf, Airy and Lambert W. A picture shows samples and is not "
    "a proof. The WINDOW, the CONTOUR, every number of it and the branch of log, sqrt and powers are the "
    "USER's: never invent one, ask. Refuses (with a reason) a contour through a pole or across a branch cut.",
    ComplexPlaneArgs,
    run_complex_plane,
)


from .numeric_tools import NumericArgs, run_evaluate_numeric  # noqa: E402

TOOLS["evaluate_numeric"] = Tool(
    "evaluate_numeric",
    "Arithmetic on the USER's own numbers, exactly: an expression at given values (24\\pi/25 and a decimal), "
    "mean, median, min, max, variance and standard deviation of a list (population and/or sample), Euclidean "
    "distances between points or to cluster centers (nearest center, ties listed), and precision, recall, F1 "
    "and accuracy from confusion-matrix counts, least-squares regression on data columns (coefficients, RSS, "
    "sigma^2 = RSS/(N - p), R^2, fitted values, residuals, (X^T X)^-1) and one expression evaluated for each "
    "row of data columns with their sum or sum of squares (a \\sum), and (action root) one root of an equation in one "
    "unknown inside a bracket the user gave, found numerically (never an exact value; several sign changes, none, "
    "or a pole are refused with a reason). Use it instead of doing any arithmetic yourself. Decimal displays "
    "are rounded. Quote the requested digits with ≈ and reserve exactness for symbolic forms. "
    "Never invent a number: ask. Refuses (with a "
    "reason) a missing value, a value that is not a number, and a point where the expression is undefined "
    "(division by zero): never report NaN or a value there.",
    NumericArgs,
    run_evaluate_numeric,
)

from .inequality_tools import CheckInequalityArgs, run_check_inequality  # noqa: E402

TOOLS["check_inequality"] = Tool(
    "check_inequality",
    "Checks one inequality or sign condition the user stated, or one intact `A \\iff B` with one inequality on "
    "each side (for example `p_0 < 0 \\iff -p_0 > 0`). Preserve the whole equivalence; do not split it or "
    'drop either side. For "is it positive for 0 < p < 1", "does log x <= x - 1 hold for x > 0", a bound '
    "or a tail estimate, use the same tool. The domain (an interval per variable, or a stated sign) is the "
    "user's: ask if it is missing, never choose one. Returns "
    "proved (a symbolic proof, with its method), a counterexample (an exact rational point inside the domain "
    "where it fails, or where a strict inequality becomes an equality), or numerically supported (no violation "
    "found; evidence, not proof). A pole or a point where the expression is not real is never a counterexample. "
    "A single inequality may use `finite_domains` with every symbol listed. Refuses an equivalence with "
    "`finite_domains`, a chained inequality, a symbol with no stated domain, bounds that are not numbers, an "
    "equation (use check_identity), and matrices.",
    CheckInequalityArgs,
    run_check_inequality,
)

from .equation_step_tools import CheckEquationStepArgs, run_check_equation_step  # noqa: E402

TOOLS["check_equation_step"] = Tool(
    "check_equation_step",
    "Is the user's step from ONE equation to ANOTHER valid on THEIR domain (`\\sqrt{x+2}=x` to `x+2=x^2`, dividing "
    "by x, taking a log)? Compares the two SOLUTION SETS exactly (not whether the expressions are equal): "
    "equivalent, forward_only (every solution of the first solves the second; extras may appear, as after "
    "squaring), backward_only (solutions were lost, as after dividing by something that can be zero), neither, "
    "conditional on a parameter, or not decided. Gives the reason and the user's own factor. The domain (real, "
    "complex or an interval) is the user's: ask if it is missing, never choose one. Set show_witness true ONLY if "
    "the user asked to see the lost or extra solution; otherwise never name or compute it. Polynomial, rational, "
    "one square root or logarithm equations in one unknown; periodic or transcendental ones are not decided.",
    CheckEquationStepArgs,
    run_check_equation_step,
)

from .recurrence_tools import SolveRecurrenceArgs, run_solve_recurrence  # noqa: E402

TOOLS["solve_recurrence"] = Tool(
    "solve_recurrence",
    "Solve a LINEAR recurrence with constant or polynomial coefficients in one integer index (difference "
    "equation), such as gambler's ruin `P_{m} = p P_{m+1} + q P_{m-1}`, Fibonacci or `n x_{n} = (n+1) x_{n-1}` "
    "(polynomial coefficients: orders 1 and 2), homogeneous or with a polynomial or "
    "exponential right side, with the user's initial or two-point boundary conditions. Without conditions it "
    "returns the general solution with arbitrary constants C_1, C_2 (a family): never invent conditions. A "
    "closed form is shown only after iterating the recurrence at sampled parameters agrees; it reports where "
    "the formula is valid (p != q) and solves the excluded case (p = q) separately. Nonlinear, "
    "other variable-coefficient or several-index recurrences are refused with a reason.",
    SolveRecurrenceArgs,
    run_solve_recurrence,
)


from .statmech_tools import StatMechArgs, run_statistical_mechanics  # noqa: E402

TOOLS["statistical_mechanics"] = Tool(
    "statistical_mechanics",
    "For an isentropic change of temperature with a shared energy-gap scale, or a comparison with fixed "
    "temperature, use action scale_entropy on the explicit canonical levels. It checks entropy, changes "
    "of temperature, and the level populations on both paths. "
    "Statistical mechanics of an explicit system in the canonical ensemble: a list of levels with "
    "degeneracies, a level family E(n) (finite or infinite), a density of states, or a separable classical "
    "Hamiltonian, optionally with N independent copies. Builds the partition function, derives free "
    "energy, internal energy, entropy, variance, heat capacity, pressure and any other partial derivative "
    "with the other state variables held fixed, and thermal averages, variances and cumulants. A formula is "
    "shown only if an independent enumeration or quadrature agreed; convergence of an infinite sum or "
    "integral is proved or the tool refuses (divergent, convergence_not_provable, not_separable). "
    "Conventions (phase-space cell, indistinguishable copies) and numbers for numerical evaluation belong "
    "to the USER: the tool asks on its card, never choose them. Also quantum systems given by an explicit "
    "Hermitian matrix (operators are never assumed to commute), the grand canonical ensemble for Bose, "
    "Fermi or classical-counting particles (chemical potential, particle-number fluctuations) and "
    "microcanonical counting of microstates. Also approximations that report assumptions, order, validity and a measured error: high- and "
    "low-temperature expansions, Stirling's ln N!, and a one-dimensional chain by the transfer matrix with "
    "its thermodynamic limit. Not supported: saddle-point and Laplace methods, mean field, Legendre "
    "transforms, interacting classical systems.",
    StatMechArgs,
    run_statistical_mechanics,
)


from .approx_tools import ApproximationArgs as ApproximationArgs  # noqa: E402
from .approx_tools import run_approximation  # noqa: E402
from .telescoping_tools import TelescopingArgs, run_creative_telescoping  # noqa: E402

TOOLS["creative_telescoping"] = Tool(
    "creative_telescoping",
    "A definite integral that depends on a parameter, I(a) = integral of f(x, a) dx, when `integrate` "
    "cannot give a verified value. SEARCHES (it does not look anything up) for a differential operator "
    "L in the parameter and a certificate G with L f = dG/dx, proves that identity exactly, checks "
    "convergence, differentiation under the integral sign and the boundary terms from the DECLARED "
    "assumptions only (declare the parameter real and positive when the problem says so), derives the "
    "differential equation of I(a) and solves it with independently verified initial values. "
    "Supported integrands: products of rational functions, powers (exponents free of x) and "
    "exponentials of rational functions, in the variable and the parameter. Reports a PARTIAL result "
    "(certificate or equation only) when the value cannot be established, and refuses sums of such "
    "terms, trigonometric functions, x**a, divergent integrals and poles inside the interval. A value "
    "is confirmed by numerical quadrature: call it 'checked numerically', never proved. Never invent "
    "an operator, certificate, equation or constant.",
    TelescopingArgs,
    run_creative_telescoping,
)


TOOLS["approximation"] = Tool(
    "approximation",
    "Approximate an expression or number by a simpler one in the regime the USER names: Taylor, Laurent (poles), "
    "asymptotic (large x), perturbation in a small parameter (also combinations such as v/c), several variables, "
    "leading behaviour, limits, Pade [m/n], Chebyshev, Legendre, Fourier (periodic), piecewise polynomials, "
    "continued fractions of a number, Euler-Maclaurin for a large sum, and a comparison of methods on an interval "
    "with an accuracy target. method `auto` chooses from what the user said. SymPy only proposes: a result is "
    "shown only if a check that does not use the route that built it agreed. Errors are measured on sampled points "
    "and are NOT bounds; an asymptotic expansion is not a convergent series. The interval, point, period, "
    "tolerance and degrees are the user's: pass them only if stated, otherwise the tool asks.",
    ApproximationArgs,
    run_approximation,
)

from .field_tools import FIELD_TOOLS  # noqa: E402

TOOLS.update((tool.name, tool) for tool in FIELD_TOOLS)


from minerva_engine import TransformInput  # noqa: E402

from .rv_transform_tools import run_random_variable_transform  # noqa: E402

TOOLS["random_variable_transform"] = Tool(
    "random_variable_transform",
    "Density of a function of continuous random variables: change_of_variables (Y = g(X), or two outputs from "
    "two variables), sum_independent, difference, order_statistic. Densities (numeric constants only, text "
    "syntax), supports, transforms, n and k are the USER's: never invent them. Set independent or iid only when "
    "the user said so. The density is numerically checked against quadrature (normalisation and CDF), never "
    "proved. Discrete or mixed laws and more than two variables are refused.",
    TransformInput,
    run_random_variable_transform,
)


from minerva_engine.finite_probability import FiniteProbabilityInput  # noqa: E402
from minerva_engine.solve_conditions import SolveConditionsInput  # noqa: E402
from minerva_engine.spin_multiplets import SpinMultipletsInput  # noqa: E402

from .small_tools import (  # noqa: E402
    run_finite_probability,
    run_solve_conditions,
    run_spin_multiplets,
)

TOOLS["spin_multiplets"] = Tool(
    "spin_multiplets",
    "Count the total-J multiplets n_J of distinguishable spins (a full tensor product). sites: each is a direct "
    "sum of spins repeated `copies` times; or give the weight counts N(m). Exchange symmetry is not handled.",
    SpinMultipletsInput,
    run_spin_multiplets,
)

TOOLS["finite_probability"] = Tool(
    "finite_probability",
    "Exact finite probability on the user's numbers. bayes_table: hypotheses, priors and likelihoods (or success "
    "probabilities with successes/trials or an S/F sequence), posterior and next-success predictive. "
    "random_pairing: people paired at random, type_a of one type. matching: fixed points of a random "
    "permutation. enumerate: independent draws (dice, coins, cards) with arithmetic conditions as event and "
    "given. Never invent priors or whether draws are replaced.",
    FiniteProbabilityInput,
    run_finite_probability,
)

TOOLS["solve_conditions"] = Tool(
    "solve_conditions",
    "Solve several equations for up to 5 unknowns at once (linear or small polynomial systems, parameters "
    "allowed), e.g. constants fixed by continuity and normalisation conditions. Solutions are substituted back; "
    "the result says whether the list is complete. side_conditions filter (a > 0).",
    SolveConditionsInput,
    run_solve_conditions,
)
