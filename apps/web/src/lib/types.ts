/** Types mirroring the Minerva API (see /docs on the API for the authoritative schema). */

export type Status =
  | "ok"
  | "unchanged"
  | "not_verified"
  | "conditions_not_satisfied"
  | "unsupported"
  | "parse_error"
  | "resource_limit"
  | "internal_error";

export type Assumption =
  | "real"
  | "positive"
  | "negative"
  | "nonnegative"
  | "nonpositive"
  | "nonzero"
  | "integer"
  | "rational";

export const ASSUMPTIONS: readonly Assumption[] = [
  "real",
  "positive",
  "negative",
  "nonnegative",
  "nonpositive",
  "nonzero",
  "integer",
  "rational",
];

export type Assumptions = Record<string, Assumption[]>;

export interface Verification {
  symbolic_zero: boolean;
  numeric_points_checked: number;
  numeric_points_agreed: number;
  /** The targeted probes were stopped by the time limit before their point cap (a loaded server): the check is
   * incomplete and did not pass (V-017). */
  probes_cut_short?: boolean;
  /** How the targeted probe search ended; absent on results stored before it was sent. */
  probe_outcome?: "not_run" | "completed" | "cap" | "cut_short" | "unsupported" | "found";
  passed: boolean;
  note: string;
}

export type SimplifyGoal = "simplify" | "expand" | "factor" | "rewrite";

/** One rewrite in a chain: a handbook identity (`kind: "rule"`) or a SymPy move (`"builtin"`). */
export interface TransformStep {
  kind: "rule" | "builtin";
  name: string;
  direction: "forward" | "reverse" | null;
  matched_latex: string | null;
  before_latex: string;
  after_latex: string;
  verification: Verification;
}

export interface TransformChain {
  result_latex: string;
  result_text: string;
  steps: TransformStep[];
  verification: Verification;
}

/** An identity that matches but whose conditions are not provable from the assumptions. Not applied. */
export interface BlockedMove {
  rule_id: string;
  direction: "forward" | "reverse";
  matched_latex: string;
  unmet_conditions: RuleCondition[];
}

export interface SimplifyResult {
  status: Status;
  input_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  verification: Verification | null;
  /** Points the result excludes that the input did not (e.g. `x \\neq 1`). */
  restrictions_latex?: string[];
  restrictions_complete?: boolean;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  // Present for results computed by the chain search; saved older results have none of these.
  goal?: SimplifyGoal;
  steps?: TransformStep[];
  alternatives?: TransformChain[];
  blocked?: BlockedMove[];
  entries?: Record<string, EntrySummary>;
  search_complete?: boolean;
}

export interface DiffVariable {
  name: string;
  order: number;
}

export const MAX_DERIVATIVE_ORDER = 10;

export interface DifferentiateResult {
  status: Status;
  input_latex: string | null;
  variables: DiffVariable[];
  total_order: number;
  notation_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  restrictions_latex?: string[];
  steps: { variable: string; order_so_far: number; latex: string }[];
  verification: {
    method: string;
    directions: ("real" | "imaginary")[];
    steps_checked: number;
    points_checked: number;
    points_agreed: number;
    passed: boolean;
    note: string;
  } | null;
  /** Total derivatives only. Optional for results saved before these fields existed. */
  on_motion_latex?: string | null;
  zero_on_motion?: boolean | null;
  symbolic_zero_on_motion?: boolean | null;
  definitions_used?: string[];
  notes: string[];
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
}

export const MAX_SERIES_ORDER = 12;

export interface SeriesResult {
  status: Status;
  input_latex: string | null;
  variable: string | null;
  point_latex: string | null;
  order: number;
  result_latex: string | null;
  result_text: string | null;
  remainder_latex: string | null;
  terms: { power: number; coefficient_latex: string }[];
  verification: {
    coefficient_method: string;
    remainder_method: string;
    directions: ("real" | "imaginary")[];
    parameter_sets_checked: number;
    coefficients_passed: boolean;
    remainder_passed: boolean;
    radius: number | null;
    passed: boolean;
    note: string;
  } | null;
  measured_errors: { distance: number; absolute_error: string; relative_error: string | null }[];
  notes: string[];
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
}
export type IntegrationTechnique =
  | "direct"
  | "substitution"
  | "parts"
  | "trigonometric"
  | "partial_fractions"
  | "parity"
  | "reflection"
  | "frullani"
  | "schwinger"
  | "parameter_differentiation"
  | "numerical";

/** How an integral was reached: the technique, its steps, what else was suggested and tried. */
export interface StrategyReport {
  technique: IntegrationTechnique | null;
  why: string | null;
  steps: { what: string; latex: string }[];
  suggestions: { technique: IntegrationTechnique; why: string }[];
  attempts: { technique: IntegrationTechnique; outcome: string; detail: string }[];
  verification: "proved" | "numerically_checked" | "numeric_estimate" | "none";
  candidates_rejected: number;
  conditions_latex: string[];
  note: string;
}

export type ConvergenceVerdict =
  | "converges_absolutely"
  | "converges_conditionally"
  | "diverges"
  | "pv_only"
  | "conditional"
  | "not_verified";

/** What was established about the convergence of an improper integral, per singular point or end. */
export interface ImproperReport {
  requested_kind: "ordinary" | "improper" | "principal_value" | null;
  verdict: ConvergenceVerdict;
  ordinary_verdict: ConvergenceVerdict | null;
  condition_latex: string | null;
  points: {
    location_latex: string;
    role: "lower_end" | "upper_end" | "interior" | "minus_infinity" | "plus_infinity";
    verdict: ConvergenceVerdict;
    leading_latex: string | null;
    test: string;
  }[];
  reason_code: string | null;
  reason: string;
  method: string;
}

export interface IntegrateResult {
  status: Status;
  input_latex: string | null;
  variable: string | null;
  definite: boolean;
  lower_latex: string | null;
  upper_latex: string | null;
  numeric: string | null;
  conditions_latex: string[];
  quadrature: {
    method: string;
    points_checked: number;
    points_agreed: number;
    passed: boolean;
    note: string;
  } | null;
  notation_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  verification: {
    method: string;
    directions: ("real" | "imaginary")[];
    steps_checked: number;
    branches_checked: number;
    points_checked: number;
    points_agreed: number;
    passed: boolean;
    symbolic_zero: boolean | null;
    note: string;
  } | null;
  notes: string[];
  message: string;
  duration_ms: number;
  result_kind?: "closed_form" | "numeric" | "representation";
  numeric_error?: string | null;
  strategy?: StrategyReport | null;
  calculation_id?: string | null;
  /** Differentiation under the integral sign: the parameter, the Leibniz parts and their check. */
  parameter?: string | null;
  representation_latex?: string | null;
  leibniz?: LeibnizReport | null;
  /** Improper integrals: the verdict, and what the number is (a principal value is never the integral). */
  integral_kind?: "ordinary" | "improper" | "principal_value" | null;
  improper?: ImproperReport | null;
  claimed_latex?: string | null;
  claim_verdict?: "confirmed" | "differs" | "not_confirmed" | null;
}

export interface LeibnizReport {
  parameter: string;
  upper_term_latex: string;
  lower_term_latex: string;
  integral_latex: string;
  integral_evaluated: boolean;
  integral_value_latex: string | null;
  established: string[];
  verification: {
    method: string;
    points_checked: number;
    points_agreed: number;
    passed: boolean;
    note: string;
  };
}

export type MatrixAction =
  | "evaluate"
  | "simplify"
  | "differentiate"
  | "integrate"
  | "evolve"
  | "gradient"
  | "jacobian"
  | "hessian"
  | "identity";

/** The actions that read the plain-text syntax (transpose(x), inv(S), tr(A*X), logdet(S)). */
export const GRADIENT_ACTIONS: readonly MatrixAction[] = ["gradient", "jacobian", "hessian"];
export type MatrixResultKind =
  | "explicit"
  | "expression"
  | "equation"
  | "representation"
  | "numeric"
  | "gradient"
  | "jacobian"
  | "hessian"
  | "identity";

/** A declared matrix: a size (abstract) or explicit entries (LaTeX expressions). */
export interface MatrixDecl {
  name: string;
  rows?: number | null;
  cols?: number | null;
  entries?: string[][] | null;
  /** The variable this matrix is a function of, A(t); absent for a constant matrix. */
  depends_on?: string | null;
  /** Declared by the user: a derivative with respect to it is then taken within the symmetric matrices. */
  symmetric?: boolean;
  /** Symmetric positive definite (implies symmetric and invertible). */
  positive_definite?: boolean;
  /** An abstract square matrix that is the identity, diagonal or orthogonal (action identity only). */
  structure?: "identity" | "diagonal" | "orthogonal" | null;
}

export interface MatrixRequest {
  matrices: MatrixDecl[];
  commuting: [string, string][];
  invertible: string[];
  /** Time-dependent matrices declared to commute with themselves at all times. */
  self_commuting?: string[];
  action: MatrixAction;
  variable: string | null;
  lower: string | null;
  upper: string | null;
}

/** What kind of derivative a gradient, Jacobian or Hessian result is. Always over the reals. */
export interface MatrixDerivative {
  kind: "gradient" | "jacobian" | "hessian";
  variable_shape: [number, number];
  result_shape: [number, number];
  layout: "shape_of_variable" | "numerator";
  field: "real";
  constraint: "none" | "symmetric" | "positive_definite";
  convention: "unconstrained" | "symmetric_frobenius";
  alternatives: {
    convention: "symmetric_entrywise";
    latex: string;
    text: string;
    points_checked: number;
    points_agreed: number;
    note: string;
  }[];
}

export interface MatrixStep {
  method: string;
  title: string;
  before_latex: string | null;
  after_latex: string | null;
  note: string;
}

export interface MatrixBlocked {
  method: string;
  title: string;
  needs: string;
  latex: string | null;
}

export interface MatrixVerification {
  method: string;
  points_checked: number;
  points_agreed: number;
  passed: boolean;
  symbolic_zero: boolean | null;
  symbolic_method: string;
  note: string;
}

export type MatrixSource = "not_used" | "declared" | "from_entries" | "mixed";

/** How a result was reached. Contains no names, entries, expressions or bounds. */
export interface MatrixDiagnostics {
  trace_id: string | null;
  method: string | null;
  methods_tried: { id: string; outcome: "selected" | "blocked" | "unsupported" | "no_match" }[];
  dimensions: [number, number][];
  matrices: number;
  explicit: number;
  time_dependent: number;
  commutation: MatrixSource;
  invertibility: MatrixSource;
  stages: { name: string; ms: number }[];
  digits: number | null;
  tolerance: number | null;
  max_residual: number | null;
  points_checked: number;
  points_agreed: number;
  verification: string;
  fallbacks: string[];
  failure_reason: string | null;
}

export interface MatrixCalculusResult {
  status: Status;
  /** A code for a refusal (invertibility_not_declared, non_scalar_gradient, ...). */
  reason?: string | null;
  /** Gradient, Jacobian, Hessian: the result in the plain-text syntax (it reads back). */
  result_text?: string | null;
  derivative?: MatrixDerivative | null;
  action: MatrixAction | null;
  input_latex: string | null;
  structure: string;
  features: string[];
  method: string | null;
  method_title: string | null;
  result_kind: MatrixResultKind | null;
  result_latex: string | null;
  result_entries: string[][] | null;
  equation_latex: string | null;
  evaluated: boolean;
  assumptions_used: string[];
  steps: MatrixStep[];
  blocked: MatrixBlocked[];
  verification: MatrixVerification | null;
  notes: string[];
  message: string;
  duration_ms: number;
  diagnostics?: MatrixDiagnostics | null;
  calculation_id?: string | null;
  /** Only in saved history items: the declarations the result was computed from. */
  request?: MatrixRequest;
}

export type DistributionAction = "simplify" | "integrate" | "differentiate";
export type DistributionEndpoint = "half" | "include" | "exclude";
export type DistributionReason =
  | "unsupported_distribution"
  | "singular_root"
  | "assumptions_insufficient"
  | "verification_failed"
  | "integration_domain_ambiguous"
  | "notation_unconfirmed"
  | "resource_limit"
  | "parse_error";

/** Names that may be a Dirac delta or a step function; ordinary symbols unless the user says so. */
export type DistributionNotationName = "delta" | "theta" | "Theta";
export type DistributionReading = "dirac_delta" | "heaviside" | "symbol";
export type DistributionNotation = Partial<Record<DistributionNotationName, DistributionReading>>;

export interface DistributionQuestion {
  name: DistributionNotationName;
  candidate: "dirac_delta" | "heaviside";
}

export interface DistributionRequest {
  action: DistributionAction;
  variable: string;
  lower: string | null;
  upper: string | null;
  endpoint: DistributionEndpoint | null;
  /** What the user answered to "is that a Dirac delta?"; never set by Minerva or the model. */
  notation?: DistributionNotation;
}

/** What a chat card posts back: the whole call, with the user's answer. */
export interface DistributionAnswer extends DistributionRequest {
  latex: string;
  assumptions: Assumptions;
}

export interface DistributionCondition {
  latex: string;
  established: boolean;
  how: string;
}

export interface DistributionStep {
  entry_id: string;
  title: string;
  before_latex: string;
  after_latex: string;
  conditions: DistributionCondition[];
}

export interface DistributionVerification {
  method: string;
  test_functions: string[];
  pairings_checked: number;
  pairings_agreed: number;
  parameter_samples: number;
  widths: number[];
  convergence_observed: boolean;
  conditions_established: boolean;
  passed: boolean;
  note: string;
}

export interface DistributionResult {
  status: Status;
  action: DistributionAction | null;
  reason: DistributionReason | null;
  input_latex: string | null;
  variable: string | null;
  lower_latex: string | null;
  upper_latex: string | null;
  endpoint: DistributionEndpoint | null;
  /** Names the user has to answer for (reason `notation_unconfirmed`), and the readings applied. */
  questions?: DistributionQuestion[];
  notation?: DistributionNotation;
  result_latex: string | null;
  result_text: string | null;
  equality: "distributional" | "value" | null;
  steps: DistributionStep[];
  blocked: { entry_id: string; reason: DistributionReason; detail: string }[];
  verification: DistributionVerification | null;
  diagnostics: {
    reason: DistributionReason | null;
    events: {
      stage: string;
      status: "ok" | "failed";
      duration_ms: number;
      reason: string | null;
    }[];
  };
  notes: string[];
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  /** Only in saved history items: the request the result was computed from. */
  request?: DistributionRequest;
}

export type Applicability = "applicable" | "conditions_not_satisfied" | "not_verified" | "no_match";

export interface RuleCondition {
  bound_latex?: string | null;
  symbol?: string | null;
  variable: string;
  assumption: Assumption;
}

export interface RuleApplication {
  rule_id: string;
  applicability: Applicability;
  matched_subexpression_latex: string | null;
  rewritten_latex: string | null;
  unmet_conditions: RuleCondition[];
  verification: Verification | null;
  restrictions_latex?: string[];
  restrictions_complete?: boolean;
  message: string;
}

export interface Reference {
  source: string;
  locator?: string | null;
  url?: string | null;
}

export type Verified =
  "symbolic" | "numeric" | "structural" | "dimensional" | "distributional" | "stated";

export interface EntrySummary {
  id: string;
  title: string;
  kind: string;
  chapter: string;
  statement_latex: string;
  validity: string;
  verification: Verified;
  reference: Reference | null;
}

export interface IdentityMatch {
  entry: EntrySummary;
  application: RuleApplication;
}

export interface IdentitiesResult {
  status: Status;
  input_latex: string | null;
  message: string;
  matches: IdentityMatch[];
  candidates_considered: number;
  duration_ms: number;
  calculation_id?: string | null;
}

/** One handbook identity applied to an expression (recomputed and verified by the server). */
export interface ApplyIdentityResult {
  status: Status;
  input_latex: string | null;
  rule_id: string;
  entry: EntrySummary;
  matched_subexpression_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  unmet_conditions: RuleCondition[];
  verification: Verification | null;
  restrictions_latex?: string[];
  restrictions_complete?: boolean;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
}

/** What a controlled step did and why it ended as it did: durations, counts and codes only. */
export interface Diagnostics {
  parse_ms: number;
  candidates_ms: number;
  transform_ms: number;
  verify_ms: number;
  candidates: number;
  rejected: Record<string, number>;
  verification_method: string;
  verification_outcome: "passed" | "failed" | "not_run";
  symbolic_zero: boolean;
  restrictions_outcome: string;
  assumptions_declared: number;
  premises: number;
  /** Only with the local debug setting: rejected candidates, which may contain expressions. */
  detail: string[];
}

/** A relation the user supplied. Minerva does not check it: results that use it are conditional. */
export interface Premise {
  latex: string;
  text: string;
}

export interface StepRecord {
  action: "substitute" | "builtin" | "rule" | "replace" | "collect" | "peel" | "polynomial";
  name: string;
  direction: "forward" | "reverse" | null;
  matched_latex: string | null;
  before_latex: string;
  after_latex: string;
  /** A substitution before the arithmetic done on construction: x^2 + (1 - x^2). */
  display_latex: string | null;
  evidence: "identity" | "conditional";
  given: string[];
  conditions_latex: string[];
  verification: Verification | null;
  note: string;
}

/** A part of an expression that can be chosen for a step. */
export interface Subterm {
  index: number;
  path: number[];
  args: number[] | null;
  latex: string;
  text: string;
  highlight_latex: string;
  occurrence: number;
  occurrences: number;
  blocked: boolean;
}

/** Substitute, rewrite one part, or the list of parts that can be chosen. */
export interface StepResult {
  status: Status;
  operation: "rewrite" | "substitute" | "subterms";
  input_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  steps: StepRecord[];
  evidence: "identity" | "conditional";
  given: Premise[];
  verification: Verification | null;
  restrictions_latex: string[];
  restrictions_complete: boolean;
  conditions_latex: string[];
  unmet_conditions: RuleCondition[];
  reason: string | null;
  order_dependent: boolean | null;
  subterms: Subterm[];
  truncated: boolean;
  diagnostics: Diagnostics;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  entry?: EntrySummary | null;
  /** What was asked, saved with the step so a reload shows it. */
  request?: Record<string, unknown>;
}

export interface Solution {
  latex: string;
  text: string;
  equation_text: string;
  conditions_latex: string[];
  branch: string;
  verification: Verification | null;
}

/** The solutions of an equation for one variable, with the conditions under which each holds. */
export interface IsolateResult {
  status: Status;
  equation_latex: string | null;
  variable: string | null;
  method: "inversion" | "polynomial" | null;
  steps: StepRecord[];
  solutions: Solution[];
  conditions_latex: string[];
  excluded_latex: string[];
  exceptional: string[];
  verification: Verification | null;
  complete: boolean;
  completeness_note: string;
  assumption_note: string;
  reason: string | null;
  diagnostics: Diagnostics;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  request?: Record<string, unknown>;
}

export type Operation =
  | "sums"
  | "expectation"
  | "statistical_model"
  | "simplify"
  | "identities"
  | "differentiate"
  | "series"
  | "integrate"
  | "apply_identity"
  | "matrix_calculus"
  | "geometry"
  | "vector"
  | "variation"
  | "approximation"
  | "distribution"
  | "ode_analyze"
  | "ode_solve_symbolic"
  | "ode_solve_numerical"
  | "statmech"
  | "rewrite"
  | "substitute"
  | "isolate";

export interface HistoryItem {
  id: string;
  operation: Operation;
  input: string;
  format: "latex" | "text";
  assumptions: Assumptions;
  status: Status;
  result: SimplifyResult | IdentitiesResult | ApplyIdentityResult | StepResult | IsolateResult;
  created_at: string;
  derivation_id?: string | null;
  parent_id?: string | null;
}

export interface DerivationSummary {
  id: string;
  updated_at: string;
  steps: number;
  first_input: string | null;
  first_format: "latex" | "text" | null;
}

export interface Derivation {
  id: string;
  updated_at: string;
  steps: HistoryItem[];
}

export interface User {
  id: string;
  email: string;
}

export interface EntryOut extends EntrySummary {
  section: string | null;
  tags: string[];
  keywords: string[];
  symbols: { name: string; meaning: string; unit: string | null }[];
  constant: { value: string; uncertainty: string | null; unit: string } | null;
  notes: string;
  applicable_as_rule: boolean;
  conditions: RuleCondition[];
}

export interface TocChapter {
  id: string;
  book: "mathematics" | "physics";
  title: string;
  summary: string;
  entry_count: number;
  sections: { id: string; title: string; entry_count: number }[];
}

// --- differential geometry ------------------------------------------------------------------

export type GeometryQuantity =
  | "inverse_metric"
  | "determinant"
  | "christoffel"
  | "riemann"
  | "ricci"
  | "ricci_scalar"
  | "einstein"
  | "kretschmann"
  | "ricci_squared"
  | "geodesics"
  | "covariant_derivative"
  | "raise_index"
  | "lower_index"
  | "exterior_derivative"
  | "antisymmetric_divergence"
  | "field_invariant"
  | "hodge_dual"
  | "killing_vectors"
  | "geodesic_constants";

export type GeometryVariance = "up" | "down";

export interface GeometryFunction {
  name: string;
  args: string[];
}

export interface GeometryTensor {
  variance: GeometryVariance[];
  components: string[];
}

/** The whole geometric problem. It is sent with every request: nothing is remembered server-side. */
export interface GeometryRequest {
  coordinates: string[];
  metric: string[][];
  format?: "latex" | "text" | "auto";
  assumptions: Assumptions;
  functions: GeometryFunction[];
  quantities: GeometryQuantity[];
  tensor: GeometryTensor | null;
  tensor_index: number;
}

export interface GeometryComponent {
  indices: number[];
  label_latex: string;
  latex: string;
  text: string;
  /** Where a conserved charge of the geodesics comes from (`geodesic_constants` rows only). */
  origin?:
    | "cyclic coordinate"
    | "Killing vector"
    | "quadratic combination of Killing charges"
    | "normalisation"
    | null;
}

/** What the Killing search covered: the families searched and not, and what the count means. */
export interface KillingSummary {
  count: number;
  bound: number;
  complete: boolean;
  searched: string[];
  not_searched: string[];
  largest_system: number;
  quadratic_rule: string;
}

export interface GeometryCheck {
  name: string;
  kind: "numeric" | "symbolic";
  passed: boolean | null;
  points_checked: number;
  points_agreed: number;
  note: string;
}

export interface GeometryVerification {
  method: string;
  numeric_passed: boolean;
  symbolic_zero: boolean | null;
  checks: GeometryCheck[];
  note: string;
}

export interface GeometryQuantityResult {
  kind: GeometryQuantity;
  status: Status;
  title: string;
  variance: GeometryVariance[];
  components: GeometryComponent[];
  all_zero: boolean;
  scalar_latex: string | null;
  scalar_text: string | null;
  symmetry_note: string;
  verification: GeometryVerification | null;
  notes: string[];
  message: string;
  killing?: KillingSummary | null;
}

export interface GeometryStage {
  stage: string;
  duration_ms: number;
  ops: number | null;
  components: number | null;
  status: "ok" | "failed" | "skipped";
  failure: string | null;
}

export interface GeometryResult {
  status: Status;
  dimension: number;
  coordinates_latex: string[];
  metric_latex: string | null;
  signature: string | null;
  signature_note: string;
  conventions: string[];
  assumptions_used: string[];
  restrictions_latex: string[];
  restrictions_complete: boolean;
  quantities: GeometryQuantityResult[];
  diagnostics: GeometryStage[];
  peak_memory_mb: number | null;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  /** Under format auto, when entries were read in different syntaxes: the parser of each metric entry. */
  cell_syntax?: ("latex" | "text")[][] | null;
  tensor_syntax?: ("latex" | "text")[] | null;
}

// --- vector calculus ------------------------------------------------------------------------

export type VectorCoordinates = "cartesian" | "cylindrical" | "spherical";
export type VectorAction =
  | "evaluate"
  | "jacobian"
  | "convert"
  | "identities"
  | "apply_identity"
  | "substitute"
  | "apply"
  | "derive"
  | "em_derive"
  | "em_compute"
  | "integrate"
  | "distributional";

export interface VectorFieldDecl {
  name: string;
  kind: "scalar" | "vector";
  /** Explicit components in text syntax (1 for a scalar, 3 for a vector); absent: an arbitrary field. */
  components?: string[] | null;
  depends_on?: string[] | null;
  /** What the USER declared; never added by Minerva. */
  smoothness?: "c1" | "c2" | "smooth" | null;
}

/** The whole vector problem. It is sent with every request: nothing is remembered server-side. */
export interface VectorRequest {
  expression: string;
  format?: "latex" | "text";
  coordinates: VectorCoordinates;
  fields: VectorFieldDecl[];
  constants: string[];
  assumptions: Assumptions;
  action: VectorAction;
  inverse_power_extension?: "analytic_finite_part" | null;
  to?: VectorCoordinates | null;
  /** Controlled steps: the identity, the part it acts on, and the USER's premises. */
  rule_id?: string | null;
  path?: number[] | null;
  reverse?: boolean;
  premises?: { equation: string; label?: string | null }[];
  premise?: number | null;
  operator?: "grad" | "div" | "curl" | "lap" | "dt" | null;
  target?: string | null;
  /** The named electromagnetic derivation (em_derive) and the handbook equations the USER adopted. */
  template?: string | null;
  premise_ids?: string[];
  /** Integrals: the domain is always the user's. */
  integral?: VectorIntegralKind | null;
  curve?: { q: string[]; parameter: VectorParam } | null;
  surface?: { q: string[]; u: VectorParam; v: VectorParam } | null;
  region?: { bounds: [string, string][] } | null;
}

export type VectorIntegralKind =
  | "line"
  | "line_scalar"
  | "flux"
  | "volume"
  | "gradient_theorem"
  | "divergence_theorem"
  | "stokes_theorem";

export interface VectorParam {
  name: string;
  lower: string;
  upper: string;
}

export interface VectorIntegralValue {
  label: string;
  latex: string | null;
  text: string | null;
  numeric: string | null;
  exact: boolean;
  quadrature_error: number | null;
  agreed: boolean | null;
  points: number;
}

/** `established`: by construction; `checked`: a finite scan found no violation (never a proof). */
export interface VectorHypothesis {
  text: string;
  status: "established" | "checked" | "not_established";
  note: string;
}

export interface VectorIntegralResult {
  kind: VectorIntegralKind;
  values: VectorIntegralValue[];
  theorem: string | null;
  holds: boolean | null;
  hypotheses: VectorHypothesis[];
  orientation: string;
  method: "symbolic" | "numerical";
}

export interface VectorBlocked {
  needs: "c2" | "smooth";
  fields: string[];
  note: string;
}

export interface VectorCheck {
  name: string;
  passed: boolean | null;
  note: string;
}

export interface VectorVerification {
  method: string;
  numeric_passed: boolean;
  points_checked: number;
  points_agreed: number;
  points_skipped: number;
  max_residual: number | null;
  /** Null: no independent symbolic route was run. Numerical agreement is evidence, not proof. */
  symbolic_zero: boolean | null;
  checks: VectorCheck[];
  note: string;
}

/** "identity": holds under the declared smoothness; "conditional": only given the premises named. */
export type VectorStepEvidence = "identity" | "conditional";

export interface VectorStep {
  action: VectorAction;
  title: string;
  before_latex: string;
  after_latex: string;
  rule_id: string | null;
  reverse: boolean;
  path: number[];
  part_latex: string | null;
  evidence: VectorStepEvidence;
  given: string[];
  needs: string[];
  verification: VectorVerification | null;
  symbolic_zero: boolean | null;
  /** Which route of an electromagnetic derivation (0-based). */
  chain?: number | null;
}

/** A derived statement evaluated on exact solutions of its premises: consistency evidence only. */
export interface VectorModelCheck {
  status: "passed" | "failed" | "not_run";
  kind: string;
  models: number;
  points: number;
  max_residual: number | null;
  note: string;
}

export interface VectorApplicable {
  rule_id: string;
  reverse: boolean;
  path: number[];
  part_latex: string;
  result_latex: string;
  needs: string[];
  blocked: boolean;
  note: string;
}

export interface VectorEMItem {
  label: string;
  latex: string | null;
  numeric: string | null;
  note: string;
}

export interface VectorEMComputation {
  kind: "field" | "multipole" | "boundary_value" | "check_solution" | "integral_law";
  items: VectorEMItem[];
  method: string;
  checks: string[];
  approximate: boolean;
  units: string;
  series_terms: number | null;
  agreement: number | null;
  holds: boolean | null;
}

export interface VectorSingularStep {
  title: string;
  latex: string;
  /** established: an exact computation or a theorem applied; checked: numerical agreement (not a proof). */
  status: "established" | "checked" | "not_established";
  note: string;
}

export interface VectorWeakPairing {
  label: string;
  test_function_latex: string;
  expected: number;
  measured: number;
  error: number;
  passed: boolean;
}

export interface VectorRegularisation {
  eps: number;
  value: number;
  expected: number;
  error: number;
}

export interface VectorSingularClaim {
  latex: string;
  holds: boolean;
  reason:
    | "agrees"
    | "no_delta_term"
    | "different_regular_part"
    | "different_strength"
    | "different_source"
    | "not_readable";
  note: string;
}

/** The distributional divergence or Laplacian of a point-source Coulomb kernel, with its evidence. */
export interface VectorSingular {
  family: "divergence" | "laplacian";
  classical_latex: string;
  classical_domain_latex: string;
  distributional_latex: string;
  strength_latex: string;
  source_latex: string;
  support: string;
  derivation: VectorSingularStep[];
  flux_latex: string;
  weak_checks: VectorWeakPairing[];
  flux_checks: VectorWeakPairing[];
  regularisation: VectorRegularisation[];
  /** `derived` is not `proved`: every hypothesis exact and every independent pairing agreed. */
  proof_status: "derived" | "not_established";
  scope: string;
  unresolved: string[];
  claim: VectorSingularClaim | null;
}

export interface VectorResult {
  status: Status;
  message: string;
  action: VectorAction;
  coordinates: string;
  to: string | null;
  result_kind: "scalar" | "vector" | "matrix" | null;
  input_latex: string;
  result_latex: string | null;
  intermediates?: {
    input_latex: string;
    result_latex: string;
    restrictions_latex: string[];
    restrictions_complete: boolean;
    points_agreed: number;
  }[];
  result_text: string | null;
  components_latex: string[];
  components_text: string[];
  basis_latex: string[];
  scale_factors_latex: string[];
  determinant_latex: string | null;
  verification: VectorVerification | null;
  conventions: string[];
  assumptions_used: string[];
  restrictions_latex: string[];
  restrictions_complete: boolean;
  blocked: VectorBlocked[];
  undeclared: string[];
  steps: VectorStep[];
  applicable: VectorApplicable[];
  evidence: VectorStepEvidence | null;
  given: string[];
  search_complete: boolean | null;
  equations_latex?: string[];
  needs_premises?: string[];
  model_check?: VectorModelCheck | null;
  derivation?: string | null;
  integral?: VectorIntegralResult | null;
  em?: VectorEMComputation | null;
  singular?: VectorSingular | null;
  charge_density_latex?: string | null;
  /** The classical value hides a point source: use the distributional action. */
  singular_hint?: "point_source" | null;
  duration_ms: number;
  calculation_id?: string | null;
}

// ---- sums, expectations and statistical models -------------------------------------------------

export type SumsAction =
  | "expand"
  | "evaluate_constant"
  | "factor"
  | "log_of_product"
  | "differentiate"
  | "check"
  | "combine_exponentials";
export type ExpectationAction = "expand" | "to_moments" | "check";
export type StatAction =
  "moments" | "mgf" | "log_likelihood" | "score" | "mle" | "fisher_information" | "posterior";

/** A condition a result holds under, and whether the declarations establish it or it is assumed. */
export interface ResultCondition {
  latex: string;
  established: boolean;
  how: string;
}

export interface StatStep {
  title: string;
  before_latex: string;
  after_latex: string;
  after_text: string;
  evidence: "definition" | "identity" | "conditional";
}

/** Evidence from explicit instances: several sizes, an independent symbol for every element. */
export interface InstanceVerification {
  sizes: Record<string, number>[];
  instances_checked: number;
  instances_agreed: number;
  exact_zero_instances: number;
  method?: string;
  general_symbolic_zero: boolean | null;
  passed: boolean;
  note: string;
}

export interface SumsResult {
  status: Status;
  action: SumsAction;
  reason: string | null;
  input_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  steps: StatStep[];
  verification: InstanceVerification | null;
  derivative_verification: {
    passed: boolean;
    points_checked: number;
    points_agreed: number;
  } | null;
  conditions: ResultCondition[];
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  /** Only in saved history items. */
  request?: SumsRequest;
}

export interface SumsRequest {
  action: SumsAction;
  variable?: string | null;
  candidate?: Record<string, string> | null;
}

export interface PmfVerification {
  sizes: Record<string, number>[];
  models_checked: number;
  models_agreed: number;
  exact_zero_models: number;
  passed: boolean;
  note: string;
}

export interface ExpectationResult {
  status: Status;
  action: ExpectationAction;
  reason: string | null;
  input_latex: string | null;
  result_latex: string | null;
  result_text: string | null;
  evidence: "identity" | "conditional" | null;
  given: string[];
  steps: StatStep[];
  verification: PmfVerification | null;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  request?: ExpectationRequest;
}

export interface ExpectationRequest {
  random: string[];
  independent: string[][];
  action: ExpectationAction;
  candidate?: Record<string, string> | null;
}

export type StatOptimum = "global" | "local" | "stationary_only";

export interface StatEstimate {
  parameter: string;
  latex: string;
  text: string;
  optimum: StatOptimum | null;
  optimum_evidence: "proved" | "measured" | null;
  admissible_if: ResultCondition[];
}

export interface StatCheck {
  kind: string;
  method: string;
  points_checked: number;
  points_agreed: number;
  passed: boolean;
  note: string;
}

export interface StatModelRequest {
  family: string;
  parametrization?: string | null;
  parameters: Record<string, string>;
  observation?: string | null;
  sample_size?: string | null;
  iid?: boolean | null;
  estimate: string[];
  action: StatAction;
  prior?: {
    family: string;
    parametrization?: string | null;
    parameters: Record<string, string>;
  } | null;
  data?: string[] | null;
  candidate?: Record<string, string> | null;
  assumptions: Assumptions;
}

export interface StatModelResult {
  status: Status;
  action: StatAction | "pgf";
  reason: string | null;
  steps: StatStep[];
  moments: Record<string, string>;
  moments_latex: Record<string, string>;
  expressions: Record<string, string>;
  expressions_latex: Record<string, string>;
  estimates: StatEstimate[];
  matrix_text: string[][] | null;
  matrix_latex: string[][] | null;
  posterior: {
    family: string;
    parameter?: string | null;
    density_latex?: string | null;
    support_latex?: string | null;
    marginals?: {
      parameter: string;
      family: string;
      density_latex: string;
      support_latex: string;
    }[];
    parameters: Record<string, string>;
    parameters_latex: Record<string, string>;
    dropped_factors_latex: string[];
  } | null;
  checks: StatCheck[];
  premises: string[];
  conditions: ResultCondition[];
  evidence: "identity" | "conditional" | null;
  message: string;
  duration_ms: number;
  calculation_id?: string | null;
  request?: StatModelRequest;
}
