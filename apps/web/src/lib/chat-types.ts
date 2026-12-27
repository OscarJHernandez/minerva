import type {
  DifferentiateResult,
  SeriesResult,
  EntrySummary,
  IdentitiesResult,
  GeometryRequest,
  GeometryResult,
  DistributionAnswer,
  DistributionResult,
  ExpectationResult,
  IntegrateResult,
  IsolateResult,
  MatrixCalculusResult,
  MatrixRequest,
  SimplifyResult,
  StatModelResult,
  Status,
  StepResult,
  VectorRequest,
  VectorResult,
  SumsResult,
  Verification,
} from "./types";
import type { OdeAnalysis, OdeInput, OdeNumericReport, OdeSolution } from "./ode-types";
import type { FunctionalRequest, VariationReport } from "./variation-types";
import type { StatAnswers, StatMechResult, StatToolArgs } from "./statmech-types";
import type { ApproximationReport, ApproximationToolArgs } from "./approximation-types";
import type { TelescopingResult } from "./telescoping-types";
import type { NumericProvenance, NumericResult } from "./numeric-types";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "./complex-plane-types";
import type { PlotProvenance, PlotResult, PlotToolArgs } from "./plot-types";

/** Who chose the numbers of a numerical run (`motion`, `ode_numeric`). */
export type ValuesChosenBy = "user" | "assistant_delegated" | "assistant";

/** Why the bivariate Normal operation refused (`MvnReason` of the engine): a closed list. */
export type MvnReason =
  | "independence_not_declared"
  | "sample_size_invalid"
  | "sample_index_unavailable"
  | "dimension_unsupported"
  | "not_symmetric"
  | "not_positive_definite"
  | "singular_covariance"
  | "map_singular"
  | "variables_missing"
  | "index_invalid"
  | "parse_error"
  | "verification_failed"
  | "resource_limit";

export interface MvnCheck {
  kind: "normalisation" | "moments" | "marginal" | "conditional" | "affine" | "iid_likelihood";
  method: string;
  points_checked: number;
  points_agreed: number;
  passed: boolean;
  note: string;
}

/** `multivariate_normal`: the distribution the result describes, shown only if quadrature of it agreed. */
export interface MvnResult {
  status: Status;
  action: "density" | "moments" | "marginal" | "conditional" | "affine" | "iid_likelihood";
  reason: MvnReason | null;
  message: string;
  variables: string[];
  mean_text: string[];
  mean_latex: string[];
  covariance_text: string[][];
  covariance_latex: string[][];
  density_text: string;
  density_latex: string;
  likelihood_latex?: string;
  log_likelihood_latex?: string;
  correlation_text: string;
  correlation_latex: string;
  /** The model as read, so a follow-up re-sends exactly it. */
  input_mean_text: string[];
  input_covariance_text: string[][];
  checks: MvnCheck[];
  conditions: { latex: string; established: boolean; how: string }[];
  premises: string[];
  evidence: "identity" | "conditional" | null;
  duration_ms: number;
}

/** Who wrote the mean and covariance of a `multivariate_normal` call (a label, never a refusal). */
export interface MvnProvenance {
  who: ValuesChosenBy;
  /** The entries no message of the user wrote. */
  values: string[];
  label: string | null;
}

export interface ExpansionReport {
  status: Status;
  lagrangian_latex: string | null;
  coordinates: string[];
  equilibrium: { name: string; latex: string; name_latex: string }[];
  order: number;
  equilibrium_verification: {
    symbolic_zero: boolean;
    numeric_points_checked: number;
    numeric_points_agreed: number;
    passed: boolean;
    note: string;
  } | null;
  /** At a refused point: each coordinate's acceleration there at zero velocity. Absent in older cards. */
  accelerations_at_point?: { name: string; latex: string; name_latex: string }[];
  equations: {
    coordinate: string;
    full_latex: string;
    terms: { degree: number; latex: string }[];
    verification: SeriesResult["verification"];
  }[];
  stiffness_latex: string | null;
  velocity_latex: string | null;
  characteristic_latex: string | null;
  modes: {
    omega_squared_latex: string;
    sign: "positive" | "negative" | "zero" | "unknown";
    omega_latex: string | null;
    multiplicity: number;
    eigenvector_latex: string | null;
    verified: boolean;
  }[];
  notes: string[];
  message: string;
  duration_ms: number;
}

export interface PerturbationReport {
  status: Status;
  lagrangian_latex: string | null;
  coordinates: string[];
  equilibrium: { name: string; latex: string; name_latex: string }[];
  mode: "parameter" | "amplitude" | null;
  parameters: string[];
  small_latex: string | null;
  amplitude_latex: string | null;
  order: number;
  linear_frequency_latex: string | null;
  frequency_latex: string | null;
  period_ratio_latex: string | null;
  solution_latex: string | null;
  orders: { order: number; frequency_latex: string | null; shape_latex: string }[];
  verification: {
    residual_method: string;
    residual_passed: boolean;
    parameter_sets_checked: number;
    initial_conditions_passed: boolean;
    bounded: boolean;
    passed: boolean;
    note: string;
  } | null;
  comparison: {
    status: Status;
    message: string;
    epsilon: number;
    predicted_order: number;
    t: number[];
    numerical: number[];
    perturbative: number[];
    max_error: number | null;
    max_error_half: number | null;
    observed_order: number | null;
    scaling: string;
    notes: string[];
  } | null;
  notes: string[];
  message: string;
  duration_ms: number;
}

/**
 * The radial effective potential of geodesics (`effective_potential`): `result_latex` (the radial equation) is the
 * single result; `V_eff` and the held momenta are numbered rows (names only).
 */
export interface EffectivePotentialReport {
  status: Status;
  reason: string | null;
  reading?: InputReading | null;
  coordinates: string[];
  cyclic: string[];
  radial: string;
  fixed: string[];
  time: string;
  metric_latex: string | null;
  lagrangian_latex: string | null;
  normalisation_latex: string | null;
  held_fixed: {
    coordinate: string;
    symbol_latex: string;
    latex: string;
    reason: string;
    verification: Verification | null;
  }[];
  routhian_latex: string | null;
  normalisation_equation_latex: string | null;
  veff_latex: string | null;
  result_latex: string | null;
  restrictions_latex: string[];
  restrictions_complete: boolean;
  consistency: {
    coordinate: string;
    acceleration_latex: string;
    symbolic: boolean | null;
    numeric: Verification | null;
  }[];
  checks: {
    routhian: { euler_lagrange: Verification[] } | null;
    normalisation: Verification | null;
    radial_acceleration: Verification | null;
    symbolic: boolean | null;
    symbolic_note: string;
  };
  verification: Verification | null;
  convention: string;
  message: string;
  duration_ms: number;
}

/** Checks of a `solve_recurrence` result: the iterated recurrence decides, the symbolic legs are reported. */
export interface RecurrenceChecks {
  iteration: Verification | null;
  samples: number;
  method: "iteration" | "boundary_system" | "family_iteration" | null;
  first_index: number | null;
  independent_constants: boolean | null;
  symbolic_recurrence: boolean | null;
  symbolic_conditions: boolean | null;
  note: string;
}

/**
 * A linear recurrence with constant coefficients (`solve_recurrence`): `result_latex` is the single result, shown
 * only when the recurrence iterated at sampled parameters agreed. A special case (`p = q`) is the recurrence on a
 * relation where the main form does not apply, solved and checked the same way; it is not numbered.
 */
export interface RecurrenceReport {
  status: Status;
  reason: string | null;
  reading?: InputReading | null;
  sequence: string;
  index: string;
  equation_latex: string | null;
  given_latex: string[];
  recurrence_latex: string | null;
  order: number;
  homogeneous: boolean | null;
  characteristic_latex: string | null;
  roots_latex: string[];
  conditions_latex: string[];
  kind: "particular" | "family" | null;
  constants: string[];
  result_latex: string | null;
  restrictions_latex: string[];
  restrictions_complete: boolean;
  special_cases: {
    relation_latex: string;
    status: Status;
    reason: string | null;
    kind: "particular" | "family" | null;
    result_latex: string | null;
    constants: string[];
    restrictions_latex: string[];
    checks: RecurrenceChecks;
    verification: Verification | null;
    message: string;
  }[];
  checks: RecurrenceChecks;
  verification: Verification | null;
  convention: string;
  message: string;
  duration_ms: number;
}

/** Routh reduction of cyclic coordinates (`routh_reduce`): R is the single result; the rows are names only. */
export interface RouthReport {
  status: Status;
  reason: string | null;
  reading?: InputReading | null;
  lagrangian_latex: string | null;
  coordinates: string[];
  cyclic: string[];
  remaining: string[];
  time: string;
  result_latex: string | null;
  held_fixed: {
    coordinate: string;
    symbol_latex: string;
    latex: string;
    reason: string;
    verification: Verification | null;
  }[];
  reconstruction: { coordinate: string; latex: string }[];
  restrictions_latex: string[];
  restrictions_complete: boolean;
  verification: Verification | null;
  checks: {
    euler_lagrange: Verification[];
    reconstruction: Verification[];
    /** Absent on cards stored before the leg existed. */
    definition?: Verification | null;
    symbolic: boolean | null;
    symbolic_note: string;
  };
  convention: string;
  message: string;
  duration_ms: number;
}

/** What a perturbation solution was computed from, and what the comparison form sends back. */
export interface PerturbationRequest {
  lagrangian: string;
  coordinates: string[];
  time: string;
  assumptions: Record<string, string[]>;
  small_parameter: string | null;
  equilibrium: string;
  order: number;
  compare?: {
    parameters: Record<string, number>;
    epsilon: number;
    amplitude?: number;
    t_end: number;
  };
}

/** What was changed to read an input (a spelling read as another, a wrapper removed): shown, never silent. */
export interface InputReading {
  format: "latex" | "text";
  normalizations: { kind: string; source: string; target: string; note: string }[];
}

export interface LagrangianReport {
  status: Status;
  /** Absent on messages stored before the field existed. */
  reading?: InputReading | null;
  lagrangian_latex: string | null;
  coordinates: string[];
  parameters: string[];
  time_dependent: boolean;
  equations: {
    coordinate: string;
    latex: string;
    verification: {
      numeric_points_checked: number;
      numeric_points_agreed: number;
      passed: boolean;
    } | null;
  }[];
  momenta: { coordinate: string; latex: string }[];
  accelerations: { coordinate: string; latex: string }[];
  conserved: {
    name: string;
    kind: "cyclic" | "energy" | "rotation";
    expression_latex: string;
    reason: string;
    verified: boolean;
    verification: {
      symbolic_zero: boolean;
      numeric_points_checked: number;
      numeric_points_agreed: number;
      passed: boolean;
      note: string;
    } | null;
  }[];
  tested: string[];
  /** Candidate constants the time limit did not reach (neither found nor ruled out). Absent in older cards. */
  not_searched?: string[];
  features: string[];
  notes: string[];
  message: string;
  duration_ms: number;
}

export interface InvariantReport {
  status: Status;
  lagrangian_latex: string | null;
  coordinates: string[];
  angles: string[];
  degree: number;
  power_bound: number;
  harmonics: number;
  unknowns: number;
  ansatz: string;
  known: string[];
  found: {
    name: string;
    expression_latex: string;
    verified: boolean;
    verification: {
      symbolic_zero: boolean;
      numeric_points_checked: number;
      numeric_points_agreed: number;
      passed: boolean;
    } | null;
  }[];
  notes: string[];
  features: string[];
  message: string;
  duration_ms: number;
}

export interface DiscoveredConstant {
  id: string;
  name: string;
  expression_latex: string;
  kind: "known" | "new";
  source: string;
  tier: number | null;
  momentum_degree: number;
  independence: "independent" | "dependent" | "unresolved";
  verified: boolean;
  verification: {
    symbolic_zero: boolean;
    numeric_points_checked: number;
    numeric_points_agreed: number;
    passed: boolean;
  } | null;
  reason: string;
}

export interface DiscoveryTier {
  index: number;
  code: string;
  description: string;
  unknowns: number;
  equations: number;
  rank: number;
  nullity: number;
  new_directions: number;
  accepted: number;
  rejected: number;
  duration_ms: number;
  outcome: "searched" | "deadline" | "unsupported";
}

/** Result of the adaptive search for conserved quantities of a Lagrangian or Hamiltonian. */
export interface DiscoveryReport {
  status: Status;
  system: "lagrangian" | "hamiltonian";
  function_latex: string | null;
  coordinates: string[];
  angles: string[];
  budget: string;
  constants: DiscoveredConstant[];
  tiers: DiscoveryTier[];
  unexplored: string[];
  stop_reason: string;
  cause: string;
  independence: {
    constants: number;
    rank_lower: number;
    rank_upper: number;
    rank_proved: boolean;
    max_possible: number | null;
    relations: { latex: string; factors: number; exact: boolean }[];
    notes: string[];
  } | null;
  parameter_conditions: string[];
  limitations: string[];
  notes: string[];
  /** Issue #152: the Routh reduction the search ran on (absent on cards stored before it). */
  reduction?: DiscoveryReduction | null;
  message: string;
  peak_memory_mb: number;
  duration_ms: number;
}

export interface DiscoveryReduction {
  cyclic: string[];
  remaining: string[];
  routhian_latex: string;
  held_fixed: { coordinate: string; symbol_latex: string; latex: string; reason: string }[];
  restrictions_latex: string[];
  restrictions_complete: boolean;
  rejected_on_full_system: number;
}

/** What the Lagrangian card sends to the numerical-solution endpoint (the engine's request model). */
export interface MotionRequest {
  lagrangian: string;
  coordinates: string[];
  time: string;
  assumptions: Record<string, string[]>;
  parameters: Record<string, number>;
  initial_positions: number[];
  initial_velocities: number[];
  t_start: number;
  t_end: number;
  sweep: { name: string; values: number[] } | null;
  samples?: number;
}

export interface MotionVerification {
  method_difference: number | null;
  reversal_error: number | null;
  max_drift: number | null;
  drift_checked: number;
  steps: number;
  passed: boolean;
  notes: string[];
}

export interface MotionRun {
  status: Status;
  parameter_value: number | null;
  message: string;
  /** [coordinate][sample]; empty unless the run was verified. */
  q: number[][];
  v: number[][];
  conserved: {
    name: string;
    kind: string;
    expression_latex: string;
    values: number[];
    relative_drift: number;
  }[];
  verification: MotionVerification;
}

export interface MotionReport {
  status: Status;
  lagrangian_latex: string | null;
  coordinates: string[];
  accelerations: string[];
  parameters: Record<string, number>;
  initial_positions: number[];
  initial_velocities: number[];
  t_start: number;
  t_end: number;
  sweep_name: string | null;
  t: number[];
  runs: MotionRun[];
  notes: string[];
  message: string;
  duration_ms: number;
}

export type Closure = "determined" | "up_to_function" | "missing" | "none";

export interface QuantityReading {
  name: string;
  latex: string;
  meaning: string;
  given: string;
  dimension_text: string;
  dimension_latex: string;
  /** `time_derivative`: `x_dot` / `x_ddot` read from the entry of `x`. */
  origin?: "given" | "time_derivative";
}

export interface DimensionalReport {
  status: Status;
  quantities: QuantityReading[];
  rank: number;
  target: string | null;
  repeating: string[];
  groups: {
    label: string;
    latex: string;
    exponents: Record<string, string>;
    contains_target: boolean;
    dimensionless_verified: boolean;
  }[];
  closure: Closure | null;
  relation_latex: string | null;
  cannot_enter: string[];
  missing: {
    target_dimension_text: string;
    target_dimension_latex: string;
    unbalanced: string[];
    missing_dimension_text: string;
    missing_dimension_latex: string;
    verified: boolean;
    explanation: string;
    suggestions: {
      ids: string[];
      latex: string[];
      closure: Closure;
      relation_latex: string | null;
      group_latex: string | null;
      verified: boolean;
    }[];
  } | null;
  tested: string[];
  notes: string[];
  features: string[];
  message: string;
  duration_ms: number;
}

export interface SideReading {
  latex: string;
  dimension_text: string;
  dimension_latex: string;
}

export interface DerivedDimension {
  name: string;
  latex: string;
  dimension_text: string;
  dimension_latex: string;
}

export interface UnitsCheckReport {
  status: Status;
  equation_latex: string | null;
  /** The names whose dimension was asked for, and how that ended. */
  unknown?: string[];
  outcome?: "determined" | "inconsistent" | "underdetermined" | null;
  derived?: DerivedDimension[];
  undetermined?: string[];
  consistent: boolean | null;
  sides: SideReading[];
  missing_factor_text: string | null;
  missing_factor_latex: string | null;
  problem: string | null;
  problem_terms: SideReading[];
  quantities: QuantityReading[];
  notes: string[];
  message: string;
  duration_ms: number;
}

/** `galois_group`: a permutation of the numbered roots r_1..r_n (1-based `mapping`: r_i -> r_mapping[i-1]). */
export interface GaloisElement {
  cycles: string;
  cycles_latex: string;
  mapping: number[];
  order: number;
  even: boolean;
}

export interface GaloisSubgroup {
  name: string;
  name_latex: string;
  order: number;
  generators: string[];
  /** Every element when the order is at most 24 (older cards: absent). */
  elements?: string[];
  inside_alternating?: boolean;
}

/** How many elements of the group have one cycle shape. */
export interface GaloisCycleType {
  shape: string;
  count: number;
  order: number;
  even: boolean;
  examples: string[];
}

/** One test "is the group inside H?": H's invariant, its resolvent and the invariant's value at the roots. */
export interface GaloisContainment {
  subgroup: GaloisSubgroup;
  invariant_latex: string | null;
  invariant_terms: number;
  resolvent_degree: number;
  resolvent_latex: string | null;
  value: string;
  exact_value_latex: string | null;
  tschirnhaus: string | null;
  /** With a transformation: the invariant at the transformed roots, the value actually tested. */
  tested_value?: string | null;
  contains_group: boolean;
}

export interface GaloisPermutationCheck {
  permutation: string;
  mapping: number[];
  in_group: boolean;
  even: boolean;
  relation_latex: string | null;
  value_before: string;
  value_after: string;
  discriminant_root_before: string;
  discriminant_root_after: string;
  message: string;
}

export interface GaloisCheck {
  precisions: number[];
  max_rounding_error: string;
  roots_agree: boolean;
  resolvents_agree: boolean;
  group_is_tested_subgroup: boolean;
  discriminant_criterion: boolean | null;
  second_algorithm: "agrees" | "not_run" | "differs";
  second_algorithm_name: string | null;
  symbolic_zero: boolean | null;
  passed: boolean;
}

export interface GaloisFactor {
  factor_latex: string;
  degree: number;
  multiplicity: number;
  group_name: string | null;
  group_name_latex?: string | null;
  group_order?: number | null;
  solvable?: boolean | null;
}

export interface GaloisFixedField {
  id: number;
  subgroup: GaloisSubgroup;
  index: number;
  conjugates: number;
  normal: boolean;
  fixed_field_galois: boolean;
  quotient_order: number | null;
  primitive_kind: string;
  primitive_latex: string | null;
  primitive_terms: number;
  primitive_value: string;
  minimal_polynomial_latex: string | null;
  minimal_polynomial_degree: number | null;
  irreducible_check: string;
  status: "verified" | "not_verified" | "not_computed";
  reason: string;
}

export interface GaloisCorrespondence {
  total_subgroups: number;
  up_to_conjugacy: boolean;
  rows: GaloisFixedField[];
  edges: number[][];
  notes: string[];
}

export interface GaloisFrobeniusShape {
  shape: string;
  count: number;
  observed_fraction: number;
  group_fraction: number;
  in_group: boolean;
}

export interface GaloisFrobenius {
  status: "ok" | "not_verified";
  primes_used: number;
  last_prime: number;
  shapes: GaloisFrobeniusShape[];
  first_primes: { prime: number; degrees: number[]; shape: string; factorization: string }[];
  ramified: number[];
  max_deviation: number;
  shapes_outside_group: string[];
  message: string;
}

export interface GaloisRadicalStep {
  kind: string;
  prime: number;
  factor: string;
  adjoin_latex: string;
  resolvent_latex: string | null;
  power_latex: string | null;
  resolvent_value: string;
  power_value: string;
  branch_power?: number | null;
}

export interface GaloisTowerStep {
  radical_name?: string;
  factor: string;
  prime: number;
  group_before: GaloisSubgroup;
  group_after: GaloisSubgroup;
  field_degree_before: number;
  field_degree_after: number;
  field_polynomial_latex: string | null;
  primitive_latex: string | null;
  generator: string;
  lagrange: { k: number; value: string; power: string }[];
  needs_root_of_unity: boolean;
}

export interface GaloisRadicals {
  status: "ok" | "unsupported" | "not_verified";
  solvable: boolean;
  tower: GaloisTowerStep[];
  steps: GaloisRadicalStep[];
  definitions: { name_latex: string; latex: string }[];
  formulas: {
    label: string;
    latex: string;
    full_latex: string | null;
    verified_digits: number[];
  }[];
  scale_note: string | null;
  explicit: boolean;
  explicit_reason: string;
  explanation: string | null;
  branch_note: string;
  message: string;
}

export interface GaloisReport {
  view?: "group" | "correspondence" | "frobenius" | "radicals";
  correspondence?: GaloisCorrespondence | null;
  frobenius?: GaloisFrobenius | null;
  radicals?: GaloisRadicals | null;
  status: Status;
  variable: string;
  polynomial_latex: string | null;
  degree: number | null;
  irreducible: boolean | null;
  factors: GaloisFactor[];
  scaled_latex: string | null;
  scale: number;
  discriminant: string | null;
  discriminant_square: boolean | null;
  discriminant_root_latex: string | null;
  cubic_resolvent_latex: string | null;
  cubic_resolvent_factors_latex: string | null;
  roots: { label: string; value: string; real: boolean }[];
  group_name: string | null;
  group_name_latex: string | null;
  order: number | null;
  abelian: boolean | null;
  cyclic: boolean | null;
  solvable: boolean | null;
  transitive: boolean | null;
  splitting_field_degree: number | null;
  generators: GaloisElement[];
  elements: GaloisElement[];
  stabilizer_of_r1: GaloisSubgroup | null;
  stabilizers?: { root: string; subgroup: GaloisSubgroup }[];
  cycle_types?: GaloisCycleType[];
  even_elements?: number | null;
  odd_elements?: number | null;
  complex_conjugation: GaloisElement | null;
  composition_series: GaloisSubgroup[];
  composition_factors: string[];
  derived_series: GaloisSubgroup[];
  containments: GaloisContainment[];
  witness: GaloisContainment | null;
  permutation_check: GaloisPermutationCheck | null;
  check: GaloisCheck | null;
  notes: string[];
  features: string[];
  message: string;
  duration_ms: number;
}

/** `group_theory`: a finite group, its tables and counts, every claim checked by exhaustive computation. */
export interface GroupElementRow {
  index: number;
  label: string;
  cycles: string;
  order: number;
}

export interface GroupInfo {
  name: string;
  name_latex: string;
  order: number;
  degree: number;
  convention: string;
  abelian: boolean;
  cyclic: boolean;
  exponent: number;
  generators: string[];
  identified_as: string | null;
  elements: GroupElementRow[];
}

export interface GroupSubRow {
  id: string;
  order: number;
  index: number;
  conjugates: number;
  normal: boolean;
  cyclic: boolean;
  abelian: boolean;
  name: string;
  generators: string[];
  elements: string[];
}

export interface GroupClassRow {
  size: number;
  order: number;
  representative: string;
  members: string[];
}

export interface GroupOrderCount {
  order: number;
  count: number;
}

export interface GroupQuotientRow {
  normal_id: string;
  normal_name: string;
  normal_order: number;
  quotient_order: number;
  quotient_name: string;
  abelian: boolean;
}

export interface GroupCompositionStep {
  name: string;
  order: number;
  generators: string[];
  factor: string;
}

export interface GroupDescribe {
  order_counts: GroupOrderCount[];
  classes: GroupClassRow[];
  center: GroupSubRow | null;
  derived: GroupSubRow | null;
  subgroup_classes: GroupSubRow[];
  subgroup_total: number | null;
  subgroup_class_total: number | null;
  subgroup_counts_by_order: GroupOrderCount[];
  subgroups_note: string;
  normal_subgroups: GroupSubRow[];
  quotients: GroupQuotientRow[];
  simple: boolean;
  solvable: boolean;
  composition_series: GroupCompositionStep[];
  composition_factors: string[];
  derived_series: string[];
}

export interface GroupSubgroupSection {
  subgroup: GroupSubRow;
  left_cosets: string[][];
  right_cosets: string[][];
  cosets_shown: number;
  normal: boolean;
  witness: { g: string; h: string; conjugate: string } | null;
  conjugation_note: string;
  normaliser: GroupSubRow | null;
  centraliser: GroupSubRow | null;
  quotient: {
    order: number;
    name: string;
    abelian: boolean;
    coset_labels: string[];
    table: number[][];
  } | null;
}

export interface GroupTableSection {
  labels: string[];
  rows: number[][];
  shade: number[];
  subgroup: string | null;
  convention: string;
  note: string;
}

export interface GroupGraphSection {
  nodes: { label: string; x: number; y: number; coset: number }[];
  edges: { source: number; target: number; generator: number; directed: boolean }[];
  generators: string[];
  subgroup: string | null;
  convention: string;
  note: string;
}

export interface GroupMapRow {
  source: string;
  target: string;
}

export interface GroupHomSection {
  kind: "isomorphism" | "map";
  isomorphic: boolean | null;
  differing_invariant: string | null;
  invariants: { name: string; group: string; target: string }[];
  well_defined: boolean | null;
  failing_pair: string[];
  failing_detail: string;
  mapping: GroupMapRow[];
  generator_images: GroupMapRow[];
  kernel: GroupSubRow | null;
  image: GroupSubRow | null;
  injective: boolean | null;
  surjective: boolean | null;
  kernel_cosets: { coset: string[]; image: string }[];
  quotient_name: string;
  image_name: string;
  first_iso_ok: boolean | null;
  first_iso_note: string;
}

export interface GroupActionSection {
  kind: string;
  description: string;
  point_labels: string[];
  group_order: number;
  orbits: {
    points: string[];
    size: number;
    representative: string;
    stabiliser_order: number;
    product: number;
    stabiliser_generators: string[];
    stabiliser_elements: string[];
  }[];
  orbit_count: number;
  fixed_by_class: {
    representative: string;
    class_size: number;
    cycle_type: string;
    fixed_points: number;
    colourings: number | null;
  }[];
  average_fixed: string;
  burnside: {
    count: number;
    colours: number;
    sum_of_fixed: number;
    brute_force: number | null;
    brute_force_note: string;
  } | null;
  note: string;
}

export interface GroupSylowPrime {
  p: number;
  exponent: number;
  p_part: number;
  m: number;
  allowed: number[];
  count: number;
  normal: boolean;
  generators: string[];
  lines: string[];
}

export interface GroupOrderSection {
  n: number;
  factorisation: string;
  number_of_groups: number;
  number_source: string;
  abelian_count: number;
  steps: { text: string; kind: string; source: string }[];
  conclusion: string;
  conclusion_kind: string;
  groups: string[];
  primes: GroupSylowPrime[];
}

export interface GroupCharacterSection {
  classes: {
    representative: string;
    cycles: string;
    size: number;
    order: number;
    centraliser_order: number;
  }[];
  characters: { name: string; degree: number; values: string[]; indicator: number; kind: string }[];
  linear_characters: number;
  square_roots_of_identity: number;
  decomposition: {
    source: string;
    dimension: number;
    values: number[];
    is_character: boolean;
    rows: { character: string; degree: number; multiplicity: string }[];
    orbits: number | null;
  } | null;
  note: string;
}

export interface GroupsReport {
  status: Status;
  action: string;
  message: string;
  group: GroupInfo | null;
  target: GroupInfo | null;
  describe: GroupDescribe | null;
  subgroup: GroupSubgroupSection | null;
  table: GroupTableSection | null;
  graph: GroupGraphSection | null;
  hom: GroupHomSection | null;
  action_section: GroupActionSection | null;
  sylow: { order: number; primes: GroupSylowPrime[] } | null;
  characters?: GroupCharacterSection | null;
  order_section: GroupOrderSection | null;
  checks: { name: string; passed: boolean; detail: string }[];
  notes: string[];
  features: string[];
  duration_ms: number;
}

/** `minimal_polynomial`: the checks a candidate passed (`null`: the leg could not run). */
export interface AlgebraicCheck {
  vanishes_at_60: boolean;
  vanishes_at_120: boolean;
  residual_60: string;
  residual_120: string;
  irreducible: boolean | null;
  primitive: boolean;
  second_algorithm: "agrees" | "not_run" | "differs";
  symbolic_zero: boolean | null;
  passed: boolean;
}

export interface AlgebraicCoefficient {
  power: number;
  latex: string | null;
  rational: boolean;
  integer: boolean;
  value: string;
  minimal_polynomial_latex: string;
  degree: number;
  check: AlgebraicCheck;
}

export interface AlgebraicReport {
  status: Status;
  action: "minimal_polynomial" | "product";
  variable: string;
  inputs_latex: string[];
  polynomial_latex: string | null;
  monic_latex: string | null;
  degree: number | null;
  coefficients: string[];
  check: AlgebraicCheck | null;
  product_latex: string | null;
  product_coefficients: AlgebraicCoefficient[];
  all_rational: boolean | null;
  all_integer: boolean | null;
  distinct: boolean | null;
  notes: string[];
  features: string[];
  message: string;
  duration_ms: number;
}

/** `limit`: what the independent numerical check measured for one side (or for the partial sums). */
export interface LimitCheck {
  kind: "finite" | "plus_infinity" | "minus_infinity";
  method: "sequence" | "partial_sums";
  passed: boolean;
  verdict: string | null;
  samples: number;
  scales: number;
  parameter_sets: number;
  precisions: number[];
  /** Measured decay of the error per decade (a measurement, never a bound). */
  rate: string | null;
  rate_spread: string | null;
  closest_error: string | null;
  closest_scale: string | null;
  sequence_summary?: string | null;
  extrapolated: string | null;
  sizes: number[];
}

export interface LimitSide {
  side: "right" | "left" | "infinity";
  status: Status;
  kind: "finite" | "plus_infinity" | "minus_infinity" | null;
  limit_latex: string | null;
  source: "sympy_limit" | "series" | "riemann_integral" | "claimed" | null;
  reason: string | null;
  check: LimitCheck | null;
}

export interface LimitReport {
  status: Status;
  variable: string | null;
  point_latex: string | null;
  direction: "both" | "+" | "-" | null;
  input_latex: string | null;
  limit_latex: string | null;
  limit_text: string | null;
  kind: "finite" | "plus_infinity" | "minus_infinity" | null;
  existence: "exists" | "does_not_exist" | null;
  source: "sympy_limit" | "series" | "riemann_integral" | "claimed" | null;
  method: "sequence" | "partial_sums" | null;
  sides: LimitSide[];
  claimed_latex: string | null;
  claim_verdict: "confirmed" | "differs" | "not_confirmed" | null;
  verification: { points_checked: number; points_agreed: number; passed: boolean } | null;
  reason: string | null;
  notes: string[];
  message: string;
  duration_ms: number;
}

export interface IntegralTransformReport {
  status: Status;
  action:
    | "abel_forward"
    | "abel_invert"
    | "fractional_integral"
    | "fractional_derivative"
    | "laplace"
    | "inverse_laplace"
    | "convolution"
    | null;
  variable: string | null;
  result_variable: string | null;
  input_latex: string | null;
  /** The verified result; null when the user gave a candidate (their work is checked, never completed). */
  result_latex: string | null;
  conditions_latex: string[];
  verdict: "agrees" | "disagrees" | "undecided" | null;
  disagreements: { point: string; relative_difference: string }[];
  verification: {
    method: "quadrature" | "quadrature_and_finite_differences";
    numeric_points: number;
    points_agreed: number;
    parameter_sets: number;
    max_rel_error: string | null;
    tolerance: string;
    symbolic_zero: boolean | null;
    passed: boolean;
    note: string;
  } | null;
  reason: string | null;
  notes: string[];
  message: string;
  duration_ms: number;
}

export interface CurveMotionReport {
  status: Status;
  action: "arc_length" | "time_integral" | "time" | "isochrony" | "compare" | null;
  result_kind: "closed_form" | "representation" | "numeric" | "verdict" | null;
  /** Only a verified closed-form arc length (the one numbered result); null otherwise. */
  result_latex: string | null;
  /** The value or formula of any result kind, never numbered. */
  value_latex?: string | null;
  representation_latex: string | null;
  metric_note: string;
  times: { label: string; start: string; value: string; verified: boolean }[];
  length: string | null;
  verdict:
    | "consistent_with_isochrony"
    | "not_isochronous"
    | "undecided"
    | "fastest_of_these_candidates"
    | "equal_within_the_check"
    | null;
  spread_relative: number | null;
  symbolic_leg: "zero" | "not_decided" | "not_run" | null;
  conditions: string[];
  checks: {
    name: string;
    passed: boolean | null;
    relative_difference: number | null;
    detail: string;
  }[];
  reason: string | null;
  message: string;
  /** How an input was read: a rounded end, a reversed candidate, a unit. */
  notes?: string[];
  /** What no message of the user states (a label, never a refusal). */
  values_chosen_by?: ValuesChosenBy;
  assistant_values?: string[];
  duration_ms: number;
}

export interface SolveReport {
  status: Status;
  equation_latex: string | null;
  variable: string | null;
  degree: number | null;
  symbolic_coefficients: boolean;
  factors: {
    factor_latex: string;
    multiplicity: number;
    degree: number;
    radicals: "yes" | "no" | "undetermined";
    radicals_reason: string;
    exact_roots_latex: string[];
  }[];
  roots: { numeric: string; real: boolean; multiplicity: number; exact_latex: string | null }[];
  verification: {
    roots_substituted_back: boolean;
    max_residual: string;
    count_matches_degree: boolean;
    vieta_holds: boolean;
    exact_roots_match_numeric: boolean | null;
  } | null;
  features: string[];
  notes: string[];
  message: string;
  duration_ms: number;
}

/**
 * Formulas only. from_tool: appears in a verified tool result or a machine-checked handbook entry.
 * quoted: appears in a tool result without being a verified result of its own (your input as read,
 *   a handbook entry that is only stated, a candidate that was not applied); the reason is in `note`.
 * checked: an equation the model wrote that Minerva tested numerically and found true.
 * conditional: false in general but true under extra assumptions (see `note`).
 * contradicted: an equation the model wrote that Minerva tested, as an identity or against
 *   definitions stated earlier (named in `note`), and found not to hold.
 * unchecked: written by the model; Minerva could not check it (a definition, coordinate change or
 *   equation to solve is not an identity; the reason is in `note`). Never a finding that it is wrong.
 */
export type FormulaStatus =
  "from_tool" | "quoted" | "checked" | "conditional" | "contradicted" | "unchecked";

export interface Segment {
  type: "text" | "math" | "display_math";
  value: string;
  status: FormulaStatus | null;
  /** Why the mark: what must hold (conditional), what it disagrees with (contradicted), or why it was not checked. */
  note?: string | null;
  /** The equation number of a displayed formula, counted over the whole conversation. */
  number?: number | null;
  /**
   * The formula reuses the name of a result a tool verified, with a right side that provably differs. Still
   * `unchecked` (never `contradicted`); `note` names the verified equation. Absent on every other formula.
   */
  differs?: boolean | null;
}

/** A tool result card; `number` is its equation number when it has a primary result formula. */
/**
 * `number`: the equation number of a card's one primary result. `numbers`: for a card that lists equations
 * (Christoffel symbols, equations of motion, constants found), the number of each listed equation by its key
 * (assigned by the server, see `card_equations.py`). A number is a name, never a verification.
 */
export type Card = CardBody & { number?: number | null; numbers?: Record<string, number> };

/** `finite_domains` of `check_identity` / `check_inequality`: every listed assignment judged exactly (`finite_enumeration.py`). */
export interface FiniteEnumeration {
  domains: Record<string, string[]>;
  assignments_total: number;
  assignments_checked: number;
  tables: string[];
  symbols_left: string[];
  statement: string;
}

/** `check_identity`: a verdict on one stated equation (see `identity_check.py`). */
export interface IdentityReport {
  status: Status;
  verdict:
    | "proved_equal"
    | "numerically_equal"
    | "conditional"
    | "not_identity"
    | "holds_on_all"
    | "fails_on_assignment"
    | "holds_along"
    | "numerically_holds_along"
    | "does_not_hold"
    | "undecided"
    | null;
  enumeration?: FiniteEnumeration | null;
  input_latex: string | null;
  lhs_latex: string | null;
  rhs_latex: string | null;
  condition: string | null;
  /** Set when the relation was checked along the solutions of the user's ODE: the two legs, apart. */
  along?: {
    independent: string;
    kind: "derivative_equals" | "conserved";
    f_latex: string;
    g_latex: string;
    derivative_latex: string | null;
    proved: boolean;
    symbolic: {
      zero: boolean;
      points_checked: number;
      points_agreed: number;
      witness: {
        substitution: Record<string, string>;
        lhs_value: string;
        rhs_value: string;
        probe: string;
      } | null;
    };
    numeric: {
      ran: boolean;
      agreed: boolean | null;
      points_used: number;
      points_tried: number;
      span: number;
      tolerance: number;
      max_relative_defect: number | null;
      note: string;
    };
  } | null;
  /** How the equation was checked; absent on cards stored before it was sent. */
  verification?: Verification | null;
  counterexample: {
    substitution: Record<string, string>;
    lhs_value: string;
    rhs_value: string;
    residual: string;
    probe: string;
    certified?: CertifiedEnclosure | null;
  } | null;
  message: string;
}

/**
 * Additive evidence on a witness (`certified.py`): an Arb ball enclosing the value at the exact point. Scope is always
 * `point`: "certified at these points", never a proof over a domain. Present only when the ball excludes 0.
 */
export interface CertifiedEnclosure {
  evidence_class: "certified_enclosure";
  scope: "point";
  wording: "certified at these points";
  status: "certified" | "inconclusive" | "unsupported" | "not_verified" | "resource_limit";
  reason?: string | null;
  quantity: "expression" | "lhs - rhs";
  point: Record<string, string>;
  excludes_zero: boolean;
  sign?: "positive" | "negative" | null;
  midpoint?: string | null;
  midpoint_imag?: string | null;
  radius?: string | null;
  precision_bits?: number | null;
  backend_disagreement: boolean;
}

/**
 * `check_inequality`: a verdict on one stated inequality on the user's domain (see `inequality_check.py`).
 * `proved` only with a symbolic proof whose `method` is named; `counterexample` is an exact rational point inside the
 * domain; `numerically_supported` is evidence, never proof.
 */
export interface InequalityReport {
  status: Status;
  verdict:
    | "proved"
    | "counterexample"
    | "numerically_supported"
    | "holds_on_all"
    | "fails_on_assignment"
    | null;
  enumeration?: FiniteEnumeration | null;
  method: string | null;
  method_text: string | null;
  input_latex: string | null;
  lhs_latex: string | null;
  rhs_latex: string | null;
  relation: string | null;
  domain: {
    variable: string;
    interval_latex: string;
    source: "stated" | "assumption" | "stated_and_assumption";
  }[];
  counterexample: {
    substitution: Record<string, string>;
    lhs_value: string;
    rhs_value: string;
    difference: string;
    kind: "fails" | "equal";
    probe: string;
    certified?: CertifiedEnclosure | null;
  } | null;
  points_probed: number;
  points_skipped: number;
  probes: string[];
  incomplete: boolean;
  message: string;
}

/**
 * `check_equation_step`: do the user's two equations have the same solutions on the user's domain, and which way does
 * the step fail (see `equation_step.py`)? A solution VALUE is present only if the user asked to see it (`witness`).
 */
export interface EquationStepReport {
  status: Status;
  verdict:
    | "equivalent"
    | "forward_only"
    | "backward_only"
    | "neither"
    | "conditional"
    | "domain_missing"
    | "not_verified"
    | "unsupported"
    | null;
  reason: string | null;
  offending_latex: string | null;
  operation_text: string | null;
  route: string | null;
  before_latex: string | null;
  after_latex: string | null;
  domain: {
    variable: string;
    kind: "real" | "complex" | "interval";
    interval_latex: string | null;
    source: "stated";
  } | null;
  parameters: string[];
  multiplicity: boolean;
  parameter_cases: { condition_latex: string; verdict: string }[];
  solution_lost: boolean | null;
  solution_introduced: boolean | null;
  witness: { lost: string | null; introduced: string | null } | null;
  notes: string[];
  incomplete: boolean;
  message: string;
}

type CardBody =
  | { id: string; tool: string; type: "simplify"; title: string; data: SimplifyResult }
  | { id: string; tool: string; type: "identity"; title: string; data: IdentityReport }
  | { id: string; tool: string; type: "inequality"; title: string; data: InequalityReport }
  | { id: string; tool: string; type: "equation_step"; title: string; data: EquationStepReport }
  | { id: string; tool: string; type: "differentiate"; title: string; data: DifferentiateResult }
  | { id: string; tool: string; type: "series"; title: string; data: SeriesResult }
  | { id: string; tool: string; type: "integrate"; title: string; data: IntegrateResult }
  | {
      id: string;
      tool: string;
      type: "matrix";
      title: string;
      data: { result: MatrixCalculusResult; methods: EntrySummary[]; request: MatrixRequest };
    }
  | {
      id: string;
      tool: string;
      type: "geometry";
      title: string;
      data: { result: GeometryResult; request: GeometryRequest };
    }
  | {
      id: string;
      tool: string;
      type: "vector";
      title: string;
      data: { result: VectorResult; request: VectorRequest };
    }
  | {
      id: string;
      tool: string;
      type: "variation";
      title: string;
      data: {
        report: VariationReport;
        /** The functional as the model sent it: the card's form adds the user's numbers to it. */
        request: FunctionalRequest;
        functional_latex?: string;
      };
    }
  | {
      id: string;
      tool: string;
      type: "distribution";
      title: string;
      data: {
        result: DistributionResult;
        methods: EntrySummary[];
        /** The call as made (with the expression), so the question's buttons can ask again. */
        request: DistributionAnswer;
      };
    }
  | {
      id: string;
      tool: string;
      type: "statmech";
      title: string;
      data: {
        result: StatMechResult;
        /** The model's call, so the card's controls can send it again with the user's choices. */
        args: StatToolArgs;
        /** What the user already chose (cell, copies, numbers): shown, and sent along again. */
        answers: StatAnswers;
        inputs: { input_latex: string }[];
      };
    }
  | {
      id: string;
      tool: string;
      type: "sums";
      title: string;
      /** `request`: the call as made (the expression and its settings). */
      data: { result: SumsResult; request: Record<string, unknown> };
    }
  | {
      id: string;
      tool: string;
      type: "expectation";
      title: string;
      data: { result: ExpectationResult; request: Record<string, unknown> };
    }
  | {
      id: string;
      tool: string;
      type: "statistics";
      title: string;
      data: { result: StatModelResult; request: Record<string, unknown> };
    }
  | {
      id: string;
      tool: string;
      type: "multivariate_normal";
      title: string;
      data: { result: MvnResult; request: Record<string, unknown>; provenance?: MvnProvenance };
    }
  | {
      id: string;
      tool: string;
      type: "plot";
      title: string;
      data: { result: PlotResult; request: PlotToolArgs; provenance?: PlotProvenance };
    }
  | {
      id: string;
      tool: string;
      type: "complex_plane";
      title: string;
      data: {
        result: ComplexPlaneResult;
        request: ComplexPlaneArgs;
        provenance?: MvnProvenance;
        /** the domain colouring of the user's window, drawn beside an integral, a winding count or a residue */
        picture?: ComplexPlaneResult;
        /** the direction of a closed preset when no message of the user named one */
        orientation_default?: "ccw" | "cw";
      };
    }
  | {
      id: string;
      tool: string;
      type: "numeric";
      title: string;
      data: {
        result: NumericResult;
        request: Record<string, unknown>;
        provenance?: NumericProvenance;
        result_latex?: string;
      };
    }
  | { id: string; tool: string; type: "identities"; title: string; data: IdentitiesResult }
  | {
      id: string;
      tool: string;
      type: "entries";
      title: string;
      data: { query: string; entries: EntrySummary[] };
    }
  | {
      id: string;
      tool: string;
      type: "entry";
      title: string;
      data: EntrySummary & { notes?: string };
    }
  | {
      id: string;
      tool: string;
      type: "tensor";
      title: string;
      data: {
        status: string;
        input_text: string | null;
        result_text: string | null;
        result_latex: string | null;
        message: string;
      };
    }
  | {
      id: string;
      tool: string;
      type: "solve";
      title: string;
      data: { report: SolveReport; methods: EntrySummary[] };
    }
  | { id: string; tool: string; type: "algebraic"; title: string; data: AlgebraicReport }
  | { id: string; tool: string; type: "galois"; title: string; data: GaloisReport }
  | { id: string; tool: string; type: "group"; title: string; data: GroupsReport }
  | { id: string; tool: string; type: "limit"; title: string; data: LimitReport }
  | {
      id: string;
      tool: string;
      type: "integral_transform";
      title: string;
      data: IntegralTransformReport;
    }
  | {
      id: string;
      tool: string;
      type: "field_tool";
      title: string;
      data: {
        status: Status;
        message: string;
        rows: { label: string; latex: string; condition?: string | null }[];
        checks: (string | { name: string; passed: boolean })[];
        conditions: string[];
      };
    }
  | { id: string; tool: string; type: "curve_motion"; title: string; data: CurveMotionReport }
  | { id: string; tool: string; type: "problem"; title: string; data: ProblemCardData }
  | {
      id: string;
      tool: string;
      type: "lagrangian";
      title: string;
      data: {
        report: LagrangianReport;
        methods: EntrySummary[];
        request?: Pick<MotionRequest, "lagrangian" | "coordinates" | "time" | "assumptions">;
      };
    }
  | {
      id: string;
      tool: string;
      type: "expansion";
      title: string;
      data: {
        report: ExpansionReport;
        request?: Pick<MotionRequest, "lagrangian" | "coordinates" | "time" | "assumptions">;
      };
    }
  | {
      id: string;
      tool: string;
      type: "perturbation";
      title: string;
      data: { report: PerturbationReport; request?: PerturbationRequest };
    }
  | {
      id: string;
      tool: string;
      type: "routh";
      title: string;
      data: RouthReport & {
        request?: Pick<MotionRequest, "lagrangian" | "coordinates" | "time" | "assumptions"> & {
          cyclic: string[];
        };
      };
    }
  | {
      id: string;
      tool: string;
      type: "effective_potential";
      title: string;
      data: EffectivePotentialReport;
    }
  | {
      id: string;
      tool: string;
      type: "recurrence";
      title: string;
      data: RecurrenceReport;
    }
  | {
      id: string;
      tool: string;
      type: "invariants";
      title: string;
      data: { report: InvariantReport };
    }
  | {
      id: string;
      tool: string;
      type: "telescoping";
      title: string;
      data: TelescopingResult & { request: Record<string, unknown> };
    }
  | {
      id: string;
      tool: string;
      type: "approximation";
      title: string;
      /** The report, and the call as the model made it: the card's form adds the user's numbers to it. */
      data: { report: ApproximationReport; request: ApproximationToolArgs };
    }
  | {
      id: string;
      tool: string;
      type: "discovery";
      title: string;
      data: { report: DiscoveryReport };
    }
  | {
      id: string;
      tool: string;
      type: "motion";
      title: string;
      data: {
        report: MotionReport;
        request: MotionRequest;
        values_chosen_by?: ValuesChosenBy;
        assistant_values?: string[];
      };
    }
  | {
      id: string;
      tool: string;
      type: "ode_analysis";
      title: string;
      data: { report: OdeAnalysis; request: OdeInput };
    }
  | {
      id: string;
      tool: string;
      type: "ode_solution";
      title: string;
      data: { report: OdeSolution; request: OdeInput };
    }
  | {
      id: string;
      tool: string;
      type: "ode_numeric";
      title: string;
      data: {
        report: OdeNumericReport;
        request: OdeInput;
        values_chosen_by?: ValuesChosenBy;
        assistant_values?: string[];
      };
    }
  | {
      id: string;
      tool: string;
      type: "dimensional";
      title: string;
      data: { report: DimensionalReport; methods: EntrySummary[] };
    }
  | {
      id: string;
      tool: string;
      type: "units";
      title: string;
      data: {
        report: UnitsCheckReport;
        methods: EntrySummary[];
        /** Quantities whose unit the user did not state (the assistant's choice). */
        assumed_units?: string[];
      };
    }
  | {
      id: string;
      tool: string;
      type: "step";
      title: string;
      data:
        | { operation: "substitute" | "rewrite"; result: StepResult }
        | { operation: "isolate"; result: IsolateResult };
    }
  | {
      id: string;
      tool: string;
      type: "note";
      title: string;
      data: { message: string; groups?: string[] };
    }
  | { id: string; tool: string; type: "error"; title: string; data: { message: string } };

/** One item of an assistant turn in the order it happened: prose, or a tool result card. */
export type Block =
  | { kind: "text"; segments: Segment[]; card: null }
  | { kind: "card"; segments: Segment[]; card: Card };

/** What the engine established for one tool result (numbers and flags, never an expression). */
export interface Evidence {
  check:
    | "symbolic_zero"
    | "numeric"
    | "quadrature"
    | "series_checks"
    | "certified_enclosure"
    | "structural"
    | "dimensional"
    | "lookup"
    | "none";
  /** The result may be shown as an engine result. */
  accepted: boolean;
  reason: string;
  points_checked?: number | null;
  points_agreed?: number | null;
  symbolic_zero?: boolean | null;
  restrictions: number;
  restrictions_complete?: boolean | null;
}

/** A tool call as the model made it, and what the model read back. Kept for debugging. */
export interface TraceStep {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  for_model: string;
  /** Absent on messages stored before debug data existed. */
  duration_ms?: number | null;
  status?: string | null;
  /** The provider's tool-call id, replayed when history is rebuilt. */
  call_id?: string | null;
  /** Added with tracing; absent on older messages. */
  evidence?: Evidence | null;
  arguments_valid?: boolean | null;
  error_category?: string | null;
  engine_ms?: number | null;
  repeated?: boolean;
  result_id?: string | null;
  /** What the model wrote before `@rN` references were replaced; only when it differs. */
  model_arguments?: Record<string, unknown> | null;
  assumptions_dropped?: string[];
  /** The name the model wrote when it was an accepted alias of `name`, and how it was recognised. */
  requested_name?: string | null;
  alias_kind?: string | null;
  /** What the recovery policy did: `format_switch`, `refused_equivalent` or `budget_exhausted`. */
  policy?: string | null;
  /** Chosen by a rule (agent/routing.py), not by the model. */
  routed?: boolean;
}

export interface LLMCall {
  ms: number;
  text_chars: number;
  tool_calls: number;
  first_token_ms?: number | null;
  finish_reason?: string | null;
  /** As reported by the provider; absent when it reports none. */
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  cost_usd?: number | null;
  /** Estimated tokens by source of the request: system prompt, tool schemas, earlier conversation, this turn. */
  est_system?: number | null;
  est_tools?: number | null;
  est_history?: number | null;
  est_turn?: number | null;
  /** Fingerprint of the system prompt and tool schemas this call was sent, and the tool groups loaded for it. */
  request_sha?: string | null;
  groups?: string[];
  /**
   * The model's own reasoning for this call, when thinking was requested and the host returned it. Debug mode
   * only: it is conversation content stored with the reply, never part of the reply, never replayed.
   * `thinking_chars` is the full length; `thinking` may be cut (`thinking_truncated`).
   */
  thinking?: string | null;
  thinking_chars?: number;
  thinking_truncated?: boolean;
}

/** One content-free trace event (see docs/observability.md); fields vary by `event`. */
export interface TraceEvent {
  event: string;
  trace_id: string;
  seq: number;
  t_ms: number;
  step?: number | null;
  [field: string]: unknown;
}

export interface TurnDebug {
  request_id: string;
  api_version: string;
  mode: string;
  provider?: string;
  error_kind?: string | null;
  model: string;
  prompt_sha: string;
  max_steps: number;
  max_seconds: number;
  duration_ms: number;
  /** The count that would have ended the turn when the model was asked for its answer instead. */
  replaced_stop?: string;
  /** Answered twice: which reply is shown, the one that is not, and what the comparison wrote. */
  second_reply?: string;
  other_reply?: {
    text?: string;
    stop_reason?: string;
    tools?: { name: string; status: string }[];
  };
  comparison?: string;
  second_reply_retries?: number;
  llm_calls: LLMCall[];
  claims: {
    value: string;
    status: string;
    detail: string;
    kind?: string | null;
    given?: string[];
    /** `supported`: the verified result it was linked to, by which rule, and how that link was established. */
    evidence_source?: string | null;
    evidence_rule?: string | null;
    evidence_basis?: string | null;
  }[];
  /** Deterministic routing (agent/routing.py): empty when no rule applied. */
  routing?: { decision?: string; reason?: string; tool?: string; duration_ms?: number };
  error: string | null;
  /** Where an unexpected exception was raised: its class and the module and line of our own code. Never its message. Empty unless the turn ended in an internal error. */
  error_site?: { error_type?: string; error_module?: string; error_line?: number };
  /** Added with tracing; absent on older messages. */
  trace_id?: string;
  stop_reason?: string | null;
  max_tool_calls?: number;
  events?: TraceEvent[];
  events_dropped?: number;
  /** Equation labels the model wrote on its formulas and the server removed (debug mode only). */
  removed_labels?: string[];
  /** Equations of a time-limited closing that no tool checked; kept in the reply with a mark (debug mode only). */
  withheld_equations?: string[];
  claim_check?: string | null;
  /** When `claim_check` is "error": class and a line of our own code that raised it. Never the message. */
  claim_check_site?: { error_type?: string; error_module?: string; error_line?: number };
  /** Tool calls the router made with no model call before them (part of the tool calls, not of the model calls). */
  routed_calls?: number;
  formulas?: number;
  formulas_with_evidence?: number;
  evidence_pct?: number | null;
  /** The model parameters this turn used, the tool groups it had loaded, and the request against the window. */
  params?: Partial<ModelParams>;
  groups?: string[];
  /** Which subsystem the first failure points at (agent/diagnosis.py); absent on older messages. */
  diagnosis?: {
    stage?: string;
    step?: number | null;
    first_failure_code?: string | null;
    candidates?: string[];
    replayable?: boolean;
    replayable_reason?: string;
  };
  context_window?: number;
  prompt_estimate_tokens?: number;
  /** Messages of earlier turns that were left out so the request fit the window. */
  history_dropped?: number;
  /** Tool results of earlier turns that were shortened so the request fit the window. */
  history_shortened?: number;
}

export type Toolset = "auto" | "core" | "all";

/** What a turn may be told about the model (the server's MINERVA_LLM_* settings, agent/params.py). */
export interface ModelParams {
  num_ctx: number;
  num_predict: number | null;
  temperature: number;
  top_p: number | null;
  top_k: number | null;
  think: boolean;
  history_messages: number;
  history_tokens: number | null;
  toolset: Toolset;
}

/** What the server tells the chat about parameters: defaults, and which this account may change. */
export interface ParamsInfo {
  defaults: ModelParams;
  editable: (keyof ModelParams)[];
  num_ctx_max: number;
}

/** Which model answers, as its host reported it (never guessed): on the status, and stored with every reply. */
export interface ModelInfo {
  provider: string;
  /** The configured name, which the operator can re-point. */
  alias: string;
  /** A provider's model: weights, quantisation and serving are theirs and not reported. */
  hosted: boolean;
  /** Did the host report the weights? */
  known: boolean;
  base_model?: string | null;
  family?: string | null;
  parameter_size?: string | null;
  quantization?: string | null;
  digest?: string | null;
  can_think?: boolean | null;
  loaded_context?: number | null;
  /** How this reply was asked for (replies only). */
  thinking_requested?: boolean | null;
  reply_budget?: number | null;
  /** The host served different weights between the start and the end of the reply. */
  changed_during_reply?: boolean;
  digest_after?: string | null;
  notes?: string[];
  /** Label of the Ollama host that answered (only when the operator runs several). */
  host?: string | null;
}

export type AnswerRating =
  | "helpful"
  | "wrong_result"
  | "explanation"
  | "misunderstood"
  | "assumptions"
  | "missing_capability"
  | "slow";
export type PageCursor = Pick<ConversationSummary, "id" | "updated_at">;

export interface AssistantContent {
  message_id?: string;
  feedback?: AnswerRating | null;
  usage?: Pick<
    TurnDebug,
    "provider" | "model" | "context_window" | "prompt_estimate_tokens" | "history_dropped"
  > & {
    llm_calls: Pick<LLMCall, "prompt_tokens" | "completion_tokens">[];
  };
  text: string;
  blocks: Block[];
  truncated: boolean;
  trace?: TraceStep[];
  debug?: TurnDebug | null;
  stop_reason?: string | null;
  /** Earlier messages left out of this turn so the request fit the model's window. */
  context_trimmed?: number;
  /** The model that wrote this reply (absent on replies stored before this existed). */
  model_info?: ModelInfo | null;
}

/** A displayed formula of the user's own message, with the number the conversation gave it. */
export interface UserEquation {
  number: number;
  latex: string;
}

/** What "equation (3)" in the user's message was taken to mean (resolved by the server, shown to the user). */
export interface EquationReference {
  number: number;
  /** The formula, or null when the conversation has no such equation. */
  latex: string | null;
  /** from_tool: a verified result; written_by_model: not verified; yours: the user's own; unknown. */
  source: "from_tool" | "written_by_model" | "yours" | "unknown";
  /** A number from before labels inside display math were removed: the same formula as this lower number. */
  alias_of?: number;
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: {
    text: string;
    equations?: UserEquation[];
    references?: EquationReference[];
  } & Partial<AssistantContent>;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  title: string;
  updated_at: string;
}

export interface ChatStatus {
  enabled: boolean;
  mode: string;
  model: string;
  /** Formulas can be read from a picture ("Add image"). */
  images?: boolean;
  providers?: ProviderStatus;
  /** Parameter defaults and what this account may change; absent when not signed in. */
  params?: ParamsInfo | null;
  /** False when even the smallest request (system prompt and core tools) does not fit the window. */
  context_ok?: boolean;
  /** The commit the API was built from (empty from an older server). */
  build?: string;
  /** What the default model is, as its host reports it. */
  identity?: ModelInfo | null;
}

export interface ProviderStatus {
  default: "ollama" | "openrouter";
  ollama: {
    available: boolean;
    model: string;
    reachable?: boolean;
    /** Models installed on the server's own host, recommended ones first. */
    models?: LocalModel[];
    /** Recommended families that are not installed: guidance only, not selectable. */
    suggested?: { family: string; note: string }[];
    /** Present only when the operator configured more than one host. */
    hosts?: HostStatus[];
  };
  openrouter: {
    available: boolean;
    byok: boolean;
    server_key_for_you: boolean;
    default_model: string;
    models: string[];
    zdr: boolean;
    data_collection: string;
  };
}

/** One Ollama host as the server reports it: a label, never an address. */
export interface HostStatus {
  label: string;
  default: boolean;
  reachable: boolean;
  has_model: boolean;
  digest: string | null;
  same_model: boolean | null;
  warm: boolean;
  other_models_loaded: number;
  running_turns: number;
  load_reported: boolean;
  /** Load average per CPU; 1.0 means all CPUs busy. */
  cpu_load: number | null;
  /** Percent. */
  gpu_busy: number | null;
  /** Share 0..1. */
  memory_free: number | null;
  /** GB (10^9 bytes) as the host's load endpoint reports them; absent from older servers. */
  memory_total_gb?: number | null;
  memory_available_gb?: number | null;
  /** Median seconds of this server's last replies on that host (whole turns), and how many. */
  recent_reply_seconds?: number | null;
  recent_replies?: number;
  /** Median tokens per second the host generated on Minerva's recent model calls there (its own counters). */
  gen_tokens_per_s?: number | null;
  /** Median tokens per second it read prompts at, over the same calls. */
  prompt_tokens_per_s?: number | null;
  /** How many model calls the generation median is over. */
  speed_calls?: number;
  light: "ok" | "busy" | "down";
  reason: string;
}

export interface LocalModel {
  name: string;
  recommended: boolean;
  note: string;
  /** Bytes as the host reports them; absent when it did not. Loaded: size in memory; else file size. */
  size_bytes?: number;
  /** The part of a loaded model that is in GPU memory. */
  size_vram_bytes?: number;
  loaded?: boolean;
}

/** What the browser sends to pick the provider for one turn. */
export interface ProviderChoice {
  kind: "ollama" | "openrouter";
  model?: string;
  /** A host label, or "auto" for the least busy host with the default host's weights. */
  host?: string;
  api_key?: string;
  cloud_consent?: boolean;
}

export interface ConnectionResult {
  ok: boolean;
  message: string;
  credit_remaining?: number | null;
  supports_tools?: boolean;
}

/** One formula transcribed from a picture, and how Minerva's parser reads it. */
export interface ExtractedFormula {
  latex: string;
  /** `ok`, `parse_error` or `resource_limit` */
  status: string;
  /** The parsed formula re-rendered as LaTeX; absent when it could not be parsed. */
  read_as: string | null;
  message: string;
}

export interface ToolRun {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export type StreamEvent =
  | { event: "text"; data: { delta: string } }
  | { event: "tool_call"; data: ToolRun }
  | { event: "card"; data: Card }
  | { event: "phase"; data: { phase: "checking" | "second_reply" | "comparing" } }
  | { event: "user"; data: { equations?: UserEquation[]; references?: EquationReference[] } }
  | { event: "message"; data: AssistantContent }
  | {
      event: "error";
      data: { message: string; debug?: TurnDebug; trace?: TraceStep[]; trace_id?: string };
    }
  | { event: "done"; data: { trace_id?: string } };

/** The exploration collection's card (`classic_problem`): a statement, hint, solution or references. */
export type ProblemAssumption = { id: string; text: string; alternatives: string[] };
export type ProblemGeneralization = { title: string; change: string; caution: string };
export type ProblemStatement = {
  id: string;
  title: string;
  area: string;
  kind: string;
  objective: string;
  setting: string;
  assumptions: ProblemAssumption[];
  definitions: string[];
  constraints: string[];
  questions: string[];
  generalizations: ProblemGeneralization[];
  n_hints: number;
};
export type ProblemReference = {
  id: string;
  citation: string;
  locator?: string | null;
  url?: string | null;
  verified: boolean;
  note?: string | null;
};
export type ProblemSolution = {
  summary: string;
  key_results: string[];
  conditions: string[];
  method: string;
  verified_by: string[];
  notes: string[];
};
export type ProblemCardData = {
  action: "statement" | "references" | "hint" | "solution" | "not_stored" | "ambiguous";
  problem?: string;
  /** The name the user used, when no single stored problem matched it (`not_stored`, `ambiguous`). */
  query?: string;
  /** The titles of the stored problems an `ambiguous` name points at. */
  candidates?: string[];
  statement?: ProblemStatement;
  references?: ProblemReference[];
  withheld?: number;
  hint?: { level: number; total: number; text: string } | null;
  exhausted?: boolean;
  total?: number;
  solution?: ProblemSolution;
};
