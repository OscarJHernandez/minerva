import type { Status } from "./types";

/** Why the plot operation refused (`PlotReason` of the engine): a closed list. */
export type PlotReason =
  | "window_missing"
  | "window_invalid"
  | "not_numeric"
  | "parse_error"
  | "unsupported_family"
  | "parameter_invalid"
  | "parameter_missing"
  | "too_many_curves"
  | "too_many_contours"
  | "probability_missing"
  | "probability_invalid"
  | "dimension_unsupported"
  | "not_symmetric"
  | "not_positive_definite"
  | "singular_covariance"
  | "verification_failed"
  | "nothing_to_plot"
  | "resource_limit";

export type ExcludedReason = "pole" | "undefined" | "non_real" | "evaluators_disagree";

export interface PlotExcluded {
  x: number;
  reason: ExcludedReason;
}

/** One curve as the engine sampled it. `segments` are runs of points: a gap is never drawn across. */
export interface PlotCurve {
  label: string;
  kind: "function" | "density" | "mass";
  source: "input" | "verified_result" | "conditional_result" | "approximation";
  variable: string;
  lower: number;
  upper: number;
  segments: [number, number][][];
  /** (k, P(X = k)) of a discrete family */
  mass: [number, number][];
  excluded: PlotExcluded[];
  refinement_complete: boolean;
  points: number;
  /** density or mass with a window the engine chose: the probability outside it */
  tail_mass: number | null;
  window_chosen_by_engine: boolean;
  conditions: { latex: string; established: boolean; how: string }[];
  premises: string[];
  latex: string;
}

export interface ContourAxis {
  direction: [number, number];
  half_length: number;
}

/** The ellipse Q = c that encloses `probability`: a closed polyline (last point = first), axes major first. */
export interface Contour {
  probability: number;
  probability_text: string;
  c: number;
  level: number;
  polyline: [number, number][];
  axes: ContourAxis[];
}

export interface ContourGrid {
  x: number[];
  y: number[];
  /** values[j][i] is the density at (x[i], y[j]) */
  values: number[][];
  max_value: number;
}

export interface ContourCheck {
  kind: "vertices" | "enclosed_probability" | "grid";
  method: string;
  passed: boolean;
  worst: number;
  tolerance: number;
  note: string;
}

export interface ContourView {
  mean: [number, number];
  covariance: [[number, number], [number, number]];
  mean_text: string[];
  covariance_text: string[][];
  x_lower: number;
  x_upper: number;
  y_lower: number;
  y_upper: number;
  window_chosen_by_engine: boolean;
  grid: ContourGrid;
  checks: ContourCheck[];
}

export interface PlotResult {
  status: Status;
  reason: PlotReason | null;
  message: string;
  curves: PlotCurve[];
  contours?: Contour[];
  contour_view?: ContourView | null;
  duration_ms: number;
}

/** Who wrote the window and numbers of a `plot` call (a label, never a refusal). */
export interface PlotProvenance {
  who: "user" | "assistant_delegated" | "assistant";
  values: string[];
  label: string | null;
}

export interface PlotCurveArgs {
  expression?: string | null;
  variable?: string | null;
  format?: "latex" | "text";
  family?: string | null;
  parametrization?: string | null;
  parameters?: Record<string, string>;
  label?: string | null;
}

/** The arguments of the `plot` tool and of `POST /v1/compute/plot` (the window is the user's). */
export interface PlotContourArgs {
  mean: string[];
  covariance: string[][];
  /** only what the user named: there is no default */
  probabilities: string[];
  window?: { x: { lower: string; upper: string }; y: { lower: string; upper: string } } | null;
}

export interface PlotToolArgs {
  curves?: PlotCurveArgs[];
  contour?: PlotContourArgs | null;
  window?: { lower: string; upper: string } | null;
  assumptions?: Record<string, string[]>;
}
