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

export interface PlotResult {
  status: Status;
  reason: PlotReason | null;
  message: string;
  curves: PlotCurve[];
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
export interface PlotToolArgs {
  curves: PlotCurveArgs[];
  window?: { lower: string; upper: string } | null;
  assumptions?: Record<string, string[]>;
}
