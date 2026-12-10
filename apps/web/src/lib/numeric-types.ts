import type { Status } from "./types";

/** Why the numeric operation refused (`NumericReason` of the engine): a closed list. */
export type NumericReason =
  | "parse_error"
  | "invalid_decay"
  | "invalid_number"
  | "missing_value"
  | "value_violates_assumption"
  | "undefined_at_values"
  | "nothing_to_compute"
  | "dimension_mismatch"
  | "too_few_data"
  | "rank_deficient"
  | "no_sign_change"
  | "several_roots"
  | "invalid_bracket"
  | "routes_disagree"
  | "resource_limit";

export interface NumericValue {
  key: string;
  label: string;
  exact_latex: string | null;
  exact_text: string | null;
  decimal: string | null;
  rational: boolean | null;
  undefined: string | null;
}

export interface NumericResult {
  status: Status;
  action:
    | "two_body_decay"
    | "evaluate"
    | "summary"
    | "distances"
    | "classification"
    | "regression"
    | "evaluate_rows"
    | "root";
  reason: NumericReason | null;
  message: string;
  input_latex: string | null;
  sign?: "negative" | "zero" | "positive" | null;
  derivation_latex?: string[];
  directions?: Record<string, "forward" | "backward" | "zero">;
  values_read: Record<string, string>;
  values: NumericValue[];
  assignments: { point: number; nearest: number[] }[];
  digits: number;
  notes: string[];
  check: {
    route: string;
    compared: number;
    agreed: number;
    max_relative_difference: number | null;
    passed: boolean;
  } | null;
}

export interface NumericProvenance {
  not_from_user: string[];
  label: string | null;
}
