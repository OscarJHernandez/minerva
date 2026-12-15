import type { Status } from "./types";

/** [re, im] */
export type Pt = [number, number];

export interface PlaneWindow {
  re: [number, number];
  im: [number, number];
}

export type Orientation = "ccw" | "cw";
export type Half = "upper" | "lower";

/**
 * The contour kinds of the engine (docs/complex-plane.md). Every number is one the user typed or dragged.
 * Angles are in radians.
 */
export type ContourSpec =
  | { kind: "circle"; center: Pt; radius: number; orientation?: Orientation }
  | {
      kind: "arc";
      center: Pt;
      radius: number;
      theta_start: number;
      theta_end: number;
    }
  | {
      kind: "rectangle";
      re_lo: number;
      re_hi: number;
      im_lo: number;
      im_hi: number;
      orientation?: Orientation;
    }
  | { kind: "polygon"; points: Pt[]; closed: boolean }
  | {
      kind: "semicircle";
      center_re: number;
      radius: number;
      half: Half;
      orientation?: Orientation;
    }
  | {
      kind: "indented_semicircle";
      radius: number;
      half: Half;
      side: "over" | "under";
      indents: { at: number; eps: number }[];
      orientation?: Orientation;
    }
  | {
      kind: "keyhole";
      radius: number;
      eps: number;
      cut_angle: number;
      gap: number;
      orientation?: Orientation;
    }
  | { kind: "wedge"; radius: number; angle: number; orientation?: Orientation }
  | {
      kind: "dogbone";
      a: number;
      b: number;
      eps: number;
      gap: number;
      orientation?: Orientation;
    }
  | {
      kind: "bromwich";
      c: number;
      height: number;
      close: "none" | "left" | "right";
      radius?: number | null;
      orientation?: Orientation;
    }
  | {
      kind: "hankel";
      eps: number;
      length: number;
      cut_angle: number;
      /** legs at +-gap from the cut; the engine uses eps/10 when it is left out */
      gap?: number;
      orientation?: Orientation;
    }
  | { kind: "parametric"; z_of_t: string; t_lo: number; t_hi: number; closed?: boolean };

export type ContourKind = ContourSpec["kind"];

export type ComplexAction = "picture" | "contour" | "integrate" | "residue" | "value";

/** The request of the operation and of the direct chat route. */
export interface ComplexPlaneArgs {
  action: ComplexAction;
  expression: string;
  variable?: string;
  format?: "latex" | "text";
  parameters?: Record<string, string>;
  window?: PlaneWindow;
  resolution?: number;
  branch_cuts?: { log?: number | string; sqrt?: number | string; pow?: number | string };
  contour?: ContourSpec;
  /** a pair of numbers, or the digits as written (`["0.5", "14.134725141734693790"]`) so none is lost */
  point?: Pt | [string, string];
  laurent_order?: number;
}

export interface ComplexGrid {
  width: number;
  height: number;
  re: [number, number];
  im: [number, number];
  /** base64 uint8, row 0 at the top (largest Im); 0..255 maps -pi..pi */
  phase_b64: string;
  /** base64 uint8: log(1+|f|) on a fixed scale; 0 is a zero, 255 is huge or a pole */
  magnitude_b64: string;
  /** base64 uint8 0/1: a pole, overflow or non-finite value */
  undefined_b64: string;
  /** the engine's statement of the magnitude scale */
  magnitude_rule?: string;
}

/** `given`: a point the user asked winding numbers for (not a singular point the engine found) */
export type PointKind = "pole" | "zero" | "essential" | "branch_point" | "given";

export interface ComplexPoint {
  kind: PointKind;
  re: number;
  im: number;
  order?: number | null;
  latex?: string;
  confirmed_by?: string;
}

export interface ComplexCut {
  from: Pt;
  to: Pt;
  function_latex?: string;
}

export interface ContourPiece {
  name: string;
  start: number;
  end: number;
}

export interface ContourArrow {
  at: Pt;
  dir: Pt;
}

export interface WindingEntry {
  point_index: number;
  n: number;
}

export interface ContourFlag {
  kind: "passes_through_pole" | "crosses_cut" | "too_close";
  point_index?: number | null;
  cut_index?: number | null;
  message?: string;
}

export interface Truncation {
  radius: number;
  measured_tail: { radius: number; value: number }[];
}

export interface Quadrature {
  value_re: number;
  value_im: number;
  error_estimate: number;
  digits?: number;
}

export interface ResidueTerm {
  point_index: number;
  n: number;
  residue_latex: string;
  residue_re: number;
  residue_im: number;
}

export interface ResidueSum {
  value_re: number;
  value_im: number;
  latex?: string | null;
  terms: ResidueTerm[];
}

export interface LaurentTerm {
  power: number;
  coefficient_latex: string;
}

export interface ComplexPlaneResult {
  status: Status;
  reason?: string | null;
  message?: string | null;
  action?: ComplexAction;
  expression_latex?: string;
  // picture
  grid?: ComplexGrid | null;
  points?: ComplexPoint[];
  cuts?: ComplexCut[];
  notes?: string[];
  // contour and integrate
  path?: Pt[];
  pieces?: ContourPiece[];
  arrows?: ContourArrow[];
  closed?: boolean;
  winding?: WindingEntry[];
  flags?: ContourFlag[];
  truncation?: Truncation | null;
  quadrature?: Quadrature | null;
  residue_sum?: ResidueSum | null;
  agree?: boolean | null;
  evidence?: string | null;
  result_latex?: string | null;
  // residue
  order?: number | "essential" | "regular" | null;
  residue_latex?: string | null;
  residue_re?: number | null;
  residue_im?: number | null;
  laurent?: LaurentTerm[];
  check?: { agree?: boolean | null; error?: number | null; message?: string | null } | null;
  // value: f at the user's point, evaluated numerically at two precisions (never numbered)
  value_at?: Pt | null;
  value_re?: number | null;
  value_im?: number | null;
  value_latex?: string | null;
  value_modulus?: number | null;
  value_argument?: number | null;
  value_digits?: [number, number] | null;
}

/** A card of type complex_plane: the last result and the request that made it. */
export interface ComplexPlaneCardData {
  result: ComplexPlaneResult;
  request: ComplexPlaneArgs;
}
