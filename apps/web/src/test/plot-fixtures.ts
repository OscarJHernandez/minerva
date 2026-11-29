import type { PlotCurve, PlotResult } from "@/lib/plot-types";

const base: PlotCurve = {
  label: "sin(x)",
  kind: "function",
  source: "input",
  variable: "x",
  lower: 0,
  upper: 6,
  segments: [
    [
      [0, 0],
      [1, 0.841],
      [2, 0.909],
      [3, 0.141],
    ],
  ],
  mass: [],
  excluded: [],
  refinement_complete: true,
  points: 4,
  tail_mass: null,
  window_chosen_by_engine: false,
  conditions: [],
  premises: [],
  latex: "\\sin{\\left(x \\right)}",
};

const result = (curves: PlotCurve[]): PlotResult => ({
  status: "ok",
  reason: null,
  message: "",
  curves,
  duration_ms: 5,
});

export const sinResult = result([base]);

/** 1/x on [-1, 1]: two runs and a pole at 0. */
export const poleResult = result([
  {
    ...base,
    label: "1/x",
    lower: -1,
    upper: 1,
    segments: [
      [
        [-1, -1],
        [-0.5, -2],
        [-0.1, -10],
      ],
      [
        [0.1, 10],
        [0.5, 2],
        [1, 1],
      ],
    ],
    excluded: [{ x: 0, reason: "pole" }],
    points: 6,
    latex: "\\frac{1}{x}",
  },
]);

/** sin(x)/x: a removable hole at 0, and a refinement that stopped. */
export const holeResult = result([
  {
    ...base,
    label: "sin(x)/x",
    lower: -1,
    upper: 1,
    segments: [
      [
        [-1, 0.84],
        [-0.5, 0.96],
      ],
      [
        [0.5, 0.96],
        [1, 0.84],
      ],
    ],
    excluded: [{ x: 0, reason: "undefined" }],
    refinement_complete: false,
    points: 4,
    latex: "\\frac{\\sin{x}}{x}",
  },
]);

export const normalResult = result([
  {
    ...base,
    label: "Normal(mu = 0, sigma = 1)",
    kind: "density",
    lower: -4.9,
    upper: 4.9,
    segments: [
      [
        [-4.9, 0.0000002],
        [0, 0.3989],
        [4.9, 0.0000002],
      ],
    ],
    tail_mass: 1e-6,
    window_chosen_by_engine: true,
    points: 3,
    latex: "",
  },
]);

export const poissonResult = result([
  {
    ...base,
    label: "Poisson(lam = 2)",
    kind: "mass",
    lower: 0,
    upper: 8,
    segments: [],
    mass: [
      [0, 0.135],
      [1, 0.271],
      [2, 0.271],
      [3, 0.18],
    ],
    tail_mass: 1e-6,
    window_chosen_by_engine: true,
    points: 4,
    latex: "",
  },
]);

export const windowMissing: PlotResult = {
  status: "parse_error",
  reason: "window_missing",
  message: "a function needs the interval to draw it on: give the lower and upper end",
  curves: [],
  duration_ms: 1,
};
