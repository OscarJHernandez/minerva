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

/** Contours of S = [[2, 1], [1, 2]] at p = 1/2 and 9/10 on a 5 x 5 grid (the shape is what the tests read). */
function ellipse(c: number): [number, number][] {
  const a = Math.sqrt(3 * c);
  const b = Math.sqrt(c);
  const pts: [number, number][] = [];
  for (let k = 0; k < 16; k++) {
    const t = (2 * Math.PI * k) / 16;
    const u = a * Math.cos(t);
    const v = b * Math.sin(t);
    pts.push([(u + v) / Math.SQRT2, (u - v) / Math.SQRT2]);
  }
  pts.push(pts[0] as [number, number]);
  return pts;
}

const contour = (text: string, p: number) => {
  const c = -2 * Math.log(1 - p);
  return {
    probability: p,
    probability_text: text,
    c,
    level: (1 - p) / (2 * Math.PI * Math.sqrt(3)),
    polyline: ellipse(c),
    axes: [
      {
        direction: [Math.SQRT1_2, Math.SQRT1_2] as [number, number],
        half_length: Math.sqrt(3 * c),
      },
      { direction: [Math.SQRT1_2, -Math.SQRT1_2] as [number, number], half_length: Math.sqrt(c) },
    ],
  };
};

const axisValues = [-4, -2, 0, 2, 4];

export const contourResult: PlotResult = {
  status: "ok",
  reason: null,
  message: "",
  curves: [],
  contours: [contour("0.5", 0.5), contour("0.9", 0.9)],
  contour_view: {
    mean: [0, 0],
    covariance: [
      [2, 1],
      [1, 2],
    ],
    mean_text: ["0", "0"],
    covariance_text: [
      ["2", "1"],
      ["1", "2"],
    ],
    x_lower: -4,
    x_upper: 4,
    y_lower: -4,
    y_upper: 4,
    window_chosen_by_engine: true,
    grid: {
      x: axisValues,
      y: axisValues,
      values: axisValues.map((y) =>
        axisValues.map(
          (x) => Math.exp(-(x * x - x * y + y * y) / 3) / (2 * Math.PI * Math.sqrt(3)),
        ),
      ),
      max_value: 1 / (2 * Math.PI * Math.sqrt(3)),
    },
    checks: [
      {
        kind: "vertices",
        method: "Q at every vertex",
        passed: true,
        worst: 1e-15,
        tolerance: 1e-9,
        note: "",
      },
      {
        kind: "enclosed_probability",
        method: "quadrature",
        passed: true,
        worst: 1e-10,
        tolerance: 1e-7,
        note: "",
      },
      {
        kind: "grid",
        method: "SciPy density",
        passed: true,
        worst: 1e-16,
        tolerance: 1e-9,
        note: "",
      },
    ],
  },
  duration_ms: 5,
};
