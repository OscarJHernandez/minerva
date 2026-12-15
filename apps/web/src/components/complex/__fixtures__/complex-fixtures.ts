import type { ComplexGrid, ComplexPlaneResult } from "@/lib/complex-plane-types";

function b64(bytes: number[]): string {
  return btoa(String.fromCharCode(...bytes));
}

/** A 6 x 4 grid over [-3, 3] x [-2, 2]: cell (row 1, col 2) is undefined (a pole), the rest are defined. */
export const GRID: ComplexGrid = (() => {
  const width = 6;
  const height = 4;
  const phase: number[] = [];
  const mag: number[] = [];
  const undef: number[] = [];
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      phase.push(Math.round(((c + r * width) / (width * height - 1)) * 255));
      mag.push(40 * c + r);
      undef.push(r === 1 && c === 2 ? 1 : 0);
    }
  }
  return {
    width,
    height,
    re: [-3, 3],
    im: [-2, 2],
    phase_b64: b64(phase),
    magnitude_b64: b64(mag),
    undefined_b64: b64(undef),
  };
})();

/** f(z) = 1/(z^2 + 1) on [-3, 3] x [-3, 3]: poles at i and -i, no zeros, no cuts. */
export const PICTURE: ComplexPlaneResult = {
  status: "ok",
  action: "picture",
  expression_latex: "\\frac{1}{z^{2}+1}",
  grid: { ...GRID, im: [-3, 3] },
  points: [
    {
      kind: "pole",
      re: 0,
      im: 1,
      order: 1,
      latex: "i",
      confirmed_by: "growth like 1/r at two radii",
    },
    {
      kind: "pole",
      re: 0,
      im: -1,
      order: 1,
      latex: "-i",
      confirmed_by: "growth like 1/r at two radii",
    },
  ],
  cuts: [],
  notes: ["Principal branch; f has no branch points."],
};

function circle(cx: number, cy: number, r: number, n = 120): [number, number][] {
  const out: [number, number][] = [];
  for (let k = 0; k <= n; k++) {
    const a = (2 * Math.PI * k) / n;
    out.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
  }
  return out;
}

/** The integral of 1/(z^2+1) round |z - i| = 1: 2 pi i Res_{z=i} = pi. */
export const INTEGRATE: ComplexPlaneResult = {
  status: "ok",
  action: "integrate",
  path: circle(0, 1, 1),
  pieces: [{ name: "arc", start: 0, end: 120 }],
  arrows: [{ at: [0, 2], dir: [-1, 0] }],
  closed: true,
  winding: [
    { point_index: 0, n: 1 },
    { point_index: 1, n: 0 },
  ],
  flags: [],
  quadrature: { value_re: Math.PI, value_im: 0, error_estimate: 1e-15, digits: 15 },
  residue_sum: {
    value_re: Math.PI,
    value_im: 0,
    latex: "\\pi",
    terms: [
      {
        point_index: 0,
        n: 1,
        residue_latex: "-\\frac{i}{2}",
        residue_re: 0,
        residue_im: -0.5,
      },
    ],
  },
  agree: true,
  evidence: "symbolic_residues",
  result_latex: "\\pi",
};

export const RESIDUE: ComplexPlaneResult = {
  status: "ok",
  action: "residue",
  order: 1,
  residue_latex: "-\\frac{i}{2}",
  residue_re: 0,
  residue_im: -0.5,
  laurent: [{ power: -1, coefficient_latex: "-\\frac{i}{2}" }],
  check: { agree: true, error: 2e-17 },
};

export const THROUGH_POLE: ComplexPlaneResult = {
  status: "conditions_not_satisfied",
  action: "integrate",
  reason: "contour_through_pole",
  message: "The path passes through z = i.",
  flags: [{ kind: "passes_through_pole", point_index: 0 }],
};
