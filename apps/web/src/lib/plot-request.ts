import type { MvnResult } from "./chat-types";
import type { PlotToolArgs } from "./plot-types";

/** A parameter value that is one plain number: `0`, `-1.5`, `2e-3`, `1/2`. */
const NUMBER = /^[-+]?(\d+(\.\d*)?|\.\d+)(e[-+]?\d+)?(\/\d+)?$/i;

/**
 * The plot of a statistics card's family, or null. Only a `moments` result whose family has numeric
 * parameters can be plotted (a symbolic parameter has no curve), and nothing is added: no window, no default.
 */
export function plotRequestFromStatistics(
  request: Record<string, unknown> | undefined,
  action: string,
  status: string,
): PlotToolArgs | null {
  if (!request || action !== "moments" || status !== "ok") return null;
  const family = request.family;
  const parameters = request.parameters;
  if (typeof family !== "string" || typeof parameters !== "object" || parameters === null) {
    return null;
  }
  const entries = Object.entries(parameters as Record<string, unknown>);
  if (entries.length === 0) return null;
  const numeric: Record<string, string> = {};
  for (const [name, value] of entries) {
    if (typeof value !== "string" || !NUMBER.test(value.trim())) return null;
    numeric[name] = value.trim();
  }
  const parametrization = request.parametrization;
  return {
    curves: [
      {
        family,
        parameters: numeric,
        ...(typeof parametrization === "string" && parametrization ? { parametrization } : {}),
      },
    ],
  };
}

/**
 * The mean and covariance of a bivariate Normal result when every entry is one plain number (a symbol has no
 * contour), or null. The probabilities are not here: they are the user's.
 */
export function contourRequestFromMvn(
  result: Pick<MvnResult, "input_mean_text" | "input_covariance_text">,
): { mean: string[]; covariance: string[][] } | null {
  const mean = result.input_mean_text.map((t) => t.trim());
  const covariance = result.input_covariance_text.map((row) => row.map((t) => t.trim()));
  if (mean.length !== 2 || covariance.length !== 2 || covariance.some((r) => r.length !== 2)) {
    return null;
  }
  if (![...mean, ...covariance.flat()].every((t) => NUMBER.test(t))) return null;
  return { mean, covariance };
}

/**
 * The density plot of a one-dimensional marginal or conditional result of the bivariate Normal, or null. The
 * mean and variance are the verified result's own (a conditional's already holds given the value the user
 * fixed), and only plain numbers can be drawn. Nothing is added: no window, no default.
 */
export function plotRequestFromMvnView(
  result: Pick<MvnResult, "status" | "action" | "mean_text" | "covariance_text">,
): PlotToolArgs | null {
  if (result.status !== "ok" || (result.action !== "marginal" && result.action !== "conditional")) {
    return null;
  }
  const mu = result.mean_text[0]?.trim();
  const v = result.covariance_text[0]?.[0]?.trim();
  if (result.mean_text.length !== 1 || mu === undefined || v === undefined) return null;
  if (!NUMBER.test(mu) || !NUMBER.test(v)) return null;
  return { curves: [{ family: "normal", parametrization: "variance", parameters: { mu, v } }] };
}

/** "0.5, 0.9" as a list, or a sentence saying what is wrong. Each must be a number strictly between 0 and 1. */
export function parseProbabilities(text: string): string[] | string {
  const parts = text
    .split(/[\s,;]+/)
    .map((t) => t.trim())
    .filter((t) => t !== "");
  if (parts.length === 0) return "Give at least one probability, for example 0.5, 0.9.";
  if (parts.length > 6) return "At most 6 probabilities.";
  for (const t of parts) {
    if (!NUMBER.test(t)) return `"${t}" is not a number.`;
    const [a, b] = t.split("/");
    const v = b === undefined ? Number(t) : Number(a) / Number(b);
    if (!(v > 0 && v < 1)) return `"${t}" must be strictly between 0 and 1.`;
  }
  return parts;
}
