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
