import type { PlotToolArgs } from "./plot-types";

export interface PlotForm {
  expression: string;
  variable: string;
  format: "text" | "latex";
  lower: string;
  upper: string;
  label: string;
}

export const BLANK_PLOT_FORM: PlotForm = {
  expression: "",
  variable: "x",
  format: "text",
  lower: "",
  upper: "",
  label: "",
};

const NAME = /^[A-Za-z][A-Za-z0-9_]{0,31}$/;

/**
 * The request a plot form makes, or the sentence that says what is missing. The window is required and has
 * no default: nothing is filled in for the user.
 */
export function buildPlotRequest(
  form: PlotForm,
): { ok: true; args: PlotToolArgs } | { ok: false; error: string } {
  if (!form.expression.trim()) return { ok: false, error: "Enter the expression." };
  const variable = form.variable.trim();
  if (!NAME.test(variable)) {
    return { ok: false, error: "The variable is a name made of letters and digits." };
  }
  if (!form.lower.trim() || !form.upper.trim()) {
    return { ok: false, error: "Give both ends of the window: Minerva does not choose it." };
  }
  return {
    ok: true,
    args: {
      curves: [
        {
          expression: form.expression.trim(),
          variable,
          format: form.format,
          ...(form.label.trim() ? { label: form.label.trim() } : {}),
        },
      ],
      window: { lower: form.lower.trim(), upper: form.upper.trim() },
    },
  };
}
