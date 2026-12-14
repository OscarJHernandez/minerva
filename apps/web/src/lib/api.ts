import type { ApproximationReport, ApproximationRequest } from "./approximation-types";
import type { DiscoveryReport } from "./chat-types";
import type { StatMechRequest, StatMechResult } from "./statmech-types";
import type { TelescopingRequest, TelescopingResult } from "./telescoping-types";
import type {
  OdeAnalysis,
  OdeAnalyzeInput,
  OdeInput,
  OdeNumericInput,
  OdeNumericReport,
  OdeSolution,
  OdeSolveInput,
} from "./ode-types";
import type {
  ApplyIdentityResult,
  Assumptions,
  Derivation,
  DerivationSummary,
  DiffVariable,
  DifferentiateResult,
  DistributionRequest,
  DistributionResult,
  ExpectationRequest,
  ExpectationResult,
  HistoryItem,
  IntegrateResult,
  IdentitiesResult,
  IsolateResult,
  MatrixCalculusResult,
  GeometryRequest,
  GeometryResult,
  VectorRequest,
  VectorResult,
  MatrixRequest,
  SeriesResult,
  SimplifyGoal,
  SimplifyResult,
  StatModelRequest,
  StatModelResult,
  StepResult,
  SumsRequest,
  SumsResult,
  User,
} from "./types";
import type { ComplexPlaneArgs, ComplexPlaneResult } from "./complex-plane-types";
import type { PlotResult, PlotToolArgs } from "./plot-types";
import type { VariationReport, VariationRequest } from "./variation-types";

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Browser-side client. All calls go to same-origin `/api/*`, which the proxy forwards to the API. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    credentials: "same-origin",
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (response.status === 204) return undefined as T;
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(response.status, extractDetail(body, response.status));
  }
  return body as T;
}

export function extractDetail(body: unknown, status: number): string {
  if (typeof body === "object" && body !== null && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown };
      if (typeof first?.msg === "string") return first.msg;
    }
  }
  return `Request failed (${status})`;
}

export interface ChatResultSource {
  conversation_id: string;
  card_id: string;
}

export interface ChatResult {
  operation: "simplify" | "differentiate" | "series" | "integrate";
  result_text: string;
  result_latex: string | null;
  original_request: { assumptions: Assumptions };
  restrictions_latex?: string[];
  conditions_latex?: string[];
  restrictions_complete?: boolean;
}

export interface ComputeInput {
  chat_source?: ChatResultSource;
  input: string;
  assumptions: Assumptions;
  /** Defaults to LaTeX. The Workbench continues a step from its text form, which re-reads exactly. */
  format?: "latex" | "text";
  save?: boolean;
  /** Save the call as a step of this derivation, optionally continuing from one of its steps. */
  derivation_id?: string;
  parent_id?: string;
}

export interface ConservedInput {
  function: string;
  system: "lagrangian" | "hamiltonian";
  coordinates: string[];
  momenta?: string[] | null;
  angles?: string[];
  budget?: "quick" | "standard" | "thorough";
  /** Advanced: search exactly one family instead of the ladder. */
  pins?: {
    degree?: number | null;
    power_bound?: number | null;
    harmonics?: number | null;
    time_degree?: number | null;
  } | null;
}

export interface SimplifyInput extends ComputeInput {
  goal?: SimplifyGoal;
  target?: string[];
}

/** The part of an expression a step acts on, as `subterms` listed it. */
export interface PartSelection {
  path: number[];
  args: number[] | null;
  expected_latex: string;
}

export interface RewriteBody {
  action: "simplify" | "expand" | "factor" | "cancel" | "collect" | "rule" | "replace";
  /** `replace` ("rewrite as"): the form the part should become; the server verifies it. */
  target?: string;
  rule_id?: string;
  reverse?: boolean;
  selection?: PartSelection;
  part?: string;
  occurrence?: number;
  by?: string[];
}

export const api = {
  chatResult: (source: ChatResultSource) =>
    request<ChatResult>("/v1/compute/chat-result", {
      method: "POST",
      body: JSON.stringify(source),
    }),
  inspect: (c: ComputeInput, signal: AbortSignal, target?: "latex" | "text") =>
    request<{ status: string; message: string; read_as: string | null; converted: string | null }>(
      "/v1/compute/inspect",
      { method: "POST", body: JSON.stringify({ ...c, target }), signal },
    ),
  me: () => request<User>("/v1/auth/me"),
  login: (email: string, password: string) =>
    request<User>("/v1/auth/login", { method: "POST", body: JSON.stringify({ email, password }) }),
  register: (email: string, password: string) =>
    request<User>("/v1/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  logout: () => request<void>("/v1/auth/logout", { method: "POST" }),
  simplify: (c: SimplifyInput) =>
    request<SimplifyResult>("/v1/compute/simplify", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c }),
    }),
  differentiate: (c: ComputeInput, variables: DiffVariable[]) =>
    request<DifferentiateResult>("/v1/compute/differentiate", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, variables }),
    }),
  series: (c: ComputeInput, variable: string, point: string, order: number) =>
    request<SeriesResult>("/v1/compute/series", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, variable, point, order }),
    }),
  integrate: (
    c: ComputeInput,
    variable: string,
    bounds?: { lower: string; upper: string },
    strategy?: string,
  ) =>
    request<IntegrateResult>("/v1/compute/integrate", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, variable, ...bounds, strategy }),
    }),
  odeAnalyze: (req: OdeInput | OdeAnalyzeInput) =>
    request<OdeAnalysis>("/v1/compute/ode/analyze", { method: "POST", body: JSON.stringify(req) }),
  odeSolve: (req: OdeInput | OdeSolveInput) =>
    request<OdeSolution>("/v1/compute/ode/solve", { method: "POST", body: JSON.stringify(req) }),
  odeNumeric: (req: OdeNumericInput) =>
    request<OdeNumericReport>("/v1/compute/ode/numeric", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  matrix: (c: ComputeInput, req: MatrixRequest) =>
    request<MatrixCalculusResult>("/v1/compute/matrix", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...req }),
    }),
  conserved: (c: ConservedInput) =>
    request<DiscoveryReport>("/v1/compute/conserved", {
      method: "POST",
      body: JSON.stringify(c),
    }),
  approximation: (req: ApproximationRequest) =>
    request<ApproximationReport>("/v1/compute/approximation", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  plot: (req: PlotToolArgs) =>
    request<PlotResult>("/v1/compute/plot", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  complexPlane: (req: ComplexPlaneArgs) =>
    request<ComplexPlaneResult>("/v1/compute/complex-plane", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  telescoping: (req: TelescopingRequest) =>
    request<TelescopingResult>("/v1/compute/telescoping", {
      method: "POST",
      body: JSON.stringify(req),
    }),
  geometry: (req: GeometryRequest, link?: { derivation_id?: string; save?: boolean }) =>
    request<GeometryResult>("/v1/compute/geometry", {
      method: "POST",
      body: JSON.stringify({ ...req, format: "latex", ...link }),
    }),
  vector: (
    req: VectorRequest,
    link?: { derivation_id?: string; parent_id?: string; save?: boolean },
  ) =>
    request<VectorResult>("/v1/compute/vector", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...req, ...link }),
    }),
  /** One step of a variational derivation: the whole functional is sent every time (nothing is remembered). */
  variation: (req: VariationRequest, link?: { derivation_id?: string; parent_id?: string }) =>
    request<VariationReport>("/v1/compute/variation", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...req, ...link, save: true }),
    }),
  sums: (c: ComputeInput, req: SumsRequest) =>
    request<SumsResult>("/v1/compute/sums", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...req }),
    }),
  expectation: (c: ComputeInput, req: ExpectationRequest) =>
    request<ExpectationResult>("/v1/compute/expectation", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...req }),
    }),
  statistics: (
    req: StatModelRequest,
    link?: { derivation_id?: string; parent_id?: string; save?: boolean },
  ) =>
    request<StatModelResult>("/v1/compute/statistics", {
      method: "POST",
      body: JSON.stringify({ ...req, ...link }),
    }),
  statmech: (
    req: StatMechRequest,
    link?: { derivation_id?: string; parent_id?: string; save?: boolean },
  ) =>
    request<StatMechResult>("/v1/compute/statmech", {
      method: "POST",
      body: JSON.stringify({ ...req, ...link }),
    }),
  distribution: (c: ComputeInput, req: DistributionRequest) =>
    request<DistributionResult>("/v1/compute/distribution", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...req }),
    }),
  identities: (c: ComputeInput) =>
    request<IdentitiesResult>("/v1/compute/identities", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c }),
    }),
  applyIdentity: (c: ComputeInput, ruleId: string) =>
    request<ApplyIdentityResult>("/v1/compute/apply-identity", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, rule_id: ruleId }),
    }),
  substitute: (c: ComputeInput, relations: string[], order?: "given" | "simultaneous") =>
    request<StepResult>("/v1/compute/substitute", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, relations, order }),
    }),
  rewrite: (c: ComputeInput, body: RewriteBody) =>
    request<StepResult>("/v1/compute/rewrite", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...body }),
    }),
  subterms: (
    c: Pick<ComputeInput, "input" | "assumptions" | "format">,
    options: { find?: string; rule_id?: string } = {},
  ) =>
    request<StepResult>("/v1/compute/subterms", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, ...options }),
    }),
  isolate: (c: ComputeInput, variable: string) =>
    request<IsolateResult>("/v1/compute/isolate", {
      method: "POST",
      body: JSON.stringify({ format: "latex", ...c, variable }),
    }),
  createDerivation: () => request<Derivation>("/v1/derivations", { method: "POST" }),
  derivations: () => request<DerivationSummary[]>("/v1/derivations"),
  derivation: (id: string) => request<Derivation>(`/v1/derivations/${id}`),
  deleteDerivation: (id: string) => request<void>(`/v1/derivations/${id}`, { method: "DELETE" }),
  history: (limit = 50) => request<HistoryItem[]>(`/v1/history?limit=${limit}`),
  /** Hides the step and the steps that continued it; the answer names them. Undo with `restore*`. */
  deleteHistoryItem: (id: string) =>
    request<{ ids: string[] }>(`/v1/history/${id}`, { method: "DELETE" }),
  restoreHistoryItem: (id: string) =>
    request<{ ids: string[] }>(`/v1/history/${id}/restore`, { method: "POST" }),
  restoreDerivation: (id: string) =>
    request<{ ids: string[] }>(`/v1/derivations/${id}/restore`, { method: "POST" }),
  clearHistory: () => request<void>("/v1/history", { method: "DELETE" }),
};
