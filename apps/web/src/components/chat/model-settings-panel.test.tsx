import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatStatus, HostStatus } from "@/lib/chat-types";
import { modelSettings, providerChoice } from "@/lib/model-settings";
import { ModelPicker } from "./model-picker";
import { ModelSettingsPanel } from "./model-settings-panel";

const status = (over: Partial<ChatStatus["providers"] & object> = {}): ChatStatus => ({
  enabled: true,
  mode: "ollama",
  model: "minerva",
  providers: {
    default: "ollama",
    ollama: { available: true, model: "minerva", reachable: true },
    openrouter: {
      available: true,
      byok: true,
      server_key_for_you: false,
      default_model: "openai/gpt-4.1-mini",
      models: ["openai/gpt-4.1-mini", "google/gemini-2.5-flash"],
      zdr: false,
      data_collection: "deny",
    },
    ...over,
  },
});

beforeEach(() => modelSettings.clear());
afterEach(() => vi.restoreAllMocks());

describe("model settings", () => {
  it("uses the server default until the user picks something", () => {
    expect(providerChoice(modelSettings.get())).toBeUndefined();
    modelSettings.useLocal();
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama" });
  });

  it("will not use OpenRouter without a key, a model and consent", () => {
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    const use = screen.getByRole("button", { name: "Use OpenRouter" });
    expect(use).toBeDisabled();
    fireEvent.change(screen.getByLabelText(/API key/), { target: { value: "sk-or-abc" } });
    expect(use).toBeDisabled();
    fireEvent.click(screen.getByRole("checkbox"));
    expect(use).toBeEnabled();
    fireEvent.click(use);
    expect(providerChoice(modelSettings.get())).toEqual({
      kind: "openrouter",
      model: "openai/gpt-4.1-mini",
      api_key: "sk-or-abc",
      cloud_consent: true,
    });
  });

  it("switches back to the local model in one click", () => {
    modelSettings.useCloud("openai/gpt-4.1-mini");
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    fireEvent.click(screen.getByRole("button", { name: "Use local model" }));
    expect(modelSettings.get().provider).toBe("ollama");
  });

  it("rejects a malformed custom model id", () => {
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "__custom__" } });
    fireEvent.change(screen.getByLabelText(/Custom model id/), { target: { value: "bad id;" } });
    fireEvent.change(screen.getByLabelText(/API key/), { target: { value: "k" } });
    fireEvent.click(screen.getByRole("checkbox"));
    expect(screen.getByRole("button", { name: "Use OpenRouter" })).toBeDisabled();
  });

  it("keeps the key and consent out of every browser storage", () => {
    const local = vi.spyOn(Storage.prototype, "setItem");
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    fireEvent.change(screen.getByLabelText(/API key/), { target: { value: "sk-or-secret" } });
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Use OpenRouter" }));
    const written = local.mock.calls.map((c) => c.join("="));
    expect(written.join()).not.toContain("sk-or-secret");
    expect(document.cookie).not.toContain("sk-or-secret");
    modelSettings.clear();
    expect(modelSettings.get().apiKey).toBe("");
  });

  it("tests the connection and shows the result", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ ok: true, message: "Connected.", credit_remaining: 3 }), {
        status: 200,
      }),
    );
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    fireEvent.change(screen.getByLabelText(/API key/), { target: { value: "sk-or-abc" } });
    fireEvent.click(screen.getByRole("button", { name: "Test connection" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Connected."));
  });

  it("offers no OpenRouter when the server has not enabled it", () => {
    const s = status();
    s.providers!.openrouter.available = false;
    render(<ModelSettingsPanel status={s} onClose={() => undefined} />);
    expect(screen.queryByText("OpenRouter")).not.toBeInTheDocument();
    expect(screen.getByText(/not enabled on this server/)).toBeInTheDocument();
  });

  it("the picker chip names the provider and model", () => {
    render(<ModelPicker status={status()} open={false} onToggle={() => undefined} />);
    // the server did not report an identity: the chip says so instead of showing the alias as if it were the model
    expect(screen.getByRole("button")).toHaveTextContent("minerva · identity not reported");
  });

  it("the picker chip names the weights when the host reported them", () => {
    const s = status();
    s.identity = {
      provider: "ollama",
      alias: "minerva",
      hosted: false,
      known: true,
      base_model: "gemma4:26b",
      digest: "149a0ff8a1ca",
    };
    render(<ModelPicker status={s} open={false} onToggle={() => undefined} />);
    expect(screen.getByRole("button")).toHaveTextContent("gemma4:26b · local");
    expect(screen.getByRole("button")).not.toHaveTextContent(/^minerva$/);
  });
});

describe("choosing a local model", () => {
  const withModels = () =>
    status({
      ollama: {
        available: true,
        model: "minerva",
        reachable: true,
        models: [
          { name: "qwen3:8b", recommended: true, note: "Tool calling; good general maths" },
          { name: "minerva", recommended: false, note: "" },
        ],
        suggested: [{ family: "llama3.1", note: "Tool calling" }],
      },
    });

  it("lists installed models with the recommended ones marked, and sends the choice", () => {
    render(<ModelSettingsPanel status={withModels()} onClose={() => undefined} />);
    expect(screen.getByRole("option", { name: /qwen3:8b · recommended/ })).toBeInTheDocument();
    expect(screen.getByText(/Recommended, not installed here.*llama3\.1/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Installed models"), { target: { value: "qwen3:8b" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch model" }));
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama", model: "qwen3:8b" });
  });

  it("choosing the server's own model sends no model name", () => {
    modelSettings.useLocal("qwen3:8b");
    render(<ModelSettingsPanel status={withModels()} onClose={() => undefined} />);
    fireEvent.change(screen.getByLabelText("Installed models"), { target: { value: "minerva" } });
    fireEvent.click(screen.getByRole("button", { name: "Switch model" }));
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama" });
  });
});

describe("model size and parameters", () => {
  it("shows the size the host reported and the effective parameters", () => {
    const st = status({
      ollama: {
        available: true,
        model: "minerva",
        reachable: true,
        models: [
          {
            name: "minerva",
            recommended: false,
            note: "",
            size_bytes: 9e9,
            size_vram_bytes: 6e9,
            loaded: true,
          },
        ],
      },
    });
    st.params = {
      defaults: { num_ctx: 32768, temperature: 0.2 } as never,
      editable: [],
      num_ctx_max: 65536,
    };
    render(<ModelSettingsPanel status={st} onClose={() => undefined} />);
    expect(screen.getByTestId("model-memory")).toHaveTextContent(
      "9.0 GB in memory (6.0 GB on the GPU)",
    );
    expect(screen.getByTestId("model-params")).toHaveTextContent("32,768 tokens");
  });

  it("says nothing about memory when the host reported none", () => {
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    expect(screen.queryByTestId("model-memory")).toBeNull();
  });
});

const host = (over: Partial<HostStatus>): HostStatus => ({
  label: "main",
  default: true,
  reachable: true,
  has_model: true,
  digest: "abc",
  same_model: true,
  warm: true,
  other_models_loaded: 0,
  running_turns: 0,
  load_reported: true,
  cpu_load: 0.12,
  gpu_busy: 40,
  memory_free: 0.55,
  light: "ok",
  reason: "idle",
  ...over,
});

const withHosts = (hosts: HostStatus[]) =>
  status({
    ollama: { available: true, model: "minerva", reachable: true, hosts },
  });

const twoHosts = [
  host({}),
  host({
    label: "laptop",
    default: false,
    light: "busy",
    reason: "CPU load 75%",
    same_model: false,
  }),
  host({
    label: "old",
    default: false,
    light: "down",
    reason: "not reachable",
    load_reported: false,
  }),
];

describe("host chooser", () => {
  it("shows nothing new without a hosts list", () => {
    render(<ModelSettingsPanel status={status()} onClose={() => undefined} />);
    expect(screen.queryByTestId("host-chooser")).toBeNull();
    render(<ModelPicker status={status()} open={false} onToggle={() => undefined} />);
    expect(screen.getByRole("button", { name: /Model: .*Change model/ }).textContent).not.toContain(
      "main",
    );
  });

  it("lists hosts with lights, reasons and load, and disables a down host", () => {
    render(<ModelSettingsPanel status={withHosts(twoHosts)} onClose={() => undefined} />);
    expect(screen.getByRole("radio", { name: /Auto/ })).toBeInTheDocument();
    expect(screen.getByText("main (default)")).toBeInTheDocument();
    expect(screen.getByText(/CPU load 75%/)).toBeInTheDocument();
    expect(screen.getAllByText(/CPU 12% · GPU 40% · 55% memory free/).length).toBe(2);
    expect(screen.getByText(/different weights from the default host/)).toBeInTheDocument();
    const lights = Array.from(document.querySelectorAll("[data-light]")).map((e) => e.className);
    expect(lights[0]).toContain("bg-ok");
    expect(lights[1]).toContain("bg-warn");
    expect(lights[2]).toContain("bg-bad");
    expect(screen.getByRole("radio", { name: /old/ })).toBeDisabled();
  });

  it("shows memory in GB and recent reply times when the server reports them", () => {
    const hosts = [
      host({
        memory_total_gb: 130.1,
        memory_available_gb: 126.3,
        recent_reply_seconds: 101,
        recent_replies: 8,
      }),
      host({ label: "laptop", default: false }),
    ];
    render(<ModelSettingsPanel status={withHosts(hosts)} onClose={() => undefined} />);
    expect(screen.getByText(/CPU 12% · GPU 40% · 126 of 130 GB free/)).toBeInTheDocument();
    expect(screen.getByText("recent replies: 1m 41s (median of 8)")).toBeInTheDocument();
    expect(screen.queryAllByText(/recent replies/).length).toBe(1);
  });

  it("puts each host's load in the chip's tooltip", () => {
    render(<ModelPicker status={withHosts(twoHosts)} open={false} onToggle={() => undefined} />);
    const tip = screen.getByRole("button").getAttribute("title") ?? "";
    expect(tip).toContain("main: idle · CPU 12% · GPU 40% · 55% memory free");
    expect(tip).toContain("laptop: CPU load 75%");
    expect(tip).toContain("old: not reachable");
  });

  it("sends the chosen host, and auto", () => {
    render(<ModelSettingsPanel status={withHosts(twoHosts)} onClose={() => undefined} />);
    fireEvent.click(screen.getByRole("radio", { name: /laptop/ }));
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama", host: "laptop" });
    fireEvent.click(screen.getByRole("radio", { name: /Auto/ }));
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama", host: "auto" });
    fireEvent.click(screen.getByRole("radio", { name: /main/ }));
    expect(providerChoice(modelSettings.get())).toEqual({ kind: "ollama" });
  });

  it("puts the host on the chip", () => {
    const st = withHosts(twoHosts);
    const { rerender } = render(
      <ModelPicker status={st} open={false} onToggle={() => undefined} />,
    );
    expect(screen.getByRole("button").textContent).toContain("· main");
    modelSettings.useHost("laptop");
    rerender(<ModelPicker status={st} open={false} onToggle={() => undefined} />);
    expect(screen.getByRole("button").textContent).toContain("· laptop");
    expect(document.querySelector("span.bg-warn")).not.toBeNull();
    modelSettings.useHost("auto");
    rerender(<ModelPicker status={st} open={false} onToggle={() => undefined} />);
    expect(screen.getByRole("button").textContent).toContain("· auto");
    expect(document.querySelector("span.bg-ok")).not.toBeNull();
  });
});
