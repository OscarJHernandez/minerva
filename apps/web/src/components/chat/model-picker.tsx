"use client";

import type { ChatStatus } from "@/lib/chat-types";
import { hostSummary } from "@/lib/host-load";
import { modelLabel } from "@/lib/model-info";
import { useModelSettings } from "@/lib/model-settings";
import { useLocalModelInfo } from "@/lib/use-model-info";

const LIGHT = { ok: "bg-ok", busy: "bg-warn", down: "bg-bad" } as const;

/** The compact chip in the composer: which model will answer. Opens the settings panel. */
export function ModelPicker({
  status,
  open,
  onToggle,
}: {
  status: ChatStatus | null;
  open: boolean;
  onToggle: () => void;
}) {
  const s = useModelSettings();
  const defaultCloud = status?.providers?.default === "openrouter";
  const cloud = s.touched ? s.provider === "openrouter" : defaultCloud;
  const localName =
    (s.touched && s.localModel) || status?.providers?.ollama.model || status?.model || "model";
  const info = useLocalModelInfo(cloud ? null : status, localName);
  const label = cloud
    ? `OpenRouter · ${s.touched && s.model ? s.model : (status?.providers?.openrouter.default_model ?? "")}`
    : modelLabel(info, localName);
  const hosts = status?.providers?.ollama.hosts ?? [];
  const hostChoice = s.touched && s.provider === "ollama" ? s.host : "";
  const chosenHost =
    hostChoice === "auto"
      ? (hosts.find((h) => h.light === "ok") ?? hosts.find((h) => h.light === "busy"))
      : hosts.find((h) => (hostChoice ? h.label === hostChoice : h.default));
  const hostLight = !cloud && hosts.length >= 2 ? (chosenHost?.light ?? "down") : null;
  const hostName = hostChoice === "auto" ? "auto" : chosenHost?.label;
  const fullLabel = !cloud && hostLight && hostName ? `${label} · ${hostName}` : label;
  const bad = !cloud && status?.providers?.ollama.reachable === false;
  // With several hosts, the tooltip says how busy each one is and how fast it has been answering.
  const tip =
    !cloud && hosts.length >= 2
      ? ["Change model", ...hosts.map(hostSummary)].join("\n")
      : "Change model";
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={open}
      aria-label={`Model: ${fullLabel}. Change model`}
      title={tip}
      className="flex h-9 min-w-0 max-w-[11rem] shrink items-center gap-1.5 rounded-lg px-2.5 text-sm text-muted hover:bg-sunk hover:text-ink sm:max-w-[16rem]"
    >
      <span
        aria-hidden="true"
        className={`h-2 w-2 shrink-0 rounded-full ${hostLight ? LIGHT[hostLight] : bad ? "bg-bad" : cloud ? "bg-warn" : "bg-ok"}`}
      />
      <span className="truncate">{fullLabel}</span>
    </button>
  );
}
