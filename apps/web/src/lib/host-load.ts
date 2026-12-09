import type { HostStatus } from "./chat-types";

/** "CPU 11% · GPU 0% · 56 of 64 GB free": only what the host reported. */
export function hostLoadLine(h: HostStatus): string {
  if (!h.load_reported) return "";
  const parts: string[] = [];
  if (h.cpu_load != null) parts.push(`CPU ${Math.round(h.cpu_load * 100)}%`);
  if (h.gpu_busy != null) parts.push(`GPU ${Math.round(h.gpu_busy)}%`);
  if (h.memory_available_gb != null && h.memory_total_gb != null) {
    parts.push(`${Math.round(h.memory_available_gb)} of ${Math.round(h.memory_total_gb)} GB free`);
  } else if (h.memory_free != null) {
    parts.push(`${Math.round(h.memory_free * 100)}% memory free`);
  }
  return parts.join(" · ");
}

/** 75 -> "1m 15s", 42 -> "42s". */
export function shortDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  return rest ? `${m}m ${rest}s` : `${m}m`;
}

/** "recent replies: 1m 40s (median of 8)", or "" before this server has run a reply there. */
export function hostSpeedLine(h: HostStatus): string {
  if (h.recent_reply_seconds == null || !h.recent_replies) return "";
  const of = h.recent_replies === 1 ? "1 reply" : `median of ${h.recent_replies}`;
  return `recent replies: ${shortDuration(h.recent_reply_seconds)} (${of})`;
}

/** "generates 34 tokens/s · reads prompts at 640 tokens/s (20 calls)": the machine's own speed, or "". */
export function hostTokensLine(h: HostStatus): string {
  if (h.gen_tokens_per_s == null || !h.speed_calls) return "";
  const parts = [`generates ${Math.round(h.gen_tokens_per_s)} tokens/s`];
  if (h.prompt_tokens_per_s != null) {
    parts.push(`reads prompts at ${Math.round(h.prompt_tokens_per_s)} tokens/s`);
  }
  const calls = h.speed_calls === 1 ? "1 call" : `${h.speed_calls} calls`;
  return `${parts.join(" · ")} (${calls})`;
}

/** One line per host for a tooltip: label, reason, load and recent reply times. */
export function hostSummary(h: HostStatus): string {
  return [`${h.label}: ${h.reason}`, hostLoadLine(h), hostTokensLine(h), hostSpeedLine(h)]
    .filter(Boolean)
    .join(" · ");
}
