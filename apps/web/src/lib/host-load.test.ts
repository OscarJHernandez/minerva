import { describe, expect, it } from "vitest";
import type { HostStatus } from "./chat-types";
import {
  hostLoadLine,
  hostSpeedLine,
  hostSummary,
  hostTokensLine,
  shortDuration,
} from "./host-load";

const host = (over: Partial<HostStatus>): HostStatus => ({
  label: "box-b",
  default: false,
  reachable: true,
  has_model: true,
  digest: "abc",
  same_model: true,
  warm: false,
  other_models_loaded: 0,
  running_turns: 0,
  load_reported: true,
  cpu_load: 0.106,
  gpu_busy: 0,
  memory_free: 0.88,
  light: "ok",
  reason: "free (the model loads on first use)",
  ...over,
});

describe("host load and speed", () => {
  it("shows memory in GB when the host reports it, else the share", () => {
    expect(hostLoadLine(host({ memory_total_gb: 63.8, memory_available_gb: 56.2 }))).toBe(
      "CPU 11% · GPU 0% · 56 of 64 GB free",
    );
    expect(hostLoadLine(host({}))).toBe("CPU 11% · GPU 0% · 88% memory free");
    expect(hostLoadLine(host({ load_reported: false }))).toBe("");
  });

  it("states recent reply times as a median and says nothing before any reply", () => {
    expect(hostSpeedLine(host({ recent_reply_seconds: 100.4, recent_replies: 8 }))).toBe(
      "recent replies: 1m 40s (median of 8)",
    );
    expect(hostSpeedLine(host({ recent_reply_seconds: 42, recent_replies: 1 }))).toBe(
      "recent replies: 42s (1 reply)",
    );
    expect(hostSpeedLine(host({}))).toBe("");
    expect(hostSpeedLine(host({ recent_reply_seconds: null, recent_replies: 0 }))).toBe("");
  });

  it("states the machine's own token speeds, and nothing before any call", () => {
    expect(
      hostTokensLine(host({ gen_tokens_per_s: 34.5, prompt_tokens_per_s: 644, speed_calls: 20 })),
    ).toBe("generates 35 tokens/s · reads prompts at 644 tokens/s (20 calls)");
    expect(hostTokensLine(host({ gen_tokens_per_s: 29.9, speed_calls: 1 }))).toBe(
      "generates 30 tokens/s (1 call)",
    );
    expect(hostTokensLine(host({}))).toBe("");
  });

  it("formats durations", () => {
    expect(shortDuration(0)).toBe("0s");
    expect(shortDuration(59.6)).toBe("1m");
    expect(shortDuration(252)).toBe("4m 12s");
  });

  it("joins one host into one tooltip line", () => {
    expect(hostSummary(host({ recent_reply_seconds: 252, recent_replies: 6 }))).toBe(
      "box-b: free (the model loads on first use) · CPU 11% · GPU 0% · 88% memory free · recent replies: 4m 12s (median of 6)",
    );
  });
});
