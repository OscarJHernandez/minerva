"use client";

import { useState } from "react";
import type { AnswerRating } from "@/lib/chat-types";

const reasons = {
  wrong_result: "Wrong mathematical result",
  explanation: "Incorrect explanation",
  misunderstood: "Misunderstood my question",
  assumptions: "Wrong assumptions",
  missing_capability: "Missing capability",
  slow: "Too slow",
} satisfies Record<Exclude<AnswerRating, "helpful">, string>;

export function AnswerFeedback({
  rating,
  onRate,
}: {
  rating?: AnswerRating | null;
  onRate: (rating: AnswerRating | null) => Promise<void>;
}) {
  const [saving, setSaving] = useState(false);
  const [failed, setFailed] = useState(false);
  async function save(next: AnswerRating | null) {
    setSaving(true);
    setFailed(false);
    try {
      await onRate(next);
    } catch {
      setFailed(true);
    } finally {
      setSaving(false);
    }
  }
  return (
    <fieldset disabled={saving} className="flex flex-wrap items-center gap-2 text-xs text-muted">
      <legend className="sr-only">Rate this answer</legend>
      <button
        type="button"
        className="rounded px-2 py-1 hover:bg-sunk aria-pressed:bg-accent-soft aria-pressed:text-ink"
        aria-pressed={rating === "helpful"}
        onClick={() => void save(rating === "helpful" ? null : "helpful")}
      >
        Helpful
      </button>
      <select
        aria-label="What went wrong?"
        className="min-w-0 max-w-full rounded border border-rule bg-raised px-1 py-1"
        value={rating && rating !== "helpful" ? rating : ""}
        onChange={(event) => void save((event.target.value as AnswerRating) || null)}
      >
        <option value="" disabled>
          What went wrong?
        </option>
        {Object.entries(reasons).map(([key, label]) => (
          <option key={key} value={key}>
            {label}
          </option>
        ))}
      </select>
      {rating && (
        <button
          type="button"
          className="text-accent hover:underline"
          onClick={() => void save(null)}
        >
          Clear feedback
        </button>
      )}
      {failed && (
        <span role="alert" className="text-bad">
          Feedback could not be saved. Try again.
        </span>
      )}
    </fieldset>
  );
}
