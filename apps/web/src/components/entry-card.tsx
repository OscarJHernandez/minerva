import { Math } from "@minerva/ui/math";
import Link from "next/link";
import type { EntrySummary } from "@/lib/types";
import { VerificationBadge } from "./verification-badge";

export function EntryCard({
  entry,
  notes,
  children,
}: {
  entry: EntrySummary;
  notes?: string;
  children?: React.ReactNode;
}) {
  return (
    <article className="min-w-0 self-start rounded-lg border border-rule bg-raised p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="font-serif text-lg">
          <Link href={`/reference/${entry.id}`} className="hover:text-accent hover:underline">
            {entry.title}
          </Link>
        </h3>
        <VerificationBadge level={entry.verification} />
      </div>
      <Math latex={entry.statement_latex} display />
      {(entry.validity || entry.reference || notes) && (
        <details className="mt-2 border-t border-rule pt-1 text-sm">
          <summary className="cursor-pointer rounded py-1 font-medium text-accent">
            Entry details
          </summary>
          {entry.validity && <p className="mt-1 leading-relaxed text-muted">{entry.validity}</p>}
          {notes && (
            <div className="mt-2">
              <h4 className="font-medium">Handbook notes</h4>
              <p className="whitespace-pre-line leading-relaxed text-muted">{notes}</p>
            </div>
          )}
          {entry.reference && (
            <p className="mt-1 text-xs leading-relaxed text-muted">
              Source: {entry.reference.source}
              {entry.reference.locator ? `, ${entry.reference.locator}` : ""}
            </p>
          )}
        </details>
      )}
      {children}
    </article>
  );
}
