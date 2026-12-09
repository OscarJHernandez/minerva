import type { ReactNode } from "react";
import { CopyMath as Math } from "@/components/copyable-math";
import type { ProblemCardData, ProblemStatement } from "@/lib/chat-types";
import { splitMath } from "@/lib/inline-math";

/** Text with `$...$` formulas drawn as formulas. Nothing here is verified: it is stored text of the collection. */
function Text({ text }: { text: string }) {
  return (
    <>
      {splitMath(text).map((s, i) =>
        s.type === "text" ? (
          <span key={i}>{s.value}</span>
        ) : (
          <Math key={i} latex={s.value} display={s.type === "display_math"} />
        ),
      )}
    </>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-3 first:mt-0">
      <h4 className="text-xs font-semibold uppercase tracking-wide text-muted">{title}</h4>
      <div className="mt-1 text-sm">{children}</div>
    </section>
  );
}

function List({ items }: { items: string[] }) {
  return (
    <ul className="ml-5 list-disc space-y-1">
      {items.map((t, i) => (
        <li key={i}>
          <Text text={t} />
        </li>
      ))}
    </ul>
  );
}

function Statement({ s }: { s: ProblemStatement }) {
  return (
    <div data-testid="problem-statement">
      <Section title="Objective">
        <Text text={s.objective} />
      </Section>
      <Section title="Setting">
        <Text text={s.setting} />
      </Section>
      {s.assumptions.length > 0 && (
        <Section title="Assumptions">
          <ul className="ml-5 list-disc space-y-1">
            {s.assumptions.map((a) => (
              <li key={a.id}>
                <Text text={a.text} />
                {a.alternatives.length > 0 && (
                  <span className="text-muted"> Alternatives: {a.alternatives.join("; ")}.</span>
                )}
              </li>
            ))}
          </ul>
        </Section>
      )}
      {s.definitions.length > 0 && (
        <Section title="Definitions">
          <List items={s.definitions} />
        </Section>
      )}
      {s.constraints.length > 0 && (
        <Section title="Constraints">
          <List items={s.constraints} />
        </Section>
      )}
      {s.questions.length > 0 && (
        <Section title="Questions">
          <ol className="ml-5 list-decimal space-y-1">
            {s.questions.map((q, i) => (
              <li key={i}>
                <Text text={q} />
              </li>
            ))}
          </ol>
        </Section>
      )}
      {s.generalizations.length > 0 && (
        <Section title="Generalizations">
          <ul className="ml-5 list-disc space-y-1.5">
            {s.generalizations.map((g) => (
              <li key={g.title}>
                <strong>{g.title}.</strong> <Text text={g.change} />{" "}
                <span className="text-muted">
                  Caution: <Text text={g.caution} />
                </span>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </div>
  );
}

/**
 * The classic-problem card. It shows stored text and verifies nothing: a statement, a graded hint
 * ("level k of n"), the collection's known solution (labelled as such, only on an explicit request) or the
 * references (those that would reveal the method are held back and counted).
 */
export function ProblemCard({ card, title }: { card: ProblemCardData; title: string }) {
  if (card.action === "not_stored") {
    return (
      <p data-testid="problem-not-stored" className="text-sm">
        Minerva has no stored statement for this problem. It can help you formulate it precisely.
      </p>
    );
  }
  if (card.action === "ambiguous") {
    return (
      <div data-testid="problem-ambiguous" className="text-sm">
        <p>This name could mean more than one stored problem:</p>
        <ul className="ml-5 mt-1 list-disc space-y-1">
          {(card.candidates ?? []).map((t) => (
            <li key={t}>{t}</li>
          ))}
        </ul>
      </div>
    );
  }
  if (card.action === "statement" && card.statement) {
    return <Statement s={card.statement} />;
  }
  if (card.action === "hint") {
    if (!card.hint) {
      return (
        <p data-testid="problem-hint" className="text-sm">
          All {card.total ?? ""} hints of “{title}” have been given.
        </p>
      );
    }
    return (
      <div data-testid="problem-hint" className="text-sm">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted">
          Hint {card.hint.level} of {card.hint.total}
        </p>
        <p className="mt-1">
          <Text text={card.hint.text} />
        </p>
      </div>
    );
  }
  if (card.action === "solution" && card.solution) {
    const sol = card.solution;
    return (
      <div data-testid="problem-solution">
        <p className="rounded border border-border px-2 py-1 text-xs font-semibold uppercase tracking-wide text-muted">
          Known solution, from the collection: shown because you asked for it. Minerva has not
          verified it in this conversation.
        </p>
        <Section title="Summary">
          <Text text={sol.summary} />
        </Section>
        <Section title="Key results">
          <List items={sol.key_results} />
        </Section>
        {sol.conditions.length > 0 && (
          <Section title="Conditions">
            <List items={sol.conditions} />
          </Section>
        )}
        <Section title="Method">
          <Text text={sol.method} />
        </Section>
        {sol.notes.length > 0 && (
          <Section title="Notes">
            <List items={sol.notes} />
          </Section>
        )}
        {sol.verified_by.length > 0 && (
          <Section title="Could be checked with">
            <List items={sol.verified_by} />
          </Section>
        )}
      </div>
    );
  }
  if (card.action === "references") {
    return (
      <div data-testid="problem-references" className="text-sm">
        <ul className="ml-5 list-disc space-y-1">
          {(card.references ?? []).map((r) => (
            <li key={r.id}>
              {r.citation}
              {r.locator ? `, ${r.locator}` : ""}
              {!r.verified && <span className="text-muted"> (not verified)</span>}
              {r.note && <span className="text-muted"> {r.note}</span>}
            </li>
          ))}
        </ul>
        {(card.withheld ?? 0) > 0 && (
          <p className="mt-2 text-muted">
            {card.withheld} further reference(s) held back: their titles would reveal the method.
            They are shown with the solution, or after two hints.
          </p>
        )}
      </div>
    );
  }
  return null;
}
