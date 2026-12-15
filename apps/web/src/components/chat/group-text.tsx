import { Fragment } from "react";
import { Math as Plain } from "@minerva/ui/math";
import { groupLatex, proseSegments } from "@/lib/group-text";

/** A group name or element in the engine's plain notation, typeset; text when it is not in the known notation. */
export function GroupMath({ text }: { text: string }) {
  const latex = groupLatex(text);
  if (latex === null) return <span className="font-mono text-[0.9em]">{text}</span>;
  return <Plain latex={latex} />;
}

/** Names or elements separated by commas; each stays in one piece and the list wraps between them. */
export function GroupList({ items, empty = "e" }: { items: string[]; empty?: string }) {
  if (items.length === 0) return <GroupMath text={empty} />;
  return (
    <span className="inline-flex flex-wrap gap-x-2">
      {items.map((g, i) => (
        <span key={i} className="whitespace-nowrap">
          <GroupMath text={g} />
          {i < items.length - 1 ? "," : ""}
        </span>
      ))}
    </span>
  );
}

/** A sentence from the engine: group notation typeset, backticked spans as formulas or code, never raw backticks. */
export function GroupProse({ text }: { text: string }) {
  return (
    <>
      {proseSegments(text).map((s, i) => (
        <Fragment key={i}>
          {s.kind === "text" ? (
            s.text
          ) : s.kind === "math" ? (
            <Plain latex={s.latex} />
          ) : (
            <code className="font-mono text-[0.9em]">{s.text}</code>
          )}
        </Fragment>
      ))}
    </>
  );
}
