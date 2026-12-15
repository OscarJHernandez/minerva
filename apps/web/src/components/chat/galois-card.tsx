import { CopyMath as Math } from "@/components/copyable-math";
import { Math as Plain } from "@minerva/ui/math";
import type {
  GaloisCorrespondence,
  GaloisElement,
  GaloisFrobenius,
  GaloisRadicals,
  GaloisReport,
} from "@/lib/chat-types";
import { StatusPill } from "../result-panel";

/** Above this order the card lists generators, not every element. */
const MAX_LISTED = 24;

function yesNo(v: boolean | null): string {
  return v === null ? "not decided" : v ? "yes" : "no";
}

/** What one permutation does to each numbered root, as `r_i ↦ r_j` pieces that never break inside (phone width). */
function MappingPieces({ mapping }: { mapping: number[] }) {
  return (
    <span className="inline-flex flex-wrap gap-x-2">
      {mapping.map((j, i) => (
        <span key={i} className="whitespace-nowrap">
          <Plain latex={`r_{${i + 1}} \\mapsto r_{${j}}`} />
        </span>
      ))}
    </span>
  );
}

/** `⟨(1 2 3 4), (1 2)⟩`: tells conjugate subgroups of the same name apart. */
function generatedBy(generators: string[]): string {
  return `\\langle ${generators.map((g) => g.replace(/ /g, "\\,")).join(",\\ ")} \\rangle`;
}

function ElementRow({ e }: { e: GaloisElement }) {
  return (
    <tr className="border-t border-rule align-top">
      <td className="pr-3">
        <Math latex={e.cycles === "e" ? "e" : e.cycles_latex} />
      </td>
      <td className="pr-3 text-muted">{e.order}</td>
      <td className="pr-3 text-muted">{e.even ? "even" : "odd"}</td>
      <td>
        <MappingPieces mapping={e.mapping} />
      </td>
    </tr>
  );
}

/** Subgroup generators in cycle notation, never broken across lines. */
function Generators({ generators }: { generators: string[] }) {
  if (generators.length === 0) return <span className="text-muted">identity</span>;
  return (
    <span className="inline-flex flex-wrap gap-x-2">
      {generators.map((g) => (
        <span key={g} className="whitespace-nowrap font-mono text-xs">
          {g}
        </span>
      ))}
    </span>
  );
}

/** The Galois correspondence: each subgroup H with the minimal polynomial of a primitive element of its fixed field. */
function CorrespondenceView({ c }: { c: GaloisCorrespondence }) {
  const label = new Map(c.rows.map((r) => [r.id, r.subgroup.name_latex]));
  return (
    <div className="mt-4" data-view="correspondence">
      <h4 className="text-xs font-medium text-muted">
        Subgroups and their fixed fields ({c.total_subgroups} subgroups
        {c.up_to_conjugacy ? ", listed up to conjugacy" : ""})
      </h4>
      <div className="mt-1 overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-muted">
              <th className="pr-3 font-medium">H</th>
              <th className="pr-3 font-medium">Order</th>
              <th className="pr-3 font-medium">Index</th>
              <th className="pr-3 font-medium">Normal</th>
              <th className="pr-3 font-medium">Generators</th>
              <th className="pr-3 font-medium">Primitive element</th>
              <th className="font-medium">Minimal polynomial</th>
            </tr>
          </thead>
          <tbody>
            {c.rows.map((r) => (
              <tr key={r.id} className="border-t border-rule align-top">
                <td className="pr-3">
                  <Math latex={r.subgroup.name_latex} />
                  {r.conjugates > 1 && (
                    <span className="text-xs text-muted"> ({r.conjugates} conjugates)</span>
                  )}
                </td>
                <td className="pr-3 text-muted">{r.subgroup.order}</td>
                <td className="pr-3 text-muted">{r.index}</td>
                <td className="pr-3 text-muted">{r.normal ? "yes" : "no"}</td>
                <td className="pr-3">
                  <Generators generators={r.subgroup.generators} />
                </td>
                <td className="pr-3">
                  {r.primitive_latex ? (
                    <div className="max-w-[18rem] overflow-x-auto">
                      <Plain latex={`\\theta = ${r.primitive_latex}`} />
                    </div>
                  ) : (
                    <span className="text-muted">{r.index === 1 ? "—" : "not shown"}</span>
                  )}
                  {r.primitive_value && (
                    <div className="font-mono text-xs text-muted">≈ {r.primitive_value}</div>
                  )}
                </td>
                <td>
                  {r.status === "verified" && r.minimal_polynomial_latex ? (
                    <Math latex={r.minimal_polynomial_latex} />
                  ) : r.status === "verified" ? (
                    <span className="text-muted">{r.reason || "Q"}</span>
                  ) : (
                    <span className="text-xs text-muted">
                      {r.status === "not_computed" ? "not computed" : "not verified"}: {r.reason}
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {c.edges.length > 0 && (
        <p className="mt-2 text-xs text-muted">
          Maximal inclusions:{" "}
          {c.edges.map(([a, b], i) => (
            <span key={`${a}-${b}`} className="whitespace-nowrap">
              {i > 0 && ", "}
              <Plain latex={`${label.get(a ?? 0) ?? a} \\supset ${label.get(b ?? 0) ?? b}`} />
            </span>
          ))}
          . A normal subgroup has a fixed field that is Galois over Q.
        </p>
      )}
      {c.notes.length > 0 && (
        <ul className="mt-1 list-disc pl-5 text-xs text-muted">
          {c.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

const pct = (x: number): string => `${(100 * x).toFixed(1)}%`;

/** Factoring modulo primes against the cycle shapes of the group (Dedekind, Chebotarev). */
function FrobeniusView({ f }: { f: GaloisFrobenius }) {
  return (
    <div className="mt-4" data-view="frobenius">
      <h4 className="text-xs font-medium text-muted">
        Factorisation modulo {f.primes_used} primes (up to {f.last_prime})
      </h4>
      <div className="mt-1 overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left text-xs text-muted">
              <th className="pr-3 font-medium">Cycle shape</th>
              <th className="pr-3 font-medium">Primes</th>
              <th className="pr-3 font-medium">Observed</th>
              <th className="font-medium">In the group</th>
            </tr>
          </thead>
          <tbody>
            {f.shapes.map((s) => (
              <tr key={s.shape} className="border-t border-rule">
                <td className="pr-3">{s.shape}</td>
                <td className="pr-3 text-muted">{s.count}</td>
                <td className="pr-3 text-muted">{pct(s.observed_fraction)}</td>
                <td className="text-muted">
                  {s.in_group ? pct(s.group_fraction) : "not a shape of the group"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-muted">
        Largest gap between observed and group share: {pct(f.max_deviation)} (a measurement, not a
        bound). Primes skipped because they divide the discriminant or the leading coefficient:{" "}
        {f.ramified.length > 0 ? f.ramified.join(", ") : "none"}.
      </p>
      {f.first_primes.length > 0 && (
        <ul className="mt-2 font-mono text-xs">
          {f.first_primes.map((p) => (
            <li key={p.prime} className="whitespace-normal">
              p = {p.prime}: {p.factorization}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** The tower of radical extensions and the explicit root formulas the engine verified (or why there are none). */
function RadicalsView({ r }: { r: GaloisRadicals }) {
  return (
    <div className="mt-4" data-view="radicals">
      <h4 className="text-xs font-medium text-muted">Roots by radicals</h4>
      {r.explanation && <p className="mt-1 text-sm">{r.explanation}</p>}
      {r.tower.length > 0 && (
        <ol className="mt-2 list-decimal pl-5 text-sm">
          {r.tower.map((t, i) => (
            <li key={i}>
              Adjoin a {t.prime}-th root for the factor <Math latex={t.factor} />:{" "}
              <Math latex={t.group_before.name_latex} /> ▷ <Math latex={t.group_after.name_latex} />
              , degree {t.field_degree_before} → {t.field_degree_after}
              {t.lagrange.length > 0 && (
                <span className="block font-mono text-xs text-muted">
                  {t.lagrange.map((l) => `ℓ${l.k}^${t.prime} = ${l.power}`).join("; ")}
                </span>
              )}
            </li>
          ))}
        </ol>
      )}
      {r.steps.length > 0 && (
        <ul className="mt-2 list-disc pl-5 text-sm">
          {r.steps.map((st, i) => (
            <li key={i}>
              <Math latex={st.adjoin_latex} />
              {st.resolvent_latex && (
                <>
                  , from <Math latex={st.resolvent_latex} />
                </>
              )}
              {st.power_latex && (
                <>
                  , with <Math latex={st.power_latex} />
                </>
              )}
            </li>
          ))}
        </ul>
      )}
      {r.definitions.length > 0 && (
        <ul className="mt-2 space-y-1 text-sm">
          {r.definitions.map((d, i) => (
            <li key={i} className="overflow-x-auto">
              <Math latex={`${d.name_latex} = ${d.latex}`} />
            </li>
          ))}
        </ul>
      )}
      {r.formulas.length > 0 && (
        <div className="mt-2 space-y-1 text-sm">
          {r.formulas.map((f) => (
            <div key={f.label} className="overflow-x-auto">
              <Math latex={f.latex} />
            </div>
          ))}
          <p className="text-xs text-muted">
            Each formula equals its numbered root at {r.formulas[0]?.verified_digits.join(" and ")}{" "}
            digits (checked numerically, not proved).
          </p>
        </div>
      )}
      {!r.explicit && r.explicit_reason && (
        <p className="mt-2 text-xs text-muted">No explicit formula is shown: {r.explicit_reason}</p>
      )}
      {r.branch_note && <p className="mt-1 text-xs text-muted">{r.branch_note}</p>}
    </div>
  );
}

/**
 * The Galois group of a polynomial over Q, acting on its numbered numerical roots. No controls: everything shown
 * is the engine's result, and the user explores it by asking in the chat ("what does (1 2) do?"). The group is
 * decided by resolvents at two precisions and confirmed independently: numerical evidence, not a proof.
 */
export function GaloisCard({ report }: { report: GaloisReport }) {
  const check = report.check;
  const factorial = (k: number): number => (k <= 1 ? 1 : k * factorial(k - 1));
  // The full symmetric group keeps only the symmetric relations (the coefficients): say that instead.
  const symmetric = report.degree !== null && report.order === factorial(report.degree);
  const listed =
    report.order !== null && report.order <= MAX_LISTED ? report.elements : report.generators;
  const pc = report.permutation_check;
  return (
    <section className="rounded-lg border border-rule bg-raised p-5" aria-label="Galois group">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-serif text-xl">
          Galois group
          {report.group_name_latex && (
            <>
              {" "}
              <Math latex={report.group_name_latex} />
            </>
          )}
        </h3>
        <StatusPill status={report.status} okLabel="Checked numerically" />
      </div>
      {report.polynomial_latex && (
        <div className="mt-2 text-sm text-muted">
          Polynomial: <Math latex={report.polynomial_latex} />
        </div>
      )}
      <p className="mt-2 text-sm text-muted">{report.message}</p>

      {report.factors.length > 0 && (
        <ul className="mt-3 list-disc pl-5 text-sm">
          {report.factors.map((f, i) => (
            <li key={i}>
              <Math latex={f.factor_latex} />
              {f.multiplicity > 1 && ` (multiplicity ${f.multiplicity})`}
              {f.group_name_latex ? (
                <>
                  : group <Math latex={f.group_name_latex} />
                  {f.group_order ? `, order ${f.group_order}` : ""}
                </>
              ) : (
                f.degree === 1 && ": a rational root"
              )}
            </li>
          ))}
        </ul>
      )}

      {report.group_name && (
        <p className="mt-3 text-sm">
          Order {report.order} (the degree of the splitting field over Q). Abelian:{" "}
          {yesNo(report.abelian)}. Solvable: {yesNo(report.solvable)}
          {report.solvable === false
            ? ", so the roots cannot be written with radicals."
            : report.solvable
              ? ", so the roots can be written with radicals."
              : "."}
        </p>
      )}

      {report.roots.length > 0 && (
        <div className="mt-3">
          <h4 className="text-xs font-medium text-muted">Roots</h4>
          <ul className="mt-1 font-mono text-xs">
            {report.roots.map((r) => (
              <li key={r.label}>
                <Math latex={r.label.replace(/_(\d+)/, "_{$1}")} /> = {r.value}
              </li>
            ))}
          </ul>
        </div>
      )}

      {report.group_name && listed.length > 0 && (
        <div className="mt-3 overflow-x-auto">
          <h4 className="text-xs font-medium text-muted">
            {listed === report.elements
              ? "The permutations of the roots in the group"
              : `Generated by (${report.order} elements in all)`}
          </h4>
          <table className="mt-1 w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th className="pr-3 font-medium">Cycles</th>
                <th className="pr-3 font-medium">Order</th>
                <th className="pr-3 font-medium">Parity</th>
                <th className="font-medium">Acts on the roots</th>
              </tr>
            </thead>
            <tbody>
              {listed.map((e) => (
                <ElementRow key={e.cycles} e={e} />
              ))}
            </tbody>
          </table>
          {report.complex_conjugation && (
            <p className="mt-1 text-xs text-muted">
              Complex conjugation is <Math latex={report.complex_conjugation.cycles_latex} />.
            </p>
          )}
        </div>
      )}

      {report.cycle_types && report.cycle_types.length > 0 && (
        <div className="mt-3 text-sm">
          <h4 className="text-xs font-medium text-muted">
            Elements by cycle shape ({report.even_elements} even, {report.odd_elements} odd)
          </h4>
          <ul className="mt-1 text-xs">
            {report.cycle_types.map((c) => (
              <li key={c.shape}>
                {c.count} × {c.shape} (order {c.order}, {c.even ? "even" : "odd"})
              </li>
            ))}
          </ul>
        </div>
      )}

      {report.stabilizers && report.stabilizers.length > 0 && (
        <div className="mt-3 text-sm">
          <h4 className="text-xs font-medium text-muted">Elements that fix one root</h4>
          <ul className="mt-1 text-xs">
            {report.stabilizers.map((st) => (
              <li key={st.root}>
                <Plain latex={st.root.replace(/_(\d+)/, "_{$1}")} />: order {st.subgroup.order}
                {st.subgroup.elements && st.subgroup.order <= 8
                  ? `, ${st.subgroup.elements.join(", ")}`
                  : `, generated by ${st.subgroup.generators.join(", ")}`}
              </li>
            ))}
          </ul>
        </div>
      )}

      {symmetric && report.degree !== null && report.degree > 1 && (
        <p className="mt-3 text-sm">
          Every permutation of the roots is in the group: no rational relation among them holds
          beyond the symmetric ones the coefficients give.
        </p>
      )}

      {!symmetric && report.witness?.invariant_latex && (
        <div className="mt-3 text-sm">
          <h4 className="text-xs font-medium text-muted">
            A relation every element keeps (other permutations change its value)
          </h4>
          <Math
            latex={`${report.witness.invariant_latex} = ${report.witness.exact_value_latex ?? report.witness.value}`}
            display
          />
        </div>
      )}

      {pc && (
        <div className="mt-3 rounded border border-rule p-3 text-sm">
          <p>
            <MappingPieces mapping={pc.mapping} /> ({pc.even ? "even" : "odd"}):{" "}
            {pc.in_group ? "in the group" : "not in the group"}.
          </p>
          <p className="mt-1 text-muted">{pc.message}</p>
          {pc.value_before && (
            <p className="mt-1 font-mono text-xs text-muted">
              invariant: {pc.value_before} → {pc.value_after}
            </p>
          )}
          {pc.discriminant_root_before && (
            <p className="font-mono text-xs text-muted">
              √disc: {pc.discriminant_root_before} → {pc.discriminant_root_after}
            </p>
          )}
        </div>
      )}

      {report.composition_series.length > 0 && (
        <p className="mt-3 text-sm">
          Composition series:{" "}
          <Math
            latex={report.composition_series.map((s) => s.name_latex).join(" \\triangleright ")}
          />
          {report.composition_factors.length > 0 && (
            <span className="text-muted">
              {" "}
              (factors <Math latex={report.composition_factors.join(",\\ ")} />)
            </span>
          )}
        </p>
      )}

      {report.discriminant !== null && (
        <p className="mt-2 text-sm text-muted">
          Discriminant {report.discriminant}:{" "}
          {report.discriminant_square ? "a square, so every element is even" : "not a square"}.
          {report.cubic_resolvent_latex && (
            <>
              {" "}
              Cubic resolvent <Math latex={report.cubic_resolvent_latex} />
              {report.cubic_resolvent_factors_latex && (
                <>
                  {" "}
                  = <Math latex={report.cubic_resolvent_factors_latex} />
                </>
              )}
              .
            </>
          )}
        </p>
      )}

      {report.containments.length > 0 && (
        <ul className="mt-2 space-y-1 text-xs text-muted">
          {report.containments.map((c, i) => (
            <li key={`${i}-${c.subgroup.generators.join(";")}`}>
              Inside <Math latex={c.subgroup.name_latex} />
              {report.containments.filter((d) => d.subgroup.name === c.subgroup.name).length >
                1 && (
                <>
                  {" "}
                  = <Plain latex={generatedBy(c.subgroup.generators)} />
                </>
              )}{" "}
              (order {c.subgroup.order})? {c.contains_group ? "yes" : "no"}: its invariant is{" "}
              {c.exact_value_latex ? <Math latex={c.exact_value_latex} /> : c.value} at the roots
              {c.contains_group
                ? ", a rational root of its resolvent"
                : c.tschirnhaus && c.tested_value
                  ? "; its resolvent has a repeated root there, so it was tested after "
                  : ", not a rational root of its resolvent"}
              {!c.contains_group && c.tschirnhaus && c.tested_value && (
                <>
                  <Plain latex={c.tschirnhaus} />, where it is {c.tested_value}, not a rational root
                </>
              )}
              .
            </li>
          ))}
        </ul>
      )}

      {check && (
        <p className="mt-2 text-xs text-muted">
          Roots agree at {check.precisions.join(" and ")} digits; second algorithm{" "}
          {check.second_algorithm === "agrees"
            ? "agrees"
            : check.second_algorithm === "differs"
              ? "differs"
              : "could not run"}
          {check.discriminant_criterion !== null &&
            `; discriminant criterion ${check.discriminant_criterion ? "agrees" : "disagrees"}`}
          . Numerical evidence, not a symbolic proof.
        </p>
      )}
      {report.correspondence && <CorrespondenceView c={report.correspondence} />}
      {report.frobenius && <FrobeniusView f={report.frobenius} />}
      {report.radicals && <RadicalsView r={report.radicals} />}
      {report.notes.length > 0 && (
        <ul className="mt-2 list-disc pl-5 text-xs text-muted">
          {report.notes.map((n, i) => (
            <li key={i}>{n}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
