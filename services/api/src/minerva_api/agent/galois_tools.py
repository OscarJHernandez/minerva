"""Agent tool `galois_group`: the Galois group over Q of a polynomial of degree at most 5, as permutations of its
numbered numerical roots, with the evidence that decides it.

The engine computes the roots at two precisions, tests the group against every transitive subgroup of S_n with
resolvents (an invariant of the subgroup, its integer resolvent and whether the invariant takes a rational value at
the roots), and shows a group only if those tests single it out, the discriminant criterion agrees and a second
algorithm (SymPy's) agrees. It is numerical evidence, never a proof, and is worded so. The model never names a
Galois group, a solvability verdict or a composition series from memory: it calls this tool and explains its card.

A permutation the user names (cycle notation on the root numbers) is checked against the roots: the tool says
whether it is in the group and what it does to the group's invariant relation and to the square root of the
discriminant. The model sets `permutation` only when the user named one.
"""

from __future__ import annotations

import math
import uuid
from typing import Literal

from minerva_engine import GaloisReport
from minerva_engine.galois import cycle_shape, cycle_text
from pydantic import BaseModel, Field

from .events import Card
from .tools import MAX_INPUT, ToolContext, ToolOutput

# Above this order the elements are summarised by generators in the model's text (the card lists them all).
MAX_LISTED_ELEMENTS = 24


Perm = tuple[int, ...]  # 0-based images


def _compose(a: Perm, b: Perm) -> Perm:
    """First b, then a (the convention only matters for the order of two factors, not for classes)."""
    return tuple(a[b[i]] for i in range(len(a)))


def _inverse(a: Perm) -> Perm:
    out = [0] * len(a)
    for i, j in enumerate(a):
        out[j] = i
    return tuple(out)


def derived_facts(report: GaloisReport) -> list[str]:
    """Facts about the group's elements that a reader would otherwise count by hand, computed from the engine's
    element list (conjugation by brute force; class sizes sum to |G|, orbit-stabiliser holds, both asserted by
    tests). Only for a group small enough to list."""
    if report.order is None or report.order > MAX_LISTED_ELEMENTS or not report.elements:
        return []
    n = report.degree or 0
    group = [tuple(j - 1 for j in e.mapping) for e in report.elements]
    lines: list[str] = []
    # conjugacy classes
    seen: set[Perm] = set()
    classes: list[list[Perm]] = []
    for a in group:
        if a in seen:
            continue
        cls = sorted({_compose(_compose(g, a), _inverse(g)) for g in group})
        seen.update(cls)
        classes.append(cls)
    parts = []
    for cls in classes:
        shown = ", ".join(cycle_text(a) for a in cls)
        parts.append(f"{len(cls)} x {cycle_shape(cls[0])} ({shown})")
    lines.append(
        f"conjugacy classes in G ({len(classes)} classes, sizes sum to {sum(len(c) for c in classes)} = |G|; "
        "read, never count by hand): " + "; ".join(parts)
    )
    # point stabilisers: which roots share one, orbits, index
    stabs = {i: frozenset(a for a in group if a[i] == i) for i in range(n)}
    distinct: dict[frozenset[Perm], list[int]] = {}
    for i, st in stabs.items():
        distinct.setdefault(st, []).append(i)
    orbit_sizes = sorted({len({a[i] for a in group}) for i in range(n)})
    groups_txt = "; ".join(
        (
            "the roots " + ", ".join(f"r_{i + 1}" for i in roots) + " share one stabiliser"
            if len(roots) > 1
            else f"r_{roots[0] + 1} has a stabiliser no other root has"
        )
        + f" (order {len(st)}, index {len(group) // len(st)} = orbit size)"
        for st, roots in distinct.items()
    )
    lines.append(
        f"point stabilisers: {len(distinct)} distinct subgroup(s) among the {n} roots; {groups_txt}; orbit "
        f"size(s) {orbit_sizes}"
    )
    if len(distinct) > 1:
        sts = list(distinct)
        conj = []
        for x in range(len(sts)):
            for y in range(x + 1, len(sts)):
                is_conj = any(
                    frozenset(_compose(_compose(g, a), _inverse(g)) for a in sts[x]) == sts[y]
                    for g in group
                )
                rx, ry = distinct[sts[x]][0] + 1, distinct[sts[y]][0] + 1
                conj.append(
                    f"stabilisers of r_{rx} and r_{ry} are different subgroups, "
                    + ("conjugate in G" if is_conj else "not conjugate in G")
                )
        lines.append("; ".join(conj))
    # even elements: membership in the alternating group
    even = [a for a in group if _is_even(a)]
    if len(even) != len(group):
        lines.append(
            f"even elements ({len(even)}, index {len(group) // len(even)}): "
            + ", ".join(cycle_text(a) for a in even)
            + "; every other element is odd"
        )
    return lines


def _is_even(a: Perm) -> bool:
    seen: set[int] = set()
    parity = 0
    for i in range(len(a)):
        if i in seen:
            continue
        j, k = i, 0
        while j not in seen:
            seen.add(j)
            j = a[j]
            k += 1
        parity += k - 1
    return parity % 2 == 0


class GaloisArgs(BaseModel):
    latex: str = Field(
        max_length=MAX_INPUT,
        description="ONE polynomial in one variable with rational coefficients, degree 1 to 5, in LaTeX, e.g. "
        "x^3+3x+1 or x^5-x-1 (an equation p = q is read as p - q). No other symbol.",
    )
    variable: str | None = Field(
        default=None,
        max_length=16,
        description="The polynomial's variable; omit when there is only one letter.",
    )
    permutation: str | None = Field(
        default=None,
        max_length=64,
        description="ONLY when the user names a permutation of the roots: cycle notation on the root numbers of "
        "the card, e.g. (1 2) or (1 2 3)(4 5). The tool says whether it is in the group and why. Never invent "
        "one.",
    )
    view: Literal["group", "correspondence", "frobenius", "radicals"] = Field(
        default="group",
        description="ONLY when the user asks about that topic; never set otherwise (the default `group` is the "
        "ordinary answer). `correspondence`: the subgroups of the group with the fixed field of each (the Galois "
        "correspondence, intermediate fields). `frobenius`: how the polynomial factors modulo many primes "
        "compared with the group's cycle shapes (Dedekind, Chebotarev). `radicals`: the tower of radical "
        "extensions and explicit root formulas when the group is solvable.",
    )


def _view_lines(report: GaloisReport) -> list[str]:
    """The text for the view the user asked about: read it from the card, never compute it."""
    lines: list[str] = []
    corr = report.correspondence
    if corr is not None:
        lines.append(
            f"Galois correspondence (checked numerically): {corr.total_subgroups} subgroups"
            + (", listed up to conjugacy" if corr.up_to_conjugacy else "")
            + ". Each row is a subgroup H, its fixed field K^H = Q(theta_H) of degree [G:H] over Q, theta_H as a "
            "polynomial in the numbered roots, and the minimal polynomial of theta_H over Q; copy these, never "
            "compute a fixed field, an index or a minimal polynomial yourself."
        )
        for r in corr.rows:
            sub = r.subgroup
            gens = ", ".join(sub.generators) if sub.generators else "identity"
            head = (
                f"- #{r.id} H = {sub.name} (order {sub.order}, index {r.index}"
                + (f", {r.conjugates} conjugates" if r.conjugates > 1 else "")
                + f", {'normal: fixed field is Galois over Q, group G/H of order ' + str(r.quotient_order) if r.normal else 'not normal: fixed field is not Galois'}"
                + f"), generated by {gens}: "
            )
            if r.status == "verified" and r.minimal_polynomial_latex:
                theta = f"theta = ${r.primitive_latex}$ " if r.primitive_latex else ""
                head += (
                    f"{theta}(value {r.primitive_value}) has minimal polynomial ${r.minimal_polynomial_latex}$ "
                    f"(degree {r.index}, {r.irreducible_check})"
                )
            elif r.status == "verified":
                head += r.reason or "fixed field is Q"
            else:
                head += f"{r.status}: {r.reason}"
            lines.append(head)
        if corr.edges:
            lines.append(
                "inclusions (H -> K means K is a maximal subgroup of H, so K^H lies inside K^K): "
                + ", ".join(f"#{a}->#{b}" for a, b in corr.edges)
            )
        lines.extend(f"note: {n}" for n in corr.notes)
    fr = report.frobenius
    if fr is not None:
        lines.append(
            f"Frobenius statistics: {fr.primes_used} primes up to {fr.last_prime} not dividing the discriminant or "
            f"the leading coefficient ({fr.status}); ramified primes skipped: {fr.ramified}. Factoring modulo p "
            "gives a cycle shape; Dedekind says it must be a shape of an element of G, Chebotarev says the shares "
            "approach the group's shares (a statistical statement: the largest deviation "
            f"{fr.max_deviation:.3f} is a measurement, not a bound)."
        )
        for sh in fr.shapes:
            lines.append(
                f"- {sh.shape}: {sh.count} primes, observed {sh.observed_fraction:.3f}, group {sh.group_fraction:.3f}"
                + ("" if sh.in_group else " (NOT a shape of the group)")
            )
        for pr in fr.first_primes:
            lines.append(f"p = {pr.prime}: {pr.factorization} ({pr.shape})")
    rad = report.radicals
    if rad is not None:
        lines.append(f"Radicals ({rad.status}): {rad.message}")
        if rad.explanation:
            lines.append(f"explanation: {rad.explanation}")
        for st in rad.steps:
            lines.append(
                f"- adjoin ${st.adjoin_latex}$ ({st.factor})"
                + (f", from the resolvent ${st.resolvent_latex}$" if st.resolvent_latex else "")
                + (f", whose power is ${st.power_latex}$" if st.power_latex else "")
            )
        for t in rad.tower:
            lines.append(
                f"- tower step {t.factor}: {t.group_before.name} > {t.group_after.name}, degree "
                f"{t.field_degree_before} -> {t.field_degree_after}"
                + "; Lagrange resolvent powers "
                + ", ".join(f"l_{x.k}^{t.prime} = {x.power}" for x in t.lagrange)
            )
        for d in rad.definitions:
            lines.append(f"define ${d.name_latex}$ = ${d.latex}$")
        for f in rad.formulas:
            lines.append(f"${f.latex}$ (equals the numbered root at {f.verified_digits} digits)")
        if rad.branch_note:
            lines.append(f"branches: {rad.branch_note}")
        if not rad.explicit and rad.explicit_reason:
            lines.append(f"no explicit formula is shown: {rad.explicit_reason}")
    return lines


def _lines(report: GaloisReport) -> list[str]:
    lines = [f"status={report.status.value}; {report.message}"]
    lines.extend(_view_lines(report))
    if report.polynomial_latex:
        lines.append(f"polynomial as read: ${report.polynomial_latex}$ (degree {report.degree})")
    for f in report.factors:
        group = f"; its group {f.group_name}" if f.group_name else ""
        lines.append(
            f"- factor ${f.factor_latex}$, degree {f.degree}, multiplicity {f.multiplicity}{group}"
        )
    if report.roots:
        lines.append(
            "roots (numbered as on the card): "
            + "; ".join(
                f"{r.label} = {r.value}" + ("" if r.real else " (non-real)") for r in report.roots
            )
        )
    if report.discriminant is not None:
        square = "a square" if report.discriminant_square else "not a square"
        lines.append(f"discriminant {report.discriminant}: {square} in Q")
        if report.discriminant_root_latex:
            lines.append(f"square root of the discriminant: ${report.discriminant_root_latex}$")
    if report.cubic_resolvent_latex:
        factors = (
            f", factored ${report.cubic_resolvent_factors_latex}$"
            if report.cubic_resolvent_factors_latex
            else ""
        )
        lines.append(
            f"cubic resolvent (roots r1r2+r3r4, r1r3+r2r4, r1r4+r2r3): ${report.cubic_resolvent_latex}${factors}"
        )
    if report.group_name:
        lines.append(
            f"Galois group: {report.group_name} (${report.group_name_latex}$), order {report.order} = degree of the "
            f"splitting field over Q; abelian {report.abelian}, cyclic {report.cyclic}, solvable {report.solvable}, "
            f"transitive {report.transitive}"
        )
        n = report.degree or 0
        if report.order is not None and report.order <= MAX_LISTED_ELEMENTS and report.elements:
            lines.append(
                "every element with what it does to each root (read these; never compose permutations yourself):"
            )
            lines.extend(
                f"- {e.cycles} (order {e.order}, {'even' if e.even else 'odd'}): "
                + ", ".join(f"r_{i + 1} -> r_{j}" for i, j in enumerate(e.mapping))
                for e in report.elements
            )
        elif report.generators:
            lines.append("generated by: " + ", ".join(e.cycles for e in report.generators))
        lines.extend(derived_facts(report))
        if report.cycle_types:
            lines.append(
                f"elements by cycle shape ({report.even_elements} even, {report.odd_elements} odd): "
                + "; ".join(
                    f"{c.count} x {c.shape} (order {c.order}, {'even' if c.even else 'odd'}"
                    + (
                        f", e.g. {', '.join(c.examples)}"
                        if c.examples and c.shape != "identity"
                        else ""
                    )
                    + ")"
                    for c in report.cycle_types
                )
            )
        for st in report.stabilizers:
            sub = st.subgroup
            listed = (
                f": {', '.join(sub.elements)}"
                if sub.elements and sub.order <= 8
                else f", generated by {', '.join(sub.generators)}"
            )
            lines.append(
                f"elements fixing {st.root} (its stabiliser, order {sub.order} = {report.order}/{n}){listed}"
            )
        if report.complex_conjugation is not None:
            lines.append(f"complex conjugation acts as {report.complex_conjugation.cycles}")
        if report.composition_series:
            lines.append(
                "composition series: "
                + " > ".join(s.name for s in report.composition_series)
                + "; factors "
                + ", ".join(report.composition_factors)
            )
        if report.derived_series:
            lines.append("derived series: " + " > ".join(s.name for s in report.derived_series))
    symmetric = report.degree is not None and report.order == math.factorial(report.degree)
    if symmetric and report.degree is not None and report.degree > 1:
        lines.append(
            "the group is the full symmetric group: every permutation of the roots keeps every rational relation; "
            "the only relations are the symmetric ones given by the coefficients"
        )
    elif report.witness is not None and report.witness.invariant_latex:
        w = report.witness
        value = f"${w.exact_value_latex}$" if w.exact_value_latex else w.value
        lines.append(
            f"invariant relation every element keeps: ${w.invariant_latex}$ = {value} (rational); the other "
            "permutations of S_n move it to a different value"
        )
    if report.containments:
        lines.append(
            "transitive subgroups of S_n tested (conjugates separately, told apart by their generators):"
        )
    for c in report.containments:
        verdict = "contains G" if c.contains_group else "does not contain G"
        inside = (
            "all elements even (inside A_n)"
            if c.subgroup.inside_alternating
            else "has odd elements"
        )
        tested = (
            f"; its resolvent had a repeated root, so it was tested after ${c.tschirnhaus}$, where the value is "
            f"{c.tested_value}"
            if c.tschirnhaus and c.tested_value
            else ""
        )
        lines.append(
            f"- {c.subgroup.name} = <{', '.join(c.subgroup.generators)}> (order {c.subgroup.order}, {inside}): "
            f"{verdict}; invariant at the roots {c.value}{tested}"
        )
    pc = report.permutation_check
    if pc is not None:
        lines.append(
            f"permutation {pc.permutation}: in the group {pc.in_group}, even {pc.even}. {pc.message} "
            f"Invariant before {pc.value_before}, after {pc.value_after}; sqrt(disc) before "
            f"{pc.discriminant_root_before}, after {pc.discriminant_root_after}"
        )
    check = report.check
    if check is not None:
        lines.append(
            f"checks: roots agree at {check.precisions} digits ({check.roots_agree}), resolvents agree "
            f"({check.resolvents_agree}), discriminant criterion ({check.discriminant_criterion}), second "
            f"algorithm {check.second_algorithm_name or ''} ({check.second_algorithm}); numerical evidence, "
            "not a symbolic proof"
        )
    lines.extend(f"note: {n}" for n in report.notes)
    return lines


def run_galois_group(args: GaloisArgs, ctx: ToolContext) -> ToolOutput:
    report = ctx.engine.galois(args.latex, args.variable, args.permutation, args.view)
    data = report.model_dump(mode="json")
    card = Card(
        id=uuid.uuid4().hex[:8],
        tool="galois_group",
        type="galois",
        title=f"Galois group: {report.group_name}" if report.group_name else "Galois group",
        data=data,
    )
    # The polynomial as read is the user's own input: quoted, never "verified". Nothing here is a formula a
    # claim can be linked to as a verified result (a group is not an equation).
    return ToolOutput(card, "\n".join(_lines(report)), [], report.status.value)
