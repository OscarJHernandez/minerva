"""Agent tool `group_theory`: finite groups of order at most 720, with every claim checked by exhaustive computation.

One tool with an `action`, like `statistical_mechanics`: `describe`, `subgroup`, `cayley_table`, `cayley_graph`,
`homomorphism`, `action`, `sylow` and `order`. The engine builds the group from a closed reading of its name
(`S_n`, `A_n`, `D_n`, `C_n`, `Q8`, `V4`, direct products) or from permutation generators, computes everything over
all elements, and recomputes each structural claim by a second route (SymPy's permutation algorithms, a brute-force
orbit count); a disagreement is `not_verified` and nothing is shown.

The model never composes permutations, counts subgroups, decides normality or names a quotient itself: it reads
the card. "Checked by exhaustive computation" is the strongest wording; nothing here is a proof for all groups.
"""

from __future__ import annotations

import uuid
from typing import Literal

from minerva_engine import GroupsReport
from pydantic import BaseModel, Field

from .events import Card
from .tools import MAX_INPUT, ToolContext, ToolOutput

# More than this many elements are summarised by generators in the model's text (the card lists them all).
MAX_LISTED = 24


class GroupArgs(BaseModel):
    action: Literal[
        "describe",
        "subgroup",
        "cayley_table",
        "cayley_graph",
        "homomorphism",
        "action",
        "sylow",
        "order",
        "character_table",
        "decompose",
    ] = Field(
        description="describe: orders, classes, centre, subgroups, normal subgroups, quotients, composition series. "
        "subgroup: one subgroup (cosets, normality with a witness, normaliser, quotient). cayley_table / "
        "cayley_graph: the table (order <= 24) or graph (order <= 48). homomorphism: isomorphic or not, or a map "
        "checked with kernel, image and the first isomorphism theorem. action: orbits, stabilisers and Burnside "
        "counting. sylow: Sylow subgroups. order: the groups of order n (n <= 60). character_table: classes, exact "
        "irreducible characters, Frobenius-Schur indicators (<= 40 classes). decompose: a representation into "
        "irreducibles."
    )
    group: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="The group exactly as the user named it: S_4, A_5, D_4 (order 8 here; D_n is the symmetry group "
        "of the n-gon, say so if the user's D_n means order n), C_6 or Z/6Z, Q8, V4, a direct product such as "
        "Z2 x Z3 or S3 x C2 (total order <= 720), or permutation generators <(1 2 3), (1 2)> on <= 8 points. "
        "Orders up to 720 (S_n for n <= 6). Never guess an unclear name: ask. Omit for action `order`, and for the "
        "cube actions.",
    )
    target: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="For `homomorphism`: the second group (same forms), when the user asks whether two groups are "
        "isomorphic or maps to a named group.",
    )
    subgroup: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="A subgroup the USER names, by generators: element labels or cycles, e.g. `(1 2)` or `r^2` or "
        "`s, r^2`. For `subgroup`, `cayley_table` (shading by cosets), and a coset action. Never invent one.",
    )
    map: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="For `homomorphism`, a map the USER gives: `sign`, `x mod 4`, `projection 1`, or images of "
        "generators `(1 2 3) -> 0, (1 2) -> 1` (needs `target` for the last). The tool checks it and says exactly "
        "where it fails. Never invent a map.",
    )
    generators: str | None = Field(
        default=None,
        max_length=MAX_INPUT,
        description="For `cayley_graph`, the generators the user wants drawn (labels, comma separated). Omit to "
        "use a small generating set.",
    )
    action_kind: Literal["natural", "conjugation", "cosets", "necklace", "cube"] | None = Field(
        default=None,
        description="For `action`: natural (on the points), conjugation, cosets (of `subgroup`), necklace "
        "(colourings of the points of `group`, which is then the cyclic or dihedral rotation group), or cube "
        "(rotations of a cube acting on faces, vertices or edges; no `group` needed).",
    )
    colours: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="For a Burnside count (necklace or cube): the number of colours the user states.",
    )
    cube_set: Literal["faces", "vertices", "edges"] | None = Field(
        default=None, description="For action_kind cube: what is coloured."
    )
    representation: Literal["natural", "regular", "conjugation", "cosets"] | None = Field(
        default=None,
        description="For `decompose`: the permutation representation to decompose (cosets needs `subgroup`). "
        "Or give `character_values` instead.",
    )
    character_values: list[int] | None = Field(
        default=None,
        max_length=64,
        description="For `decompose`: the values of a character the USER gives, one integer per conjugacy class in "
        "the order a `character_table` card lists them (identity first). Never invent them.",
    )
    n: int | None = Field(
        default=None, ge=1, le=60, description="For action `order`: the order n (1 to 60)."
    )


def _lines(report: GroupsReport) -> list[str]:
    lines = [f"status={report.status.value}; {report.message}"]
    g = report.group
    if g is not None:
        lines.append(
            f"group {g.name}: order {g.order}, abelian {g.abelian}, cyclic {g.cyclic}, exponent {g.exponent}. "
            f"Convention: {g.convention}"
        )
        if g.order <= MAX_LISTED and g.elements:
            lines.append(
                "elements (as the card lists them; never compose them yourself): "
                + ", ".join(f"{e.label} (order {e.order})" for e in g.elements)
            )
    if report.target is not None:
        lines.append(f"second group {report.target.name}: order {report.target.order}")
    d = report.describe
    if d is not None:
        lines.append(
            "elements by order: "
            + ", ".join(f"{o.count} of order {o.order}" for o in d.order_counts)
        )
        lines.append(
            "conjugacy classes (size, element order): "
            + ", ".join(f"{c.size} (order {c.order})" for c in d.classes)
        )
        if d.center is not None:
            lines.append(
                f"centre: {d.center.name}, order {d.center.order}: {', '.join(d.center.elements)}"
            )
        if d.derived is not None:
            lines.append(f"derived subgroup: {d.derived.name}, order {d.derived.order}")
        if d.subgroup_total is not None:
            lines.append(
                f"{d.subgroup_total} subgroups in {d.subgroup_class_total} conjugacy classes; by order: "
                + ", ".join(f"{o.count} of order {o.order}" for o in d.subgroup_counts_by_order)
            )
            for row in d.subgroup_classes:
                lines.append(
                    f"- {row.id}: {row.name}, order {row.order}, index {row.index}, {row.conjugates} conjugate(s), "
                    f"{'normal' if row.normal else 'not normal'}"
                    + (f", generated by {', '.join(row.generators)}" if row.generators else "")
                )
        if d.subgroups_note:
            lines.append(f"note: {d.subgroups_note}")
        if d.normal_subgroups:
            lines.append(
                "normal subgroups: "
                + "; ".join(f"{s.name} (order {s.order})" for s in d.normal_subgroups)
            )
        if d.quotients:
            lines.append(
                "quotients: "
                + "; ".join(
                    f"G/{q.normal_name} = {q.quotient_name} (order {q.quotient_order})"
                    for q in d.quotients
                )
            )
        lines.append(f"simple: {d.simple}; solvable: {d.solvable}")
        if d.composition_factors:
            lines.append("composition factors: " + ", ".join(d.composition_factors))
    s = report.subgroup
    if s is not None:
        h = s.subgroup
        lines.append(
            f"subgroup {h.name}: order {h.order}, index {h.index}, elements {', '.join(h.elements)}; "
            f"{'normal' if s.normal else 'NOT normal'}"
        )
        if s.witness is not None:
            lines.append(
                f"witness: g = {s.witness.g}, h = {s.witness.h}, g h g^-1 = {s.witness.conjugate} is not in H"
            )
        if s.conjugation_note:
            lines.append(s.conjugation_note)
        lines.append(
            "left cosets g H: " + "; ".join("{" + ", ".join(c) + "}" for c in s.left_cosets)
        )
        lines.append(
            "right cosets H g: " + "; ".join("{" + ", ".join(c) + "}" for c in s.right_cosets)
        )
        if s.normaliser is not None:
            lines.append(f"normaliser order {s.normaliser.order}")
        if s.centraliser is not None:
            lines.append(f"centraliser order {s.centraliser.order}")
        if s.quotient is not None:
            lines.append(f"quotient G/H = {s.quotient.name}, order {s.quotient.order}")
    t = report.table
    if t is not None:
        lines.append(f"Cayley table of {len(t.labels)} elements drawn on the card. {t.note}")
    gr = report.graph
    if gr is not None:
        lines.append(
            f"Cayley graph: {len(gr.nodes)} vertices, {len(gr.edges)} edges for generators "
            f"{', '.join(gr.generators)}. {gr.note}"
        )
    h2 = report.hom
    if h2 is not None:
        if h2.kind == "isomorphism":
            if h2.isomorphic:
                lines.append(
                    "isomorphic: an explicit isomorphism was checked on every pair (card lists it)"
                )
            else:
                lines.append(f"NOT isomorphic: {h2.differing_invariant}")
        else:
            if h2.well_defined is False:
                lines.append(f"NOT a homomorphism: {h2.failing_detail}")
            else:
                k, im = h2.kernel, h2.image
                if k is not None and im is not None:
                    lines.append(
                        f"homomorphism: kernel {k.name} (order {k.order}), image {im.name} (order {im.order}); "
                        f"injective {h2.injective}, surjective {h2.surjective}; G/ker = {h2.quotient_name} "
                        f"and image = {h2.image_name} (first isomorphism theorem, checked on the real cosets)"
                    )
    a = report.action_section
    if a is not None:
        lines.append(f"{a.description}: {a.orbit_count} orbit(s), |G| = {a.group_order}")
        for orb in a.orbits[:12]:
            lines.append(
                f"- orbit of size {orb.size} through {orb.representative}; stabiliser order "
                f"{orb.stabiliser_order}; {orb.size} x {orb.stabiliser_order} = {orb.product} = |G|"
            )
        if a.average_fixed:
            lines.append(f"average number of fixed points: {a.average_fixed}")
        if a.burnside is not None:
            b = a.burnside
            confirm = (
                f"confirmed by listing all {b.colours}^m colourings and counting orbits directly: {b.brute_force}"
                if b.brute_force is not None
                else f"not confirmed by listing: {b.brute_force_note}"
            )
            lines.append(
                f"Burnside: {b.count} distinct colourings with {b.colours} colours; {confirm}"
            )
    sy = report.sylow
    if sy is not None:
        for p in sy.primes:
            lines.append(
                f"p = {p.p}: |G| = {p.p_part} x {p.m}; allowed n_{p.p} {p.allowed}; actual n_{p.p} = {p.count}; "
                f"{'normal (unique)' if p.normal else 'not normal'}"
            )
    o = report.order_section
    if o is not None:
        lines.append(
            f"order {o.n} = {o.factorisation}; {o.number_of_groups} group(s) up to isomorphism; {o.number_source}"
        )
        lines.extend(f"- [{st.kind}] {st.text}" for st in o.steps)
        lines.append(f"conclusion ({o.conclusion_kind}): {o.conclusion}")
    ch = report.characters
    if ch is not None:
        lines.append(
            "conjugacy classes (representative, size, element order), in the order of the columns: "
            + "; ".join(f"{c.representative} ({c.size}, order {c.order})" for c in ch.classes)
        )
        for i, c in enumerate(ch.characters):
            lines.append(
                f"character {i + 1}: degree {c.degree}, values ${', '.join(c.values)}$, "
                f"Frobenius-Schur indicator {c.indicator} ({c.kind})"
            )
        lines.append(
            f"{ch.linear_characters} linear characters; {ch.square_roots_of_identity} solutions of g^2 = e "
            "(sum of indicator times degree equals it, checked)"
        )
        dc = ch.decomposition
        if dc is not None:
            lines.append(
                f"decomposing {dc.source}; values per class {dc.values}; dimension {dc.dimension}"
            )
            if dc.is_character:
                lines.append(
                    "multiplicities: "
                    + ", ".join(
                        f"{r.multiplicity} x character of degree {r.degree} (${r.character}$)"
                        for r in dc.rows
                    )
                    + (f"; orbits {dc.orbits}" if dc.orbits is not None else "")
                )
            else:
                lines.append(
                    "NOT a character: "
                    + ", ".join(f"<psi, chi> = {r.multiplicity}" for r in dc.rows)
                )
    if report.checks:
        lines.append(
            "checks: "
            + "; ".join(f"{c.name} ({'ok' if c.passed else 'FAILED'})" for c in report.checks)
            + "; exhaustive computation over all elements, never a proof for other groups"
        )
    lines.extend(f"note: {n}" for n in report.notes)
    return lines


def run_group_theory(args: GroupArgs, ctx: ToolContext) -> ToolOutput:
    payload = args.model_dump(exclude_none=True)
    report = ctx.engine.groups(**payload)
    data = report.model_dump(mode="json")
    title = f"Group: {report.group.name}" if report.group is not None else "Finite groups"
    card = Card(id=uuid.uuid4().hex[:8], tool="group_theory", type="group", title=title, data=data)
    # A group, its tables and its counts are not formulas: nothing here is a verified result a claim can link to.
    return ToolOutput(card, "\n".join(_lines(report)), [], report.status.value)
