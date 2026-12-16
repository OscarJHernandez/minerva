"""Finite groups explored concretely: `groups_of` is the one entry point (operation `groups`).

A group is built as a permutation group from a closed name parser (never evaluated). Every structural claim is
computed by exhaustive set and table computation over all elements and cross-checked by a second route (SymPy's
permutation product and group algorithms, counting identities); a disagreement is `not_verified` and nothing is
shown. The results are exact for the group given and are worded that way, never as theorems about all groups.
"""

from __future__ import annotations

import re

from ..models import Limits, Status
from . import actions
from .build import FinGroup, parse_group
from .checks import check_table
from .core import GroupError
from .models import ActionSection, GroupsReport
from .structure import describe as describe_group
from .structure import group_info

__all__ = ["GroupsReport", "groups_of"]

ACTIONS = (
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
)

_STATUS = {
    "parse_error": Status.PARSE_ERROR,
    "unsupported": Status.UNSUPPORTED,
    "resource_limit": Status.RESOURCE_LIMIT,
    "not_verified": Status.NOT_VERIFIED,
}


def _need(value: str | None, what: str) -> str:
    if not value or not str(value).strip():
        raise GroupError("parse_error", f"this action needs {what}")
    return str(value)


def groups_of(payload: dict[str, object], limits: Limits) -> GroupsReport:
    del limits  # the sandbox enforces the time and memory limits around this call
    action = str(payload.get("action") or "describe").strip().lower().replace("-", "_")
    base = GroupsReport(status=Status.OK, action=action)
    try:
        if action not in ACTIONS:
            raise GroupError(
                "parse_error", f"unknown action `{action}`; the actions are {', '.join(ACTIONS)}"
            )
        report = _run(action, payload, base)
    except GroupError as exc:
        base.status = _STATUS.get(exc.status, Status.INTERNAL_ERROR)
        base.message = exc.message
        if exc.status == "parse_error" and "unknown group" in exc.message:
            base.features = ["groups:unknown-group"]
        return base
    failed = [c for c in report.checks if not c.passed]
    if failed:
        return GroupsReport(
            status=Status.NOT_VERIFIED,
            action=action,
            message="An independent check disagreed, so nothing is shown: "
            + "; ".join(f"{c.name} ({c.detail})" for c in failed),
            checks=report.checks,
        )
    return report


def _s(payload: dict[str, object], key: str) -> str | None:
    v = payload.get(key)
    return None if v is None or str(v).strip() == "" else str(v)


def _run(action: str, p: dict[str, object], base: GroupsReport) -> GroupsReport:
    if action == "order":
        n_text = _s(p, "n") or _s(p, "group") or ""
        m = re.search(r"\d+", n_text)
        if not m:
            raise GroupError("parse_error", "give the order n (1 to 60)")
        osec, ochecks = actions.order_section(int(m.group(0)))
        base.order_section = osec
        base.checks = ochecks
        base.message = f"Groups of order {osec.n}: {osec.conclusion}"
        return base
    if action == "action" and (_s(p, "action_kind") or "").lower() == "cube":
        pg, asec, achecks = actions.action_section(
            None, "cube", None, _int(p, "colours"), _s(p, "cube_set")
        )
        base.group = group_info(pg)
        base.action_section = asec
        base.checks = [check_table(pg), *achecks]
        base.message = _action_message(asec)
        return base
    g = parse_group(_need(_s(p, "group"), "a group"))
    if action in ("character_table", "decompose"):
        return _characters(g, action, p, base)
    base.group = group_info(g, identified=g.kind == "perm" and g.name.startswith("<"))
    if action == "describe":
        d, checks = describe_group(g)
        base.describe = d
        base.checks = checks
        base.message = (
            f"{g.name}: order {g.order}, {'abelian' if g.tab.abelian else 'non-abelian'}, "
            f"{'simple' if d.simple else ('solvable' if d.solvable else 'not solvable')}; every claim was "
            "computed over all elements and cross-checked"
        )
    elif action == "subgroup":
        ssec, schecks = actions.subgroup_section(
            g, _need(_s(p, "subgroup"), "the generators of the subgroup")
        )
        base.subgroup = ssec
        base.checks = [check_table(g), *schecks]
        base.message = (
            f"H = <{', '.join(ssec.subgroup.generators) or 'e'}> has order {ssec.subgroup.order} and index "
            f"{ssec.subgroup.index} in {g.name}; it is {'normal' if ssec.normal else 'not normal'}"
        )
    elif action == "cayley_table":
        tsec, tchecks = actions.table_section(g, _s(p, "subgroup"))
        base.table = tsec
        base.checks = tchecks
        base.message = f"The multiplication table of {g.name} ({g.order} x {g.order})"
    elif action == "cayley_graph":
        gsec, checks = actions.graph_section(g, _s(p, "generators"), _s(p, "subgroup"))
        base.graph = gsec
        base.checks = checks
        base.message = (
            f"The Cayley graph of {g.name} for the generators {', '.join(gsec.generators)}"
        )
    elif action == "homomorphism":
        _homomorphism(g, p, base)
    elif action == "action":
        pg, asec, checks = actions.action_section(
            g,
            _s(p, "action_kind") or "natural",
            _s(p, "subgroup"),
            _int(p, "colours"),
            _s(p, "cube_set"),
        )
        base.action_section = asec
        base.checks = [check_table(pg), *checks]
        base.message = _action_message(asec)
    elif action == "sylow":
        ysec, checks = actions.sylow_section(g)
        base.sylow = ysec
        base.checks = [check_table(g), *checks]
        base.message = (
            "Sylow subgroups of "
            + g.name
            + ": "
            + "; ".join(f"n_{pr.p} = {pr.count}" for pr in ysec.primes)
        )
    return base


def _characters(g: FinGroup, action: str, p: dict[str, object], base: GroupsReport) -> GroupsReport:
    from . import characters

    base.group = group_info(g)
    vals = p.get("character_values")
    values = [str(v) for v in vals] if isinstance(vals, list) and vals else None
    perms = None
    if action == "decompose" and values is None:
        kind = (_s(p, "representation") or "natural").lower()
        if kind == "regular":
            perms = (
                [tuple(g.tab.mul[x][y] for y in range(g.order)) for x in range(g.order)],
                f"the regular representation of {g.name}",
            )
        elif kind in ("natural", "conjugation", "cosets"):
            _, pp, _, desc = actions._action_perms(g, kind, _s(p, "subgroup"), None)
            perms = (pp, f"the permutation representation: {desc}")
        else:
            raise GroupError(
                "parse_error",
                "representation is natural, regular, conjugation or cosets (or give character_values)",
            )
    sec, checks = characters.character_section(g, action, None, perms, values)
    base.characters = sec
    base.checks = [check_table(g), *checks]
    n = len(sec.characters)
    if action == "character_table":
        degs = ", ".join(str(c.degree) for c in sec.characters)
        base.message = f"Character table of {g.name}: {n} irreducible characters, degrees {degs}"
    else:
        d = sec.decomposition
        base.message = (
            f"{d.source if d else ''} decomposes into irreducibles"
            if d is None or d.is_character
            else "The given class function is not the character of any representation (a multiplicity is not a non-negative integer)"
        )
    return base


def _homomorphism(g: FinGroup, p: dict[str, object], base: GroupsReport) -> None:
    target_text = _s(p, "target")
    spec = _s(p, "map")
    h = parse_group(target_text) if target_text else None
    if spec is None:
        if h is None:
            raise GroupError("parse_error", "give a `target` group to compare with, or a `map`")
        sec, checks, _ = actions.iso_section(g, h)
        base.target = group_info(h)
        base.hom = sec
        base.checks = [check_table(g), check_table(h), *checks]
        base.message = (
            f"{g.name} and {h.name} are isomorphic (an explicit isomorphism was checked on every pair)"
            if sec.isomorphic
            else f"{g.name} and {h.name} are not isomorphic: {sec.differing_invariant}"
        )
        return
    sec, checks, tgt = actions.map_section(g, h, spec)
    base.hom = sec
    if tgt is not None:
        base.target = group_info(tgt)
    base.checks = [check_table(g), *checks]
    if sec.well_defined is False:
        base.message = f"This is not a homomorphism: {sec.failing_detail}"
    else:
        if sec.kernel is None or sec.image is None:
            raise GroupError("not_verified", "internal: a homomorphism without kernel or image")
        base.message = (
            f"A homomorphism: kernel of order {sec.kernel.order} ({sec.kernel.name}), image of order "
            f"{sec.image.order} ({sec.image.name}); G/ker = {sec.quotient_name} is isomorphic to the image"
        )


def _int(p: dict[str, object], key: str) -> int | None:
    v = p.get(key)
    if v is None or v == "":
        return None
    try:
        return int(str(v))
    except ValueError:
        raise GroupError("parse_error", f"`{key}` must be a whole number") from None


def _action_message(sec: ActionSection) -> str:
    text = f"{sec.description}: {sec.orbit_count} orbit(s)"
    if sec.burnside is not None:
        text += f"; {sec.burnside.count} distinct colourings with {sec.burnside.colours} colours (Burnside)"
        if sec.burnside.brute_force is not None:
            text += f", confirmed by listing all of them ({sec.burnside.brute_force})"
    return text
