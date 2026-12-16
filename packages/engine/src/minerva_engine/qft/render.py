"""LaTeX for the results of ``dirac_algebra`` (display only; one printer, ``latexprint.to_latex``)."""

from __future__ import annotations

import sympy as sp

from ..latexprint import to_latex
from .algebra import is_index
from .notation import GREEK, Word, WPoly

TPoly = dict[tuple[tuple[str, ...], ...], sp.Expr]


def lt_name(name: str) -> str:
    if name in GREEK:
        return "\\" + name
    if name.startswith("_"):
        return "\\sigma"
    if "_" in name:
        base, sub = name.split("_", 1)
        return f"{base}_{{{sub}}}"
    return name


def lt_atom(atom: tuple[str, ...]) -> str:
    if atom[0] == "dot":
        a, b = atom[1], atom[2]
        ia, ib = is_index(a), is_index(b)
        if ia and ib:
            return f"g^{{{lt_name(a)}{lt_name(b)}}}"
        if ia:
            return f"{lt_name(b)}^{{{lt_name(a)}}}"
        if ib:
            return f"{lt_name(a)}^{{{lt_name(b)}}}"
        if a == b:
            return f"{lt_name(a)}^{{2}}"
        return f"{lt_name(a)}\\cdot {lt_name(b)}"
    entries = [lt_name(x) for x in atom[1:]]
    if all(not is_index(x) for x in atom[1:]):
        return "\\epsilon(" + ",".join(entries) + ")"
    return "\\epsilon^{" + "\\,".join(entries) + "}"


def lt_coef(c: sp.Expr, lead: bool) -> str:
    text = to_latex(c)
    if isinstance(c, sp.Add):
        return f"\\left({text}\\right)"
    return text


def lt_tpoly(t: TPoly) -> str:
    if not t:
        return "0"
    parts: list[str] = []
    for atoms in sorted(t, key=lambda k: (len(k), [str(a) for a in k])):
        coef = t[atoms]
        body = " ".join(lt_atom(a) for a in atoms)
        if coef == 1 and body:
            term = body
        elif coef == -1 and body:
            term = "-" + body
        else:
            term = (lt_coef(coef, not parts) + " " + body).strip()
        parts.append(term)
    return _join(parts)


def lt_item(item: tuple[str, ...]) -> str:
    if item[0] == "i":
        return f"\\gamma^{{{lt_name(item[1])}}}"
    if item[0] == "p":
        return f"\\cancel{{{lt_name(item[1])}}}"
    return "\\gamma^{5}"


def lt_word(word: Word) -> str:
    if not word:
        return "\\mathbb{1}"
    seen: set[str] = set()
    parts = []
    for it in word:
        if it[0] == "i" and it[1] in seen:
            parts.append(f"\\gamma_{{{lt_name(it[1])}}}")
        else:
            if it[0] == "i":
                seen.add(it[1])
            parts.append(lt_item(it))
    return " ".join(parts)


def lt_wpoly(p: WPoly) -> str:
    if not p:
        return "0"
    parts: list[str] = []
    for word in sorted(p, key=lambda w: (len(w), str(w))):
        coef = p[word]
        body = lt_word(word)
        if coef == 1:
            term = body
        elif coef == -1:
            term = "-" + body
        else:
            term = lt_coef(coef, not parts) + " " + body
        parts.append(term)
    return _join(parts)


def _join(parts: list[str]) -> str:
    out = parts[0]
    for term in parts[1:]:
        out += (" - " + term[1:].lstrip()) if term.startswith("-") else (" + " + term)
    return out
