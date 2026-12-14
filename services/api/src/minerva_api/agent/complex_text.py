"""The text-only complex-plane grammar, read in Python (issue #306).

This is the same grammar as the workbench's `apps/web/src/lib/complex-plane-text.ts` (one statement per line or
after a `;`, `#` starts a comment):

    f = 1/(z^2+1)                      the function (text syntax; a backslash makes it LaTeX)
    a = 2                              the value of another symbol
    window -3..3, -3..3                real range, imaginary range
    resolution 160                     (read, not sent: the tool's default is the same)
    cut log|sqrt|pow 2*pi              a branch cut direction in radians
    contour <contour>                  circle, arc, rectangle, polygon, semicircle, indented, keyhole, wedge,
                                       dogbone, bromwich, hankel, or z(t) = ... for t in lo..hi
    integrate | winding                ask the engine about the contour
    residue at 0 terms 3               residue at a point, optionally with Laurent terms
    value at 0.5+14.135i               f at a point, evaluated numerically (several lines allowed; the first is sent)
    levels                             level lines of |f| (a drawing option of the workbench; nothing to send)

`read_complex_text` is a pure reader: it returns None unless EVERY statement of the message is a statement of this
grammar with every number it needs, so prose, a typo'd keyword, a circle without a radius or a window without `f`
are all left to the model. No number is ever filled in: every value is the user's own text (kept as written, so the
provenance check reads it by value), and an `i` is spelt `I` only because that is how the engine reads the unit.
`main_call` then picks the one call a route can make (integrate > residue > value > winding > picture); a verb it leaves
out is still in the user's message for the model, which plans after the card.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .complex_values import parse_complex

MAX_STATEMENTS = 24
MAX_LENGTH = 4_000

_NUMBER_TEXT = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
# What the TypeScript number reader accepts: digits, `pi`, the unit, `+ - * /` and brackets (no functions, no `^`).
_NUMBER_CHARS = re.compile(r"[0-9.eE+\-*/()\sipI]+")
_KIND_WORDS = (
    "circle",
    "arc",
    "rectangle",
    "polygon",
    "semicircle",
    "indented",
    "keyhole",
    "wedge",
    "dogbone",
    "bromwich",
    "hankel",
)


class _Unreadable(Exception):
    """A statement that is not part of the grammar, or lacks a number: the whole message is then not routed."""


# --------------------------------------------------------------------------------------------- numbers


def _value(src: str) -> complex:
    text = src.strip()
    if not text or not _NUMBER_CHARS.fullmatch(text) or ";" in text:
        raise _Unreadable
    value = parse_complex(text)
    if value is None:
        raise _Unreadable
    return value


def _real(src: str) -> float:
    value = _value(src)
    if abs(value.imag) > 1e-12 * max(1.0, abs(value.real)):
        raise _Unreadable
    return value.real


def _engine_text(src: str) -> str:
    """The user's number as the engine reads it: the same text, with the unit written `I` (`2i` is `2*I`)."""
    text = src.strip()
    text = re.sub(r"(?<=[\d.)])\s*(?=[iIp])", "*", text)
    text = re.sub(r"(?<![A-Za-z0-9_])[iI](?![A-Za-z0-9_])", "I", text)
    return text


def _num(src: str) -> str:
    """A real number of the statement, as written."""
    _real(src)
    return _engine_text(src)


def _point(src: str) -> str:
    _value(src)
    return _engine_text(src)


def _range(src: str) -> tuple[str, str]:
    at = src.find("..")
    if at < 0:
        raise _Unreadable
    lo, hi = src[:at], src[at + 2 :]
    _real(lo)
    _real(hi)
    return _engine_text(lo), _engine_text(hi)


def _split_top(text: str) -> list[str]:
    """Split at commas outside brackets."""
    out: list[str] = []
    depth = 0
    current = ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current)
            current = ""
        else:
            current += ch
    out.append(current)
    return out


# ------------------------------------------------------------------------------------------- contours


def _centre(inside: str) -> str:
    """`|z - c|` -> c (the part between the bars), as text; `|z|` is 0."""
    m = re.fullmatch(r"z\s*(.*)", inside.strip())
    if not m:
        raise _Unreadable
    rest = m.group(1).strip()
    if rest == "":
        return "0"
    if rest[0] not in "+-":
        raise _Unreadable
    c = _point(rest[1:])
    return c if rest[0] == "-" else f"-({c})"


def _contour_from_bars(rest: str) -> dict[str, Any]:
    m = re.fullmatch(r"\|\s*(.*?)\s*\|\s*(.*)", rest)
    if not m:
        raise _Unreadable
    centre = _centre(m.group(1))
    eq = re.fullmatch(r"=\s*(.*)", m.group(2).strip())
    if not eq or not eq.group(1).strip():
        raise _Unreadable
    tail = eq.group(1).strip()
    arc = re.fullmatch(r"(.*?)\s+from\s+(.*?)\s+to\s+(.*)", tail)
    orient = None if arc else re.fullmatch(r"(.*?)\s+(cw|ccw)", tail)
    radius = arc.group(1) if arc else orient.group(1) if orient else tail
    r = _num(radius)
    if arc:
        return {
            "kind": "arc",
            "center": centre,
            "radius": r,
            "theta_start": _num(arc.group(2)),
            "theta_end": _num(arc.group(3)),
        }
    out: dict[str, Any] = {"kind": "circle", "center": centre, "radius": r}
    if orient and orient.group(2) == "cw":
        out["orientation"] = "cw"
    return out


@dataclass(frozen=True)
class _Keyed:
    numbers: tuple[str, ...]
    flags: tuple[str, ...]
    optional: tuple[str, ...] = ()


_KEYED: dict[str, _Keyed] = {
    "semicircle": _Keyed(("center", "radius"), ("upper", "lower", "cw", "ccw")),
    "indented": _Keyed(("radius",), ("upper", "lower", "over", "under", "cw", "ccw")),
    "keyhole": _Keyed(("radius", "eps", "cut", "gap"), ("cw", "ccw")),
    "wedge": _Keyed(("radius", "angle"), ("cw", "ccw")),
    "dogbone": _Keyed(("a", "b", "eps", "gap"), ("cw", "ccw")),
    "bromwich": _Keyed(("c", "height"), ("cw", "ccw"), ("close", "radius")),
    "hankel": _Keyed(("eps", "length", "cut"), ("cw", "ccw"), ("gap",)),
}


def _pairs(rest: str, keys: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """`key value key value` split at the key words (a value runs to the next key)."""
    pattern = re.compile(rf"(?:^|\s)({'|'.join(map(re.escape, keys))})(?=\s|$)")
    hits: list[tuple[str, int, int]] = []
    for m in pattern.finditer(rest):
        key = m.group(1)
        start = m.start() + len(m.group(0)) - len(key)
        hits.append((key, start, start + len(key)))
    lead = rest[: hits[0][1] if hits else len(rest)].strip()
    pairs = [
        (key, rest[end : hits[k + 1][1] if k + 1 < len(hits) else len(rest)].strip())
        for k, (key, _, end) in enumerate(hits)
    ]
    return lead, pairs


def _contour_from_keys(word: str, rest: str) -> dict[str, Any]:
    d = _KEYED[word]
    keys = [*d.numbers, *d.optional, *d.flags, *(["indent", "eps"] if word == "indented" else [])]
    lead, pairs = _pairs(rest, keys)
    if lead:
        raise _Unreadable
    flag_words = [k for k, v in pairs if k in d.flags and v == ""]
    if any(k in d.flags and v != "" for k, v in pairs):
        raise _Unreadable
    nums: dict[str, str] = {}
    for key in (*d.numbers, *(o for o in d.optional if o != "close")):
        hits = [v for k, v in pairs if k == key]
        if not hits or hits[0] == "":
            if key in d.optional:
                continue
            raise _Unreadable  # a number is missing: the model asks, nothing is filled in
        if len(hits) > 1:
            raise _Unreadable
        nums[key] = _num(hits[0])
    o: dict[str, Any] = {"orientation": "cw"} if "cw" in flag_words else {}

    def choose(a: str, b: str) -> str:
        x, y = a in flag_words, b in flag_words
        if x == y:
            raise _Unreadable  # neither or both
        return a if x else b

    if word == "semicircle":
        return {
            "kind": "semicircle",
            "center_re": nums["center"],
            "radius": nums["radius"],
            "half": choose("upper", "lower"),
            **o,
        }
    if word == "indented":
        half, side = choose("upper", "lower"), choose("over", "under")
        indents: list[dict[str, str]] = []
        pending: dict[str, str] | None = None
        for key, value in pairs:
            if key == "indent":
                if pending is not None:
                    raise _Unreadable
                pending = {"at": _num(value)}
            elif key == "eps":
                if pending is None or "eps" in pending:
                    raise _Unreadable
                pending["eps"] = _num(value)
                indents.append(pending)
                pending = None
        if pending is not None:
            raise _Unreadable
        return {
            "kind": "indented_semicircle",
            "radius": nums["radius"],
            "half": half,
            "side": side,
            "indents": indents,
            **o,
        }
    if word == "keyhole":
        return {
            "kind": "keyhole",
            "radius": nums["radius"],
            "eps": nums["eps"],
            "cut_angle": nums["cut"],
            "gap": nums["gap"],
            **o,
        }
    if word == "wedge":
        return {"kind": "wedge", "radius": nums["radius"], "angle": nums["angle"], **o}
    if word == "dogbone":
        return {
            "kind": "dogbone",
            "a": nums["a"],
            "b": nums["b"],
            "eps": nums["eps"],
            "gap": nums["gap"],
            **o,
        }
    if word == "bromwich":
        close = next((v for k, v in pairs if k == "close"), "none") or "none"
        if close not in ("none", "left", "right"):
            raise _Unreadable
        extra = {"radius": nums["radius"]} if "radius" in nums else {}
        return {
            "kind": "bromwich",
            "c": nums["c"],
            "height": nums["height"],
            "close": close,
            **extra,
            **o,
        }
    extra = {"gap": nums["gap"]} if "gap" in nums else {}
    return {
        "kind": "hankel",
        "eps": nums["eps"],
        "length": nums["length"],
        "cut_angle": nums["cut"],
        **extra,
        **o,
    }


def _contour_from_words(word: str, rest: str) -> dict[str, Any]:
    if word in ("circle", "arc"):
        if not rest.startswith("|"):
            raise _Unreadable
        spec = _contour_from_bars(rest)
        if (word == "arc") != (spec["kind"] == "arc"):
            raise _Unreadable
        return spec
    if word == "rectangle":
        parts = _split_top(rest)
        if len(parts) != 2:
            raise _Unreadable
        tail = parts[1].strip()
        orient = re.fullmatch(r"(.*?)\s+(cw|ccw)", tail)
        if orient:
            tail = orient.group(1)
        re_lo, re_hi = _range(parts[0])
        im_lo, im_hi = _range(tail)
        rect: dict[str, Any] = {
            "kind": "rectangle",
            "re_lo": re_lo,
            "re_hi": re_hi,
            "im_lo": im_lo,
            "im_hi": im_hi,
        }
        if orient and orient.group(2) == "cw":
            rect["orientation"] = "cw"
        return rect
    if word == "polygon":
        body = rest.strip()
        closed = False
        c = re.fullmatch(r"(.*?)\s*\bclosed", body)
        if c:
            body = re.sub(r",\s*$", "", c.group(1))
            closed = True
        points = [_point(p) for p in _split_top(body)] if body else []
        if len(points) < 2:
            raise _Unreadable
        return {"kind": "polygon", "points": points, "closed": closed}
    return _contour_from_keys(word, rest)


def _contour_from_parametric(rest: str) -> dict[str, Any] | None:
    m = re.fullmatch(r"z\(t\)\s*=\s*(.*?)\s+for\s+t\s+in\s+(.*?)(?:\s+(closed))?", rest)
    if not m:
        if rest.startswith("z(t)"):
            raise _Unreadable
        return None
    lo, hi = _range(m.group(2))
    if not _real(lo) < _real(hi) or not m.group(1).strip():
        raise _Unreadable
    return {
        "kind": "parametric",
        "z_of_t": m.group(1).strip(),
        "t_lo": lo,
        "t_hi": hi,
        "closed": m.group(3) == "closed",
    }


def _read_contour(text: str) -> dict[str, Any] | None:
    """The contour written after the word `contour` (or bare); None if it does not look like one."""
    rest = text.strip()
    if rest.startswith("|"):
        return _contour_from_bars(rest)
    para = _contour_from_parametric(rest)
    if para is not None:
        return para
    w = re.fullmatch(r"([A-Za-z]+)\b\s*(.*)", rest)
    if not w or w.group(1) not in _KIND_WORDS:
        return None
    return _contour_from_words(w.group(1), w.group(2))


# ------------------------------------------------------------------------------------------ the model


@dataclass
class ComplexText:
    expression: str | None = None
    format: str = "text"
    parameters: dict[str, str] = field(default_factory=dict)
    window: dict[str, list[str]] | None = None
    resolution: int | None = None
    branch_cuts: dict[str, str] = field(default_factory=dict)
    contour: dict[str, Any] | None = None
    integrate: bool = False
    winding: bool = False
    levels: bool = False
    residues: list[tuple[str, int | None]] = field(default_factory=list)
    values: list[str] = field(default_factory=list)


def _statements(text: str) -> list[str]:
    out: list[str] = []
    for line in text.replace("\r", "").split("\n"):
        body = line.split("#", 1)[0]
        out.extend(s.strip() for s in body.split(";") if s.strip())
    return out


def read_complex_text(text: str) -> ComplexText | None:
    """The message as the grammar's model, or None unless every statement of it is a statement of the grammar
    with every number it needs (a message with one unreadable statement is not this grammar at all)."""
    if not text.strip() or len(text) > MAX_LENGTH:
        return None
    statements = _statements(text)
    if not statements or len(statements) > MAX_STATEMENTS:
        return None
    try:
        return _read(statements)
    except _Unreadable:
        return None


def _read(statements: list[str]) -> ComplexText:
    model = ComplexText()
    for t in statements:
        m: re.Match[str] | None
        if m := re.fullmatch(r"f(?:\s*\(\s*z\s*\))?\s*=\s*(.*)", t):
            body = m.group(1).strip()
            if not body or model.expression is not None:
                raise _Unreadable
            fmt = "latex" if "\\" in body else "text"
            if fmt == "text" and re.search(r"[A-Za-z]{2,}\s+[A-Za-z]{2,}", body):
                raise _Unreadable  # a sentence, not a formula
            model.expression, model.format = body, fmt
        elif m := re.fullmatch(r"window\b\s*(.*)", t):
            parts = _split_top(m.group(1))
            if len(parts) != 2 or not m.group(1).strip():
                raise _Unreadable
            re_range, im_range = _range(parts[0]), _range(parts[1])
            if not (_real(re_range[0]) < _real(re_range[1])) or not (
                _real(im_range[0]) < _real(im_range[1])
            ):
                raise _Unreadable
            model.window = {"re": list(re_range), "im": list(im_range)}
        elif m := re.fullmatch(r"resolution\b\s*(.*)", t):
            word = m.group(1).strip()
            if not word.isdigit() or not 32 <= int(word) <= 320:
                raise _Unreadable
            model.resolution = int(word)
        elif m := re.fullmatch(r"cut\b\s*(.*)", t):
            c = re.fullmatch(r"(log|sqrt|pow)\s+(.+)", m.group(1).strip())
            if not c:
                raise _Unreadable
            model.branch_cuts[c.group(1)] = _num(c.group(2))
        elif t == "levels":
            model.levels = True
        elif t == "integrate":
            model.integrate = True
        elif t == "winding":
            model.winding = True
        elif m := re.fullmatch(r"residue\b\s*(.*)", t):
            r = re.fullmatch(r"at\s+(.*?)(?:\s+terms\s+(\S+))?", m.group(1).strip())
            if not r or not r.group(1).strip():
                raise _Unreadable
            terms: int | None = None
            if r.group(2) is not None:
                if not r.group(2).isdigit() or int(r.group(2)) > 6:
                    raise _Unreadable
                terms = int(r.group(2))
            model.residues.append((_point(r.group(1)), terms))
        elif m := re.fullmatch(r"value\s+at\s+(.+)", t):
            model.values.append(_point(m.group(1)))
        elif (m := re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", t)) and not t.startswith(
            "z(t)"
        ):
            value = m.group(2).strip()
            if not _NUMBER_TEXT.fullmatch(value):
                raise _Unreadable
            model.parameters[m.group(1)] = value
        else:
            bare = not re.match(r"contour\b", t)
            body = t if bare else re.sub(r"^contour\b\s*", "", t)
            if bare and not re.match(r"\||z\(t\)|(?:" + "|".join(_KIND_WORDS) + r")\b", t):
                raise _Unreadable
            spec = _read_contour(body)
            if spec is None or model.contour is not None:
                raise _Unreadable
            model.contour = spec
    return model


# ----------------------------------------------------------------------------------------- the one call


def main_call(model: ComplexText) -> dict[str, Any] | None:
    """The one `complex_plane` call the text asks for (integrate > residue > value > winding > picture), or None when
    it asks for none: a function alone, a contour with no verb and no window, a verb with no contour."""
    if model.expression is None:
        return None
    base: dict[str, Any] = {"expression": model.expression, "variable": "z", "format": model.format}
    if model.parameters:
        base["parameters"] = dict(model.parameters)
    if model.branch_cuts:
        base["branch_cuts"] = dict(model.branch_cuts)
    # the window the user typed goes with every call: the card draws the picture on it (the tool runs the
    # picture beside an integral, a winding count or a residue), not on a frame of its own
    if model.window is not None:
        base["window"] = model.window
        if model.resolution is not None:
            base["resolution"] = model.resolution
    if (model.integrate or model.winding) and model.contour is None:
        return None
    if model.integrate:
        return {**base, "action": "integrate", "contour": model.contour}
    if model.residues:
        point, terms = model.residues[0]
        extra = {"laurent_order": terms} if terms is not None else {}
        return {**base, "action": "residue", "point": point, **extra}
    if model.values:
        return {**base, "action": "value", "point": model.values[0]}
    if model.winding:
        return {**base, "action": "contour", "contour": model.contour}
    if model.window is not None:
        return {**base, "action": "picture"}
    return None
