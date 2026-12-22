"""Link an equation the model wrote to a result a tool already verified.

The claim checker used to compare the model's formulas only with each other: a correct equation of motion
written as `\\ddot\\theta = \\sin\\theta\\cos\\theta\\,\\dot\\phi^2 + \\frac{g}{R}\\sin\\theta` was never compared with what
`analyze_lagrangian` had verified, because the two are printed differently. Here the comparison is by
mathematics, never by spelling, and only three kinds of match exist:

1. **Same left side, equivalent right side.** `\\ddot\\theta` equals `\\ddot\\theta` and the right sides agree under
   `verify_equal` (a symbolic zero where SymPy finds one, otherwise sampled points).
2. **Proportional residuals.** `(a - b) = k (c - d)` where `c = d` is verified and `k` does not depend on the
   coordinates, velocities or accelerations of the system (`R m \\ddot\\theta ...` against `m R^2 \\ddot\\theta ...`).
   The zeros of `k` are reported as conditions: multiplying by them loses information there.
3. **A named conserved quantity.** `E = ...` against a verified `h = ...` whose role is a conserved quantity or a
   momentum, with equivalent right sides. Only for those roles: `y = 2` is not supported by a verified `x = 2`.

One more outcome is not a match: a claim that reuses the tool's own name for a verified conserved quantity or
momentum (`C_{4} = ...` against the verified `C_{4} = ...`) with a right side that provably differs (a gap
confirmed at 60 and 120 digits by `counterexample.find_counterexample`). It is reported as a difference from
that result, never as a contradiction: the mark stays "unchecked" and the note says which verified equation it
departs from. A mismatch needs the same name; a different name on the left is the model's own quantity.

A fourth kind exists for Taylor series and only for them (`SeriesEvidence`, `SeriesIndex`): the model's
`f(x) = P(x) + O((x-a)^{n+1})` is linked to a verified series result only if the function, the variable, the
centre, the order, every coefficient of the polynomial and the order of the remainder all agree with that
result (see "Taylor series" at the end). It is never a rule for other asymptotic statements.

A fifth kind is for components of tensors and connections a tool listed row by row (`\\Gamma^{r}{}_{t t} = ...`
of a `geometry` card): the left side is an *index label*, not an expression (read as one it is a parse error or
a power, `T^{ab}` = T**(a*b), which would make `T^{ab}` and `T^{ba}` the same). A claim with the same label,
compared exactly as a kernel and its index groups in order, and an equivalent right side is the same statement
(`same_indexed_label`, see "Indexed labels" below). No index symmetry is used: `\\Gamma^{r}{}_{\\theta t}` is not
the row printed `t \\theta`, even where the connection is symmetric.

A match says "the same statement a verified result made". It does not verify the claim by itself and never
widens what the tool established: the restrictions of the result travel with the match. Anything else (a
rearranged form, terms moved across the equals sign, solved for another symbol) is not matched and stays
exactly as unchecked as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import permutations
from typing import Literal

import sympy as sp
from pydantic import BaseModel

from .counterexample import Budget, find_counterexample
from .errors import MinervaMathError
from .latexparse import parse_latex
from .models import Limits
from .notation.claim_aliases import claim_aliases, lie_display
from .restrictions import determinant_conditions
from .verify import verify_equal

_MAX_OPS = 400
# Roles whose left side is a name for a quantity (rule 3).
NAMED_ROLES = frozenset({"conserved", "momentum"})
# Roles whose left-side name is the tool's own, so a different expression under it is reported (`mismatch`): the
# conserved quantities above and the base quantities of a verified statistical-mechanics result (`Xi`, `Z`, `U`...).
# Rule 3 (`named_quantity`, the name is the model's) stays for NAMED_ROLES only.
MISMATCH_ROLES = NAMED_ROLES | {"statmech_quantity"}


class ClaimEvidence(BaseModel):
    """A formula a tool verified, with what is needed to compare against it."""

    latex: str  # an equation `lhs = rhs`
    source: str = ""  # which result it came from (`r1`), shown to the user
    basis: Literal["symbolic", "numeric"] = "numeric"  # how the tool established it
    role: str = ""  # `equation_of_motion`, `acceleration`, `momentum`, `conserved` or empty
    variables: list[str] = []  # coordinates of the system: their `_dot` and `_ddot` are derived
    restrictions: list[str] = []  # where the result is valid


class SeriesTermEvidence(BaseModel):
    power: int
    coefficient_latex: str


class SeriesEvidence(BaseModel):
    """A Taylor series a tool verified, typed: what was expanded, about what, to which order, with what
    result. Built by the tool from its own result, never from the model's prose (`ToolOutput.series`).

    `distances` are the distances from the centre at which the tool measured its truncation error.
    `assumptions` are the ones declared in the call; a claim is read under exactly those."""

    source: str = ""
    expression_latex: str
    variable: str
    centre_latex: str
    order: int
    terms: list[SeriesTermEvidence] = []
    distances: list[float] = []
    assumptions: dict[str, list[str]] = {}


class EvidenceMatch(BaseModel):
    source: str
    rule: Literal[
        "same_left_side",
        "proportional_residual",
        "named_quantity",
        "same_indexed_label",
        "series",
        "operation",
        # Phase 1 (`certified.py`): a witness whose difference an Arb ball excludes 0 for. Worded "certified at these
        # points" (never proved, never a statement over a domain); a claim is linked to it only at the exact point.
        "certified_enclosure",
    ]
    basis: Literal["symbolic", "numeric", "certified"]
    restrictions: list[str] = []
    detail: str = ""


class EvidenceMismatch(BaseModel):
    """The claim uses the name of a verified result and a different expression for it."""

    source: str
    latex: str  # the verified equation, as the tool printed it
    role: str


def _dynamic(names: list[str]) -> set[str]:
    out = {"t"}
    for n in names:
        out |= {n, f"{n}_dot", f"{n}_ddot"}
    return out


def _agree(a: sp.Expr, b: sp.Expr, symbolic: bool = False) -> tuple[bool, bool]:
    """(equivalent, symbolic zero) under the verified-equality check; undecided is not equivalent.

    The symbolic zero test (`sp.simplify`) is run only when it can change the answer given to the user:
    a link is called symbolic only if the tool's own result was a symbolic zero too."""
    try:
        v = verify_equal(a, b, symbolic=symbolic)
    except Exception:
        return False, False
    return bool(v.passed and v.numeric_points_checked >= 4), bool(v.symbolic_zero)


MAX_RENAMED = 4


def _renamed(claim: sp.Expr, verified: sp.Expr) -> bool:
    """True when `claim` is `verified` with letters exchanged one for one (`E_1`, `E_2` written `\\varepsilon_1`,
    `\\varepsilon_2`). The two then differ as functions of their own symbols without contradicting each other, so
    the claim is not said to differ. It is not supported either: which letter stands for which is not stated.
    Letters that both sides use keep their meaning, so a wrong sign or a dropped term is still a difference."""
    by_name = {s.name: s for s in verified.free_symbols}
    shared = {s: by_name[s.name] for s in claim.free_symbols if s.name in by_name}
    new = sorted((s for s in claim.free_symbols if s not in shared), key=lambda s: s.name)
    kept = {s.name for s in shared}
    old = sorted((s for s in verified.free_symbols if s.name not in kept), key=lambda s: s.name)
    if not new or len(new) != len(old) or len(new) > MAX_RENAMED:
        return False
    return any(
        _agree(claim.xreplace({**shared, **dict(zip(new, order, strict=True))}), verified)[0]
        for order in permutations(old)
    )


def _split(latex: str) -> list[str] | None:
    from .claims import split_equation

    sides = split_equation(latex)
    return sides if sides is not None and len(sides) == 2 else None


_APPROXIMATION = re.compile(r"\\(?:simeq|approx)\b|≈")
_LABELS = frozenset({"counterterm", "lie_quantity", "statmech_expansion", "statmech_critical"})


# In the 3D Bose gas card the printer puts the power on the function name.
# The scalar grammar otherwise reads that form as a power of a plain letter.
# Compare the two complete factors as the same opaque atom, never as zeta * x.
_ZETA_32 = r"\(\s*(?:\\frac\s*\{3\}\s*\{2\}|3\s*/\s*2)\s*\)"
_POWER_23 = r"\^\{\s*(?:\\frac\s*\{2\}\s*\{3\}|2\s*/\s*3)\s*\}"
_CRITICAL_FACTOR = re.compile(
    r"\\zeta\s*(?:" + _POWER_23 + r"\s*" + _ZETA_32 + "|" + _ZETA_32 + r"\s*" + _POWER_23 + ")"
)


def _quantity_parts(latex: str, role: str) -> tuple[str, str] | None:
    """A fixed display label is neither a multiplication nor an arbitrary new symbol."""
    text = claim_aliases(latex)
    if role == "statmech_expansion":
        parts = _APPROXIMATION.split(text)
        if len(parts) != 2 or "=" in text:
            return None
    else:
        parts = _split(text) or []
        if len(parts) != 2:
            return None
    left, right = parts
    if role == "statmech_critical" and r"\zeta" in right:
        if "Z" in right:
            return None
        right, count = _CRITICAL_FACTOR.subn(" Z ", re.sub(r"\\(?:left|right)\b", "", right))
        if count != 1 or r"\zeta" in right:
            return None
    elif role == "statmech_critical":
        return None
    if role == "statmech_expansion":
        right = right.replace(r"\left[", "(").replace(r"\right]", ")")
    if role == "counterterm" and not re.match(r"^\\delta(?![A-Za-z])", left):
        return None
    if role == "lie_quantity":
        left = lie_display(left)
    label = re.sub(r"\s+|\\(?:left|right)\b|\\,", "", left)
    label = re.sub(r"\{([A-Za-z0-9])\}", r"\1", label)
    if role == "statmech_expansion" and label == r"\mu(T)":
        label = r"\mu"
    if role == "statmech_expansion":
        label = {r"\frac{C_V}V": "C_V/V", r"\fracUV": "U/V"}.get(label, label)
    return label, right.strip().removesuffix(".")


class EvidenceIndex:
    """The parsed evidence of a conversation, built once per check."""

    def __init__(
        self, evidence: list[ClaimEvidence], assumptions: dict[str, list[str]], limits: Limits
    ) -> None:
        from .claims import split_remainder

        self.declared_symbols = frozenset(assumptions)
        self.items: list[tuple[ClaimEvidence, sp.Expr, sp.Expr]] = []
        # rows whose left side is an index label: (row, canonical label, parsed right side)
        self.indexed: list[tuple[ClaimEvidence, IndexLabel, sp.Expr]] = []
        self.quantities: list[tuple[ClaimEvidence, str, sp.Expr]] = []
        # truncated expansions `name = P + O(R)`: (row, left side, P, R)
        self.truncated: list[tuple[ClaimEvidence, sp.Expr, sp.Expr, sp.Expr]] = []
        for item in evidence:
            if item.role in _LABELS:
                parts = _quantity_parts(item.latex, item.role)
                if parts:
                    value = _parse(parts[1], assumptions, limits)
                    if value is not None:
                        self.quantities.append((item, parts[0], value))
                continue
            sides = _split(item.latex)
            if sides is None:
                continue
            split = split_remainder(sides[1])
            if split is not None:
                parts_read = [_parse(s, assumptions, limits) for s in (sides[0], *split)]
                name, kept, remainder = parts_read
                if name is not None and kept is not None and remainder is not None:
                    self.truncated.append((item, name, kept, remainder))
                continue
            label = read_index_label(sides[0])
            if label is not None and is_index_label(label, sides[0], assumptions, limits):
                right = _parse(sides[1], assumptions, limits)
                if right is not None:
                    self.indexed.append((item, label, right))
                continue
            try:
                left, right = (parse_latex(s, assumptions, limits) for s in sides)
            except MinervaMathError:
                continue
            self.items.append((item, left, right))

    def quantity(
        self, latex: str, assumptions: dict[str, list[str]], limits: Limits
    ) -> EvidenceMatch | None:
        for item, label, right in reversed(self.quantities):
            parts = _quantity_parts(latex, item.role)
            if not parts or parts[0] != label:
                continue
            value = _parse(parts[1], assumptions, limits)
            if value is None or not _same(value, right):
                continue
            return EvidenceMatch(
                source=item.source,
                rule="same_left_side",
                basis=item.basis,
                restrictions=item.restrictions,
                detail="same approximation as the numerically checked expansion"
                if item.role == "statmech_expansion"
                else "same named quantity and value as the checked card",
            )
        return None

    def match(self, claim: list[sp.Expr]) -> EvidenceMatch | None:
        if len(claim) != 2 or not self.items:
            return None
        for a, b in (claim, claim[::-1]):
            for item, c, d in self.items:
                found = self._same_left_side(a, b, item, c, d) or self._named(a, b, item, c, d)
                if found is not None:
                    return found
        for a, b in (claim, claim[::-1]):
            for item, c, d in self.items:
                found = self._proportional(a, b, item, c, d)
                if found is not None:
                    return found
        return None

    def match_truncated(
        self, sides: list[str], assumptions: dict[str, list[str]], limits: Limits
    ) -> EvidenceMatch | None:
        """`name = P + O(R)` against the verified truncated expansions (a frequency of `perturbation_series`), newest
        first: the same name, the same terms and the same remainder, each an exact symbolic zero. The remainder is
        the one the tool stated; nothing about it is concluded from the text."""
        from .claims import split_remainder

        split = split_remainder(sides[1]) if len(sides) == 2 else None
        if split is None or not self.truncated:
            return None
        name, kept, remainder = (_parse(s, assumptions, limits) for s in (sides[0], *split))
        if name is None or kept is None or remainder is None:
            return None
        for item, own, polynomial, order in reversed(self.truncated):
            if name == own and _same(kept, polynomial) and _same(remainder, order):
                return EvidenceMatch(
                    source=item.source,
                    rule="same_left_side",
                    basis="numeric",
                    restrictions=item.restrictions,
                    detail="the truncated expansion of the verified result, term for term, with its remainder order",
                )
        return None

    @property
    def kernels(self) -> frozenset[str]:
        """The kernels (`\\Gamma`, `R`, `T`) of the verified indexed rows."""
        return frozenset(label.kernel for _, label, _ in self.indexed)

    def indexed_rows(self, label: IndexLabel) -> list[ClaimEvidence]:
        """The verified rows with exactly this label, newest first."""
        return [item for item, own, _ in reversed(self.indexed) if own == label]

    def match_indexed(self, label: IndexLabel, value: sp.Expr) -> EvidenceMatch | None:
        """`label = value` against the verified rows with exactly this label, newest first: the same statement if
        the value is equivalent to the row's (rule 1's check). Index symmetries are not used."""
        for item, own, right in reversed(self.indexed):
            if own != label:
                continue
            ok, symbolic = _agree(value, right, item.basis == "symbolic")
            if not ok:
                continue
            return EvidenceMatch(
                source=item.source,
                rule="same_indexed_label",
                basis=self._basis(item, symbolic),
                restrictions=item.restrictions,
                detail="the same component as the verified result (same label, indices in the same order), "
                "with an equivalent value",
            )
        return None

    def _written_out(self, expr: sp.Expr, name: sp.Symbol) -> sp.Expr:
        """`expr` with the names of the other verified quantities replaced by their expressions: `S = k(\\ln Z + U/kT)`
        is about the Z and U of the same card, not about two free letters. The newest result of a name is used."""
        named = {
            c: d
            for item, c, d in self.items
            if item.role in MISMATCH_ROLES
            and c.is_Symbol
            and c != name
            and name not in d.free_symbols
        }
        return expr.xreplace({c: d for c, d in named.items() if c in expr.free_symbols})

    def mismatch(
        self, claim: list[sp.Expr], aliases: dict[sp.Symbol, sp.Symbol] | None = None
    ) -> EvidenceMismatch | None:
        """The verified result whose name `claim` reuses with an expression that provably differs, if any.
        Only after `match` found nothing. Cancellation noise, a point defined on one side only and an
        exception are not a difference (`find_counterexample` confirms at 60 and 120 digits)."""
        if len(claim) != 2 or not self.items:
            return None
        for a, b in (claim, claim[::-1]):
            if not a.is_Symbol or a.name.endswith(("_dot", "_ddot")) or a in b.free_symbols:
                continue
            for item, c, d in reversed(self.items):
                if item.role not in MISMATCH_ROLES or not c.is_Symbol or c != a:
                    continue
                # Plain i has two possible readings in model prose. When the
                # result does not use that name and the user has not declared it,
                # a counterexample under the symbolic reading cannot establish a
                # mismatch. Never promote the constant reading to supported here.
                if any(
                    symbol.name == "i"
                    and symbol.name not in self.declared_symbols
                    and symbol.name not in {s.name for s in d.free_symbols}
                    and symbol.name not in item.variables
                    for symbol in b.free_symbols
                ):
                    continue
                full, verified = (e.xreplace(aliases or {}) for e in (self._written_out(b, a), d))
                found = find_counterexample(
                    full,
                    verified,
                    budget=Budget(points=40, seconds=1.0),
                    kinds=("random", "special"),
                )
                if found.counterexample is not None and not _renamed(full, verified):
                    return EvidenceMismatch(source=item.source, latex=item.latex, role=item.role)
        return None

    @staticmethod
    def _basis(item: ClaimEvidence, symbolic: bool) -> Literal["symbolic", "numeric"]:
        return "symbolic" if symbolic and item.basis == "symbolic" else "numeric"

    def _same_left_side(
        self, a: sp.Expr, b: sp.Expr, item: ClaimEvidence, c: sp.Expr, d: sp.Expr
    ) -> EvidenceMatch | None:
        if not (a == c or sp.expand(a - c) == 0) or not a.free_symbols:
            return None
        ok, symbolic = _agree(b, d, item.basis == "symbolic")
        if not ok:
            return None
        return EvidenceMatch(
            source=item.source,
            rule="same_left_side",
            basis=self._basis(item, symbolic),
            restrictions=item.restrictions,
            detail="same statement as the verified result, in an equivalent form",
        )

    def _named(
        self, a: sp.Expr, b: sp.Expr, item: ClaimEvidence, c: sp.Expr, d: sp.Expr
    ) -> EvidenceMatch | None:
        if item.role not in NAMED_ROLES or not a.is_Symbol or not c.is_Symbol:
            return None
        if a.name.endswith(("_dot", "_ddot")) or a in b.free_symbols:
            return None
        ok, symbolic = _agree(b, d, item.basis == "symbolic")
        if not ok:
            return None
        return EvidenceMatch(
            source=item.source,
            rule="named_quantity",
            basis=self._basis(item, symbolic),
            restrictions=item.restrictions,
            detail=f"the same expression as the verified {c.name} ({item.role.replace('_', ' ')}); "
            "the name is the model's",
        )

    def _proportional(
        self, a: sp.Expr, b: sp.Expr, item: ClaimEvidence, c: sp.Expr, d: sp.Expr
    ) -> EvidenceMatch | None:
        # Only equations of motion and accelerations are rescaled; a momentum or constant is a definition.
        if item.role not in ("equation_of_motion", "acceleration"):
            return None
        ra, rc = a - b, c - d
        if (
            ra == 0
            or rc == 0
            or sp.count_ops(ra) > _MAX_OPS
            or sp.count_ops(rc) > _MAX_OPS
            or not (ra.free_symbols & rc.free_symbols)
        ):
            return None
        dynamic = _dynamic(item.variables)
        try:
            ratio = sp.cancel(sp.together(ra / rc))
            if ratio.free_symbols & {s for s in ratio.free_symbols if s.name in dynamic}:
                ratio = sp.simplify(ratio)
        except Exception:
            return None
        if ratio == 0 or ratio.free_symbols & {s for s in ratio.free_symbols if s.name in dynamic}:
            return None
        if ratio.has(sp.zoo, sp.oo, sp.nan):
            return None
        ok, symbolic = _agree(ra, ratio * rc, item.basis == "symbolic")
        if not ok:
            return None
        numerator, denominator = sp.fraction(ratio)
        conditions, complete = determinant_conditions(numerator * denominator)
        if not complete:
            return None
        return EvidenceMatch(
            source=item.source,
            rule="proportional_residual",
            basis=self._basis(item, symbolic),
            restrictions=[
                *item.restrictions,
                *(c for c in conditions if c not in item.restrictions),
            ],
            detail="the same equation as the verified result up to a nonzero factor of the parameters",
        )


# --- Indexed labels --------------------------------------------------------------------------------------
#
# A row of a tensor or connection is printed `\\Gamma^{r}{}_{t t} = <value>` (`geometry.tensors.index_label`). The
# label is a closed shape: a kernel (one Latin letter or a Greek command) followed by index groups, each `^` or `_`
# with one index or a braced run of indices (a Latin letter or a Greek command each, spaces between them
# ignored), and `{}` spacers where the position flips. Consecutive groups of the same position are one run
# (`_{t}{}_{r}` is `_{t r}`): the spacer is typography, the order of the indices is not. Digits are not indices, so
# `x^{2}` is never a label. Two labels are the same only if the kernel and every index, in order and position, are.
#
# A label the parser reads as one symbol (`R_{t t}`, `C_{4}`) is not treated here: it already is a name (`R_tt`), and
# rules 1 and 3 compare it as one. Without a spacer and without an upper index followed by a lower one, a label is
# ambiguous with a power (`e^{i\\pi}`, `x^{n}`, `x_i^n`): a claim is then read as a label only when the parser cannot
# read it at all or a verified row has the same kernel.

_GREEK_INDEX = frozenset(
    [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "omicron",
        "pi",
        "varpi",
        "rho",
        "varrho",
        "sigma",
        "varsigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
    ]
)
_COMMAND = re.compile(r"\\([A-Za-z]+)")
_SPACER = re.compile(r"\{\s*\}")
_THIN_SPACE = re.compile(r"\\[,;:! ]")


@dataclass(frozen=True)
class IndexLabel:
    """`\\Gamma^{r}{}_{t t}` read as ("\\Gamma", (("^", ("r",)), ("_", ("t", "t")))), and whether it is
    unambiguously a label (a spacer, or an upper index followed by a lower one). Equality is the kernel and the
    groups only."""

    kernel: str
    groups: tuple[tuple[str, tuple[str, ...]], ...]
    unambiguous: bool = field(default=False, compare=False)


def _symbol_at(text: str, at: int) -> tuple[str, int] | None:
    """A Latin letter or a Greek command at `at`: (its text, the position after it)."""
    if at < len(text) and text[at].isascii() and text[at].isalpha():
        return text[at], at + 1
    found = _COMMAND.match(text, at)
    if found is not None and found.group(1) in _GREEK_INDEX:
        return "\\" + found.group(1), found.end()
    return None


def _indices(body: str) -> tuple[str, ...] | None:
    body = _THIN_SPACE.sub(" ", body)
    out: list[str] = []
    at = 0
    while at < len(body):
        if body[at].isspace():
            at += 1
            continue
        found = _symbol_at(body, at)
        if found is None:
            return None
        out.append(found[0])
        at = found[1]
    return tuple(out) or None


def read_index_label(side: str) -> IndexLabel | None:
    """The canonical label of `side` if it is exactly an index label (see above), else None."""
    text = side.strip()
    head = _symbol_at(text, 0)
    if head is None:
        return None
    kernel, at = head
    groups: list[tuple[str, tuple[str, ...]]] = []
    spacer = False
    while at < len(text):
        if text[at].isspace():
            at += 1
            continue
        thin = _THIN_SPACE.match(text, at)
        if thin is not None:
            at = thin.end()
            continue
        empty = _SPACER.match(text, at)
        if empty is not None:
            spacer, at = True, empty.end()
            continue
        mark = text[at]
        if mark not in "^_":
            return None
        at += 1
        while at < len(text) and text[at].isspace():
            at += 1
        if at < len(text) and text[at] == "{":
            close = text.find("}", at)
            if close < 0 or "{" in text[at + 1 : close]:
                return None
            indices = _indices(text[at + 1 : close])
            at = close + 1
        else:
            one = _symbol_at(text, at)
            if one is None:
                return None
            indices, at = (one[0],), one[1]
        if indices is None:
            return None
        if groups and groups[-1][0] == mark:
            groups[-1] = (mark, groups[-1][1] + indices)
        else:
            groups.append((mark, indices))
    if not groups:
        return None
    marks = [mark for mark, _ in groups]
    # `x_i^n` is a power of the symbol x_i; an upper index followed by a lower one is a label
    raised_then_lowered = "^" in marks and "_" in marks[marks.index("^") :]
    return IndexLabel(
        kernel=kernel, groups=tuple(groups), unambiguous=spacer or raised_then_lowered
    )


def is_index_label(
    label: IndexLabel,
    side: str,
    assumptions: dict[str, list[str]],
    limits: Limits,
    kernels: frozenset[str] | None = None,
) -> bool:
    """Whether `side`, which has the shape of `label`, is to be read as a label.

    Always when it is unambiguous or the parser cannot read it; never when the parser reads it as one symbol
    (`R_{t t}` is the name `R_tt`). Otherwise (a power such as `T^{ab}`) for a verified row always, and for a
    claim only when a verified row has the same kernel (`kernels`)."""
    if label.unambiguous:
        return True
    parsed = _parse(side, assumptions, limits)
    if parsed is None:
        return True
    if parsed.is_Symbol:
        return False
    return kernels is None or label.kernel in kernels


# --- Taylor series ----------------------------------------------------------------------------------------
#
# The claim `f(x) = P(x) + O((x-a)^{n+1})` says three things: P is the Taylor polynomial of f of order n about
# a, the remainder is of the next order, and `f` is the function that was expanded. A series tool result
# establishes exactly that (coefficients against Cauchy-integral estimates of the original function, the
# remainder order measured), so the claim is linked to it only when every part is the same:
#
# * the function: the left side is the expanded expression itself (an exact symbolic zero of the difference) or
#   a label `g(x)` that an earlier formula of the conversation defined as that expression (`g(x) = \sin x`). An
#   undefined label does not say which function is meant and is never linked;
# * the variable and the centre: the polynomial is compared with `sum c_k (x - a)^k` built from the result's
#   coefficients and the remainder must be `(x - a)^{n+1}`, so a changed centre changes both;
# * the order and every coefficient: an exact symbolic zero of the difference, never a sampled agreement;
# * the assumptions: the claim is read under the ones declared in the tool call.
#
# Anything else (another remainder order, a changed coefficient, another function, a label nobody defined) is not
# linked, and a claim with Big-O notation that is not linked stays unchecked: pointwise sampling is never used
# for an asymptotic statement. A match is worded as the tool's series result (numerical evidence, the remainder
# order a measurement), never "proved" and never a bound.
#
# Locations. The centre and the places where the tool measured its error (`x = 0.5`, `|x| = 0.1`, `x = a + d`)
# are parameters of that tool call, not definitions: `x = 0` in "about x = 0" must not make a later `|x| = 0.5`
# "disagree" with it. `SeriesIndex.location` recognises exactly those restatements; the claim checker neither
# learns them nor tests anything against them.

_MAX_SERIES_OPS = 800
_LABEL = re.compile(
    r"([A-Za-z](?:_\{?[A-Za-z0-9,]+\}?)?)\s*(?:\\left)?\(\s*([^(),]+?)\s*(?:\\right)?\)"
)
_LOCATION_TOLERANCE = 1e-9


def _plain(name: str) -> str:
    return name.replace("{", "").replace("}", "").replace(",", "").replace(" ", "")


def function_label(side: str) -> tuple[str, str] | None:
    """`g(x)` -> ("g", "x"): a one-letter name applied to one argument, normalised for comparison."""
    found = _LABEL.fullmatch(side.strip())
    if found is None:
        return None
    return _plain(found.group(1)), _plain(found.group(2))


def _parse(text: str, assumptions: dict[str, list[str]], limits: Limits) -> sp.Expr | None:
    try:
        return parse_latex(text, assumptions, limits)
    except MinervaMathError:
        return None


def _same(a: sp.Expr, b: sp.Expr) -> bool:
    """An exact symbolic zero of the difference (bounded); undecided is not the same."""
    try:
        if a == b or sp.expand(a - b) == 0:
            return True
        if sp.count_ops(a) + sp.count_ops(b) > _MAX_SERIES_OPS:
            return False
        return bool(sp.simplify(a - b) == 0)
    except Exception:
        return False


class _Series:
    """A series record, parsed once."""

    def __init__(
        self,
        record: SeriesEvidence,
        assumptions: dict[str, list[str]],
        expression: sp.Expr,
        variable: sp.Symbol,
        centre: sp.Expr,
        polynomial: sp.Expr,
    ) -> None:
        self.record = record
        self.assumptions = assumptions
        self.expression = expression
        self.variable = variable
        self.centre = centre
        self.polynomial = polynomial


class SeriesIndex:
    """The verified series of a conversation, parsed once per check."""

    def __init__(self, records: list[SeriesEvidence], limits: Limits) -> None:
        from .claims import clean_assumptions

        self.limits = limits
        self.items: list[_Series] = []
        for record in records:
            clean, noncommutative = clean_assumptions(record.assumptions)
            if noncommutative:
                continue
            expression = _parse(record.expression_latex, clean, limits)
            centre = _parse(record.centre_latex, clean, limits)
            if expression is None or centre is None or not centre.is_number:
                continue
            variable = next((s for s in expression.free_symbols if s.name == record.variable), None)
            if not isinstance(variable, sp.Symbol):
                continue
            polynomial: sp.Expr = sp.Integer(0)
            coefficients = [_parse(t.coefficient_latex, clean, limits) for t in record.terms]
            if any(c is None for c in coefficients):
                continue
            for term, coefficient in zip(record.terms, coefficients, strict=True):
                if coefficient is not None:
                    polynomial += coefficient * (variable - centre) ** term.power
            self.items.append(_Series(record, clean, expression, variable, centre, polynomial))

    def location(self, sides: list[str]) -> SeriesEvidence | None:
        """The series whose centre or measurement point this equation restates, if any: `x = a`,
        `x = a + d`, `x = a - d` or `|x - a| = d` (`|x| = d` for a = 0) for a distance d the tool
        measured, and nothing else."""
        if len(sides) != 2 or not self.items:
            return None
        for item in self.items:
            parsed = [_parse(side, item.assumptions, self.limits) for side in sides]
            if parsed[0] is None or parsed[1] is None:
                continue
            for one, other in (parsed, parsed[::-1]):
                if self._is_location(item, one, other):
                    return item.record
        return None

    @staticmethod
    def _is_location(item: _Series, one: sp.Expr, other: sp.Expr) -> bool:
        if not other.is_number or other.is_real is not True:
            return False
        value = float(other)
        centre = float(item.centre)
        distances = item.record.distances
        if one == item.variable:
            return abs(value - centre) <= _LOCATION_TOLERANCE or any(
                abs(value - (centre + sign * d)) <= _LOCATION_TOLERANCE
                for d in distances
                for sign in (1, -1)
            )
        if one == sp.Abs(item.variable - item.centre):
            return any(abs(value - d) <= _LOCATION_TOLERANCE for d in distances)
        return False

    def match(
        self,
        function_side: str,
        polynomial_text: str,
        remainder_text: str,
        definitions: dict[tuple[str, str], str],
    ) -> EvidenceMatch | None:
        """`function_side = polynomial_text + O(remainder_text)` against every verified series, newest first."""
        for item in reversed(self.items):
            if not self._same_function(item, function_side, definitions):
                continue
            polynomial = _parse(polynomial_text, item.assumptions, self.limits)
            remainder = _parse(remainder_text, item.assumptions, self.limits)
            if polynomial is None or remainder is None:
                continue
            order = item.record.order
            if not _same(remainder, (item.variable - item.centre) ** (order + 1)):
                continue
            if not _same(polynomial, item.polynomial):
                continue
            declared = "; ".join(
                f"{name} {', '.join(items)}" for name, items in sorted(item.assumptions.items())
            )
            return EvidenceMatch(
                source=item.record.source,
                rule="series",
                basis="numeric",
                detail=(
                    f"the Taylor series the tool computed: order {order} about "
                    f"{item.record.variable} = {item.record.centre_latex}, remainder of order {order + 1}; "
                    "its coefficients were checked against Cauchy-integral estimates of the function and "
                    "the remainder order was measured (numerical evidence, not a proof or a bound)"
                    + (f"; assumptions of the call: {declared}" if declared else "")
                ),
            )
        return None

    def _same_function(
        self, item: _Series, side: str, definitions: dict[tuple[str, str], str]
    ) -> bool:
        label = function_label(side)
        if label is not None:
            body = definitions.get(label)
            if label[1] != _plain(item.record.variable) or body is None:
                return False
            expression = _parse(body, item.assumptions, self.limits)
        else:
            expression = _parse(side, item.assumptions, self.limits)
        return expression is not None and _same(expression, item.expression)
