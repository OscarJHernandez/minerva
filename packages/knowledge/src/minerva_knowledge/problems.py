"""The exploration problem collection.

Four physically separate parts (see docs/exploration-problems.md):

* ``data/problems/statements/<id>.yaml``: what the user is given. Rigorous and self-contained, and it
  never names the governing equation, the method or the answer.
* ``data/problems/hints/<id>.yaml``: graded hints, from the smallest conceptual nudge upward.
* ``data/problems/solutions/<id>.yaml``: the known result, served only on request, plus the
  *disclosure markers* (regular expressions that would give the game away, and from which hint level
  they may appear).
* ``data/problems/references.yaml``: a bibliography shared by the problems.

The statement functions (:func:`list_problems`, :func:`problem_statement`) read only the statements
directory: they cannot reach hints or solutions. Nothing here computes or verifies mathematics; a
solution's ``verified_by`` says how a key result could be checked with the Minerva tools.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .loader import DATA_DIR, KnowledgeBaseError

PROBLEMS_DIR = DATA_DIR / "problems"
STATEMENTS_DIR = PROBLEMS_DIR / "statements"
HINTS_DIR = PROBLEMS_DIR / "hints"
SOLUTIONS_DIR = PROBLEMS_DIR / "solutions"
REFERENCES_FILE = PROBLEMS_DIR / "references.yaml"

ID_RE = re.compile(r"^[a-z0-9_]+$")
MAX_SUMMARY = 160


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_id(value: str) -> str:
    if not ID_RE.fullmatch(value):
        raise ValueError(f"id {value!r} must match [a-z0-9_]+")
    return value


class Assumption(_Model):
    id: str
    text: str
    alternatives: list[str] = []

    _id = field_validator("id")(_check_id)


class Generalization(_Model):
    title: str
    change: str
    caution: str


class ProblemSummary(_Model):
    id: str
    title: str
    area: str
    summary: str
    n_hints: int


class ProblemStatement(_Model):
    id: str
    title: str
    area: str
    kind: Literal["classical", "generalization", "open_ended"]
    objective: str
    setting: str
    assumptions: list[Assumption]
    definitions: list[str]
    constraints: list[str]
    questions: list[str]
    generalizations: list[Generalization]
    n_references: int
    n_hints: int

    _id = field_validator("id")(_check_id)


class _StatementFile(_Model):
    """On-disk form of a statement: the public fields plus a one-line summary and reference ids."""

    id: str
    title: str
    area: str
    kind: Literal["classical", "generalization", "open_ended"]
    summary: str
    objective: str
    setting: str
    assumptions: list[Assumption]
    definitions: list[str] = []
    constraints: list[str] = []
    questions: list[str]
    generalizations: list[Generalization] = []
    references: list[str] = []
    n_hints: int
    aliases: list[str] = []

    _id = field_validator("id")(_check_id)

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, value: list[str]) -> list[str]:
        for a in value:
            if a != a.lower().strip() or not _tokens(a):
                raise ValueError(f"alias {a!r} must be lower-case, trimmed and have a content word")
        if len(set(value)) != len(value):
            raise ValueError("duplicate aliases")
        return value

    @field_validator("summary")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if "\n" in value.strip() or len(value) > MAX_SUMMARY:
            raise ValueError("summary must be one short line")
        return value

    @model_validator(mode="after")
    def _non_empty(self) -> _StatementFile:
        if not (self.objective.strip() and self.setting.strip() and self.questions):
            raise ValueError("objective, setting and questions are required")
        ids = [a.id for a in self.assumptions]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate assumption ids")
        return self


class Reference(_Model):
    id: str
    citation: str
    locator: str | None = None
    url: str | None = None
    doi: str | None = None
    licence: str = "cite only"
    verified: bool
    reveals_method: bool = False
    note: str | None = None

    _id = field_validator("id")(_check_id)

    @model_validator(mode="after")
    def _unverified_has_no_locator(self) -> Reference:
        if not self.verified and self.locator is not None:
            raise ValueError(f"reference {self.id}: an unverified reference carries no locator")
        return self


class Hint(_Model):
    level: int
    total: int
    text: str


class _HintsFile(_Model):
    id: str
    hints: list[str]

    _id = field_validator("id")(_check_id)

    @field_validator("hints")
    @classmethod
    def _some(cls, value: list[str]) -> list[str]:
        if not value or any(not h.strip() for h in value):
            raise ValueError("hints must be a non-empty list of non-empty texts")
        return value


class SolutionSource(_Model):
    reference: str
    locator: str | None = None
    note: str | None = None


class Marker(_Model):
    pattern: str
    first_allowed: int | Literal["solution"]

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"invalid marker pattern {value!r}: {exc}") from exc
        return value

    @field_validator("first_allowed")
    @classmethod
    def _positive(cls, value: int | str) -> int | str:
        if isinstance(value, int) and value < 1:
            raise ValueError("first_allowed starts at hint level 1")
        return value

    def search(self, text: str) -> bool:
        return re.search(self.pattern, text, re.IGNORECASE) is not None


class Solution(_Model):
    summary: str
    key_results: list[str]
    conditions: list[str] = []
    method: str
    sources: list[SolutionSource] = []
    verified_by: list[str] = []
    notes: list[str] = []


class _SolutionFile(Solution):
    id: str
    markers: list[Marker] = []

    _id = field_validator("id")(_check_id)


def _read(path: Path) -> object:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _problem_path(directory: Path, problem_id: str) -> Path:
    _check_id(problem_id)
    return directory / f"{problem_id}.yaml"


def _load_dir[T: _Model](directory: Path, model: Callable[..., T]) -> dict[str, T]:
    out: dict[str, T] = {}
    for path in sorted(directory.glob("*.yaml")):
        try:
            item = model(**_read(path))  # type: ignore[arg-type]
        except Exception as exc:
            raise KnowledgeBaseError(f"{path.name}: {exc}") from exc
        if item.id != path.stem:  # type: ignore[attr-defined]
            raise KnowledgeBaseError(f"{path.name}: id {item.id!r} does not match the file name")  # type: ignore[attr-defined]
        out[path.stem] = item
    return out


@lru_cache(maxsize=1)
def _statements() -> dict[str, _StatementFile]:
    return _load_dir(STATEMENTS_DIR, _StatementFile)


@lru_cache(maxsize=1)
def _hints() -> dict[str, _HintsFile]:
    return _load_dir(HINTS_DIR, _HintsFile)


@lru_cache(maxsize=1)
def _solutions() -> dict[str, _SolutionFile]:
    return _load_dir(SOLUTIONS_DIR, _SolutionFile)


@lru_cache(maxsize=1)
def _references() -> dict[str, Reference]:
    raw = _read(REFERENCES_FILE)
    if not isinstance(raw, list):
        raise KnowledgeBaseError("references.yaml must contain a list")
    refs = [Reference(**item) for item in raw]
    ids = [r.id for r in refs]
    if len(ids) != len(set(ids)):
        raise KnowledgeBaseError("duplicate reference ids")
    return {r.id: r for r in refs}


def clear_caches() -> None:
    for fn in (_statements, _hints, _solutions, _references):
        fn.cache_clear()


def _statement_file(problem_id: str) -> _StatementFile:
    _check_id(problem_id)
    try:
        return _statements()[problem_id]
    except KeyError:
        raise KeyError(f"unknown problem {problem_id!r}") from None


def list_problems() -> list[ProblemSummary]:
    """Every problem, with a one-line summary that does not reveal the method. Reads statements only."""
    return [
        ProblemSummary(id=s.id, title=s.title, area=s.area, summary=s.summary, n_hints=s.n_hints)
        for s in _statements().values()
    ]


class Resolution(_Model):
    """What a name resolved to: one problem (`match`), or none; `candidates` are the stored problems the
    name points at without identifying one (an ambiguous name, or a bare name given extra qualifiers)."""

    match: str | None
    candidates: list[ProblemSummary] = []


_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "for",
        "to",
        "and",
        "with",
        "by",
        "at",
        "from",
        "under",
        "through",
        "between",
        "as",
        "is",
        "are",
        "or",
    ]
)


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokens(text: str) -> list[str]:
    """Lower-cased content words: apostrophes and punctuation dropped, hyphens split, stop words removed,
    a plural 's' tolerated."""
    t = re.sub(r"['\u2019]s\b", "", text.lower()).replace("'", "").replace("\u2019", "")
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", t) if w not in _STOP]


# Words that ask for a statement and say nothing about which problem.
_GENERIC = frozenset(
    _stem(w)
    for w in [
        "state",
        "statement",
        "problem",
        "please",
        "me",
        "give",
        "show",
        "tell",
        "about",
        "what",
        "explain",
        "describe",
        "formulate",
        "classic",
        "classical",
        "famous",
        "standard",
        "usual",
        "original",
        "explore",
        "exploring",
        "exploration",
        "help",
        "want",
        "i",
        "can",
        "you",
        "could",
        "would",
        "like",
        "lets",
        "let",
        "us",
        "my",
        "we",
        "this",
        "that",
        "version",
        "curve",
    ]
)


def _summary(s: _StatementFile) -> ProblemSummary:
    return ProblemSummary(id=s.id, title=s.title, area=s.area, summary=s.summary, n_hints=s.n_hints)


def find_problem(name: str) -> Resolution:
    """Resolve the name a user used ("tautochrone", "the brachistochrone in an inverse-square field")
    to a problem. Reads statements only.

    A problem's phrases are its id, its title and its aliases. A phrase matches when all its content words
    occur in the name; per problem the most specific (most words) matching phrase counts, and the problem
    with the most specific one wins. Several problems equally specific: no match, those problems are the
    candidates. A winner that is a single bare word while the name carries other content words
    ("brachistochrone on a torus") is not a match either: it is the one candidate. Nothing matches: no
    match and no candidates."""
    query = set(_tokens(name))
    best: dict[str, frozenset[str]] = {}
    for s in _statements().values():
        for phrase in (s.id.replace("_", " "), s.title, *s.aliases):
            words = frozenset(_tokens(phrase))
            if words and words <= query and len(words) > len(best.get(s.id, ())):
                best[s.id] = words
    if not best:
        return Resolution(match=None)
    top = max(len(w) for w in best.values())
    winners = [pid for pid, w in best.items() if len(w) == top]
    if len(winners) > 1:
        return Resolution(match=None, candidates=[_summary(_statements()[p]) for p in winners])
    winner = winners[0]
    if top == 1 and query - best[winner] - _GENERIC:
        return Resolution(match=None, candidates=[_summary(_statements()[winner])])
    return Resolution(match=winner)


def variants_named(name: str, exclude: str | None = None) -> list[ProblemSummary]:
    """The stored problems one of whose phrases (id, title, alias) contains every content word of `name`
    ("brachistochrone" names the classical, the generalized, the inverse-square and the manifold one).
    Generic words ("problem", "state") are ignored; a name with no content word names nothing."""
    query = frozenset(_tokens(name)) - _GENERIC
    if not query:
        return []
    out: list[ProblemSummary] = []
    for s in _statements().values():
        if s.id == exclude:
            continue
        if any(
            query <= frozenset(_tokens(p)) for p in (s.id.replace("_", " "), s.title, *s.aliases)
        ):
            out.append(_summary(s))
    return sorted(out, key=lambda x: x.id)


def resolve_named(name: str, context: str = "") -> Resolution:
    """`find_problem(name)`, refined by the user's own words: when `name` resolves to a problem that has
    variants under the same name and `context` (the user's latest message) identifies one of those variants,
    that variant is the match ("brachistochrone" with "in an inverse-square field" in the message is the
    inverse-square brachistochrone, not the classical one). The context never moves a match to a problem
    that does not share the name."""
    resolution = find_problem(name)
    if resolution.match is None or not context.strip():
        return resolution
    siblings = {v.id for v in variants_named(name, exclude=resolution.match)}
    if not siblings:
        return resolution
    from_context = find_problem(context).match
    if from_context in siblings:
        return Resolution(match=from_context)
    return resolution


def problem_aliases(problem_id: str) -> list[str]:
    """The names a user may call the problem by. Matching keys only: never shown to a model or a user."""
    return list(_statement_file(problem_id).aliases)


def problem_statement(problem_id: str) -> ProblemStatement:
    """The statement. Reads statements only: no hints, no solution, no reference titles."""
    s = _statement_file(problem_id)
    return ProblemStatement(
        id=s.id,
        title=s.title,
        area=s.area,
        kind=s.kind,
        objective=s.objective,
        setting=s.setting,
        assumptions=s.assumptions,
        definitions=s.definitions,
        constraints=s.constraints,
        questions=s.questions,
        generalizations=s.generalizations,
        n_references=len(s.references),
        n_hints=s.n_hints,
    )


def problem_references(problem_id: str) -> list[Reference]:
    """The bibliography of a problem. Titles may reveal a method (``reveals_method``): show them
    only on request, never next to the statement."""
    refs = _references()
    return [refs[r] for r in _statement_file(problem_id).references]


def problem_hint(problem_id: str, level: int) -> Hint:
    """Hint ``level`` (from 1). ``ValueError`` beyond the last one."""
    _check_id(problem_id)
    try:
        texts = _hints()[problem_id].hints
    except KeyError:
        raise KeyError(f"unknown problem {problem_id!r}") from None
    if level < 1 or level > len(texts):
        raise ValueError(f"hint level must be 1..{len(texts)}, got {level}")
    return Hint(level=level, total=len(texts), text=texts[level - 1])


def problem_solution(problem_id: str) -> Solution:
    """The known result. Served only when the user explicitly asks."""
    _check_id(problem_id)
    try:
        s = _solutions()[problem_id]
    except KeyError:
        raise KeyError(f"unknown problem {problem_id!r}") from None
    return Solution(**s.model_dump(exclude={"id", "markers"}))


def disclosure_markers(problem_id: str) -> list[Marker]:
    """Patterns that would give the game away, and from which hint level they may appear."""
    _check_id(problem_id)
    try:
        return list(_solutions()[problem_id].markers)
    except KeyError:
        raise KeyError(f"unknown problem {problem_id!r}") from None


def hint_count(problem_id: str) -> int:
    """Number of hint files' entries (used by tests to cross-check ``n_hints``)."""
    return len(_hints()[problem_id].hints)
