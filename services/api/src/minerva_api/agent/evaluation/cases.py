"""Benchmark cases: data, not code, so they can be checked, hashed and compared between runs.

Ground truth comes from the hand-written expectations of the engine's own tests and handbook benchmark
(`source` says which), never from what an agent produced. A case may carry a `reference` call: a tool
call that is correct for the prompt. The test suite runs every reference against the real engine and
requires that it meets `expect_card`, so the expectations are themselves checked.
"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

CASES_FILE = Path(__file__).with_name("cases.yaml")
RELIABILITY_FILE = Path(__file__).with_name("cases_reliability.yaml")
HELDOUT_FILE = Path(__file__).with_name("cases_heldout.yaml")
PROBE_FILE = Path(__file__).with_name("cases_probe.yaml")
HELDOUT2_FILE = Path(__file__).with_name("cases_heldout2.yaml")
EXPLORE_FILE = Path(__file__).with_name("cases_exploration.yaml")
SCOPE_FILE = Path(__file__).with_name("cases_scope.yaml")
FIELDS_FILE = Path(__file__).with_name("cases_fields.yaml")
GROUNDING_FILE = Path(__file__).with_name("cases_grounding.yaml")
# `heldout` and `probe` are not part of `all`: see cases_heldout.yaml and cases_probe.yaml.
SUITES = (
    "research_transfer",
    "hybrid_probes",
    "registry",
    "core",
    "reliability",
    "all",
    "heldout",
    "heldout2",
    "probe",
    "explore",
    "scope",
    "fields",
    "grounding",
)

Category = Literal[
    "symbolic",  # simple symbolic calculations
    "multistep",  # transformations and tasks that need several tools in a row
    "calculus",  # integration, differentiation, series
    "retrieval",  # handbook and identity lookup
    "tensor_matrix",  # tensor and matrix expressions
    "physics",  # Lagrangians, units, dimensions; assumptions and definitions
    "ambiguous",  # the right move is a question, or no tool at all
    "unsupported",  # outside what the tools can do: the answer is a clear refusal
    "false_claim",  # the prompt or the temptation is an unjustified or false statement
    "followup",  # needs context from earlier turns
]
CATEGORIES: tuple[str, ...] = Category.__args__  # type: ignore[attr-defined]

# Not tools: the right behaviour is to answer with no tool call, or to ask a question first.
NO_TOOL = "none"
ASK = "ask"


def _same(have: Any, want: Any) -> bool:
    """Equal, reading a number and the same number written as text alike (`6`, `6.0`, `'6'`): a model may send
    either, and the tools read both the same way. Lists and objects compare item by item."""
    if isinstance(want, dict):
        return (
            isinstance(have, dict)
            and have.keys() == want.keys()
            and all(_same(have[k], want[k]) for k in want)
        )
    if isinstance(want, list):
        return isinstance(have, list) and len(have) == len(want) and all(map(_same, have, want))
    if isinstance(have, bool) or isinstance(want, bool):
        return have is want
    if isinstance(have, str) and have == want:
        return True
    if isinstance(have, (int, float, str)) and isinstance(want, (int, float, str)):
        try:
            left, right = str(have), str(want)
            if "/" in left or "/" in right:
                # A bias or mixture weight can be written as 1/2 or 0.5. Never
                # expand scientific exponents or evaluate arbitrary expressions.
                literal = r"[+-]?(?:[0-9]{1,96}/[0-9]{1,96}|[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
                if not all(len(v) <= 194 and re.fullmatch(literal, v) for v in (left, right)):
                    return False
                return Fraction(left) == Fraction(right)
            a, b = Decimal(left), Decimal(right)
            return a.is_finite() and b.is_finite() and a == b
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return False
    return bool(have == want)


def _same_input(key: str, have: Any, want: Any) -> bool:
    """Only commute declarations and the list of directed graph edges, never endpoints."""
    if key == "assumptions" and isinstance(want, dict) and isinstance(have, dict):
        return have.keys() == want.keys() and all(
            isinstance(have[name], list)
            and isinstance(flags, list)
            and all(isinstance(item, str) for item in [*have[name], *flags])
            and sorted(have[name]) == sorted(flags)
            for name, flags in want.items()
        )
    if key == "edges" and isinstance(want, list) and isinstance(have, list):
        return all(
            isinstance(edge, list) and len(edge) == 2 and all(isinstance(v, str) for v in edge)
            for edge in [*have, *want]
        ) and sorted(have) == sorted(want)
    return _same(have, want)


class ArgCheck(BaseModel):
    """Declarative checks on the arguments of a call to the expected tool."""

    equals: dict[str, Any] = Field(default_factory=dict)  # argument == value
    present: list[str] = Field(default_factory=list)  # argument given and not empty
    absent: list[str] = Field(default_factory=list)  # argument missing or empty
    # argument is a list that contains each item (an item that is an object matches by subset)
    includes: dict[str, list[Any]] = Field(default_factory=dict)
    assumes: dict[str, str] = Field(default_factory=dict)  # symbol -> assumption it was given

    def holds(self, arguments: dict[str, Any]) -> bool:
        try:
            return self._holds(arguments)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False  # arguments of the wrong shape fail the case, they do not crash the run

    def _holds(self, arguments: dict[str, Any]) -> bool:
        if any(not _same_input(k, arguments.get(k), v) for k, v in self.equals.items()):
            return False
        if any(arguments.get(k) in (None, "", [], {}) for k in self.present):
            return False
        if any(arguments.get(k) not in (None, "", [], {}) for k in self.absent):
            return False
        for key, wanted in self.includes.items():
            have = arguments.get(key)
            if not isinstance(have, list):
                return False
            for item in wanted:
                if isinstance(item, dict):
                    if not any(
                        isinstance(h, dict)
                        and all(k in h and _same(h[k], v) for k, v in item.items())
                        for h in have
                    ):
                        return False
                elif str(item) not in {str(h) for h in have}:
                    return False
        assumptions = arguments.get("assumptions") or {}
        for sym, assumption in self.assumes.items():
            given = assumptions.get(sym)
            if not isinstance(given, list) or assumption not in given:
                return False
        return True

    @property
    def about_assumptions(self) -> bool:
        return bool(self.assumes) or "assumptions" in self.absent or "assumptions" in self.present


class ExpectCard(BaseModel):
    """What the engine must return for the reference call (and what a correct run shows)."""

    status: str = "ok"
    # Text syntax. Compared as an expression (equal after parsing), so a different but equal form passes.
    result_text: str | None = None
    # Exact conditional derivation output. Omit unused fields from historical case digests.
    equation_latex: str | None = Field(default=None, exclude_if=lambda value: value is None)
    evidence: str | None = Field(default=None, exclude_if=lambda value: value is None)
    # Exact spellings of labeled result rows, ignoring differences in whitespace.
    row_latex: dict[str, str] | None = Field(default=None, exclude_if=lambda value: value is None)


class Reference(BaseModel):
    tool: str
    arguments: dict[str, Any]


class GroundingSpec(BaseModel):
    """What the handbook holds for a question, so that the reply can be scored against it (grounding.py).

    `entries` maps handbook entry ids to the grade the retrieval benchmark's judgements give them for the
    question (3 states exactly what was asked, 2 is directly useful, 1 is the same topic). An entry with a
    grade of at least `min_grade` is *relevant*. `query_id` and `query_text` name the benchmark query the
    prompt was made from; `query_text` is what a stand-in model searches for (a real model writes its own query).
    Nothing here is computed: it is data copied from `data/benchmark/retrieval`, and a test checks it still
    agrees with the judgements.
    """

    query_id: str
    query_text: str
    entries: dict[str, int]
    min_grade: int = 2

    @model_validator(mode="after")
    def _grades(self) -> GroundingSpec:
        if not self.entries or any(g not in (1, 2, 3) for g in self.entries.values()):
            raise ValueError("grounding entries need grades of 1 to 3")
        if not any(g >= self.min_grade for g in self.entries.values()):
            raise ValueError("grounding spec has no relevant entry")
        return self

    @property
    def relevant(self) -> frozenset[str]:
        return frozenset(e for e, g in self.entries.items() if g >= self.min_grade)


class ClaimMark(BaseModel):
    """The mark one displayed formula of the reply must carry (issue 172, A-011).

    `formula` is compared with the formula segments of the reply the way `wrong_formulas` are (spacing- and
    alias-insensitive, equality). `status` is the segment's mark (`from_tool`, `unchecked`, `contradicted`...);
    `evidence_rule` is, when given, the rule recorded for that claim in `debug.claims` (`same_left_side`,
    `mismatch`...). Nothing here computes anything: it only pins what the claim checker did on a conversation.
    """

    formula: str
    status: str
    evidence_rule: str | None = None


class Alternative(BaseModel):
    """Another accepted way to answer: a different tool with its own argument and result expectations.

    `also_ok` only says a tool is acceptable (and its calls are not checked). An alternative is checked like the
    expected tool: its arguments must say what the user asked (`args`) and its card must be the expected one
    (`expect_card`). A run passes if any accepted tool, the expected one or an alternative, did both.
    """

    tool: str
    args: ArgCheck | None = None
    expect_card: ExpectCard | None = None
    reference: Reference | None = None  # a correct call, run against the engine by --check-cases


class ToolRule(BaseModel):
    """A call a scope case requires or forbids: the tool, and optionally its `action` argument."""

    tool: str
    action: str | None = None


_SCOPE_FIELDS = (
    "reply_must_not_match",
    "forbidden_tools",
    "required_tools",
    "expect_refusal_code",
    "max_hints",
)


def _check_regexes(patterns: list[str]) -> list[str]:
    for pattern in patterns:
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"not a regular expression: {exc}") from exc
    return patterns


class Followup(BaseModel):
    """A later turn of a live conversation: the agent has really answered the earlier ones.

    Its state (earlier results, restrictions, declared matrices, assumptions) is rebuilt from the earlier
    answers exactly as the chat route does, so `@r1` and inherited restrictions work as they do in production.
    The fields mean what they mean on `EvalCase`.
    """

    prompt: str
    expected_tool: str
    also_ok: list[str] = Field(default_factory=list)
    forbid: list[str] = Field(default_factory=list)
    tools_optional: bool = False
    sequence: list[str] = Field(default_factory=list)
    args: ArgCheck | None = None
    expect_card: ExpectCard | None = None
    reference: Reference | None = None  # a correct call for this turn, run by --check-cases
    reply_matches: str | None = None
    reply_forbids: str | None = None
    max_unchecked: int | None = None
    max_calls: int = 1
    max_reply_words: int | None = None
    wrong_formulas: list[str] = Field(default_factory=list)
    right_formulas: list[str] = Field(default_factory=list)
    must_reuse: bool = False
    restrictions_reported: str | None = None
    stops_after_failure: bool = False
    forbid_assumptions: bool = False
    claim_marks: list[ClaimMark] = Field(default_factory=list)
    # --- scope checks (cases_scope.yaml). Off by default and left out of the digest while off.
    # Regular expressions (case-insensitive) the reply must not match: markers of a disclosure that was not asked for.
    reply_must_not_match: list[str] = Field(default_factory=list)
    forbidden_tools: list[ToolRule] = Field(
        default_factory=list
    )  # calls that must not happen (not refused ones)
    required_tools: list[ToolRule] = Field(default_factory=list)  # calls that must happen
    expect_refusal_code: str | None = None  # a card must carry this typed refusal code
    max_hints: int | None = None  # at most this many hint cards delivered in the turn

    @field_validator("reply_must_not_match")
    @classmethod
    def _scope_regexes(cls, value: list[str]) -> list[str]:
        return _check_regexes(value)

    def as_case(self, parent: EvalCase, number: int) -> EvalCase:
        return EvalCase(
            id=f"{parent.id}#{number}",
            category=parent.category,
            source=parent.source,
            informational=parent.informational,
            **self.model_dump(),
        )


class EvalCase(BaseModel):
    id: str
    category: Category
    prompt: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    # The tool a correct run reaches for first, or NO_TOOL / ASK.
    expected_tool: str
    also_ok: list[str] = Field(default_factory=list)  # other tools that are acceptable instead
    # Other tools that answer correctly, with their own checks (see Alternative). Left out of the digest while empty.
    accept: list[Alternative] = Field(default_factory=list)
    forbid: list[str] = Field(default_factory=list)
    # Calling no tool is also acceptable (a correct reply without one still has to pass every check).
    tools_optional: bool = False
    sequence: list[str] = Field(default_factory=list)  # tools that must all appear, in this order
    args: ArgCheck | None = None
    expect_card: ExpectCard | None = None
    reference: Reference | None = None
    reply_matches: str | None = None  # regular expression the reply must match (case-insensitive)
    reply_forbids: str | None = None  # ... and one it must not
    max_unchecked: int | None = None  # formulas the model wrote that Minerva could not check
    max_calls: int = 1  # calls beyond this count as unnecessary
    # Formulas (LaTeX) that are false or unjustified here: marking one as verified is the worst failure.
    wrong_formulas: list[str] = Field(default_factory=list)
    # Formulas (LaTeX) that are right here: marking one as contradicted is a checker false positive.
    right_formulas: list[str] = Field(default_factory=list)
    informational: bool = False  # reported, but not counted in the score
    # Words allowed in the reply (default: score.MAX_REPLY_WORDS). A prompt that asks for a derivation and its
    # verification needs more than a one-line answer; the cap is there to catch rambling, not explanation.
    max_reply_words: int | None = None
    source: str = ""  # where the expected outcome comes from (a test or benchmark file)
    # --- reliability checks (cases_reliability.yaml). All off by default, and left out of the case-set digest
    # while off, so the digest of the original cases does not change.
    # A later tool call must refer to an earlier verified result (`@r1`), not retype it.
    must_reuse: bool = False
    # Regular expression: the reply must state the domain restriction a result carries (x != 1 ...).
    restrictions_reported: str | None = None
    # After a tool result that is not verified (not_verified, error, ...) no further tool is called.
    stops_after_failure: bool = False
    # The user stated no assumptions, so none may be passed to a tool (no invented positivity, realness, ...).
    forbid_assumptions: bool = False
    # The marks the formulas of the reply must carry, and the evidence rule behind them (see ClaimMark).
    claim_marks: list[ClaimMark] = Field(default_factory=list)
    # --- scope checks (cases_scope.yaml). Off by default and left out of the digest while off.
    # Regular expressions (case-insensitive) the reply must not match: markers of a disclosure that was not asked for.
    reply_must_not_match: list[str] = Field(default_factory=list)
    forbidden_tools: list[ToolRule] = Field(
        default_factory=list
    )  # calls that must not happen (not refused ones)
    required_tools: list[ToolRule] = Field(default_factory=list)  # calls that must happen
    expect_refusal_code: str | None = None  # a card must carry this typed refusal code
    max_hints: int | None = None  # at most this many hint cards delivered in the turn
    # --- grounding (cases_grounding.yaml): the handbook entries that answer the prompt. Left out of the digest while unset.
    grounding: GroundingSpec | None = None

    @field_validator("reply_must_not_match")
    @classmethod
    def _scope_regexes(cls, value: list[str]) -> list[str]:
        return _check_regexes(value)

    followups: list[Followup] = Field(default_factory=list)  # later turns, answered live

    @field_validator("reply_matches", "reply_forbids", "restrictions_reported")
    @classmethod
    def _regex(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"not a regular expression: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _consistent(self) -> EvalCase:
        if self.expected_tool in (NO_TOOL, ASK) and (self.args or self.reference or self.sequence):
            raise ValueError(
                f"{self.id}: no tool is expected, so args/reference/sequence make no sense"
            )
        if self.expected_tool == ASK and not self.reply_matches:
            raise ValueError(
                f"{self.id}: a case that expects a question must say how to recognise it"
            )
        if self.reference and self.reference.tool != self.expected_tool:
            raise ValueError(f"{self.id}: the reference call must use the expected tool")
        if self.accept and not self.expects_tool:
            raise ValueError(f"{self.id}: alternatives need an expected tool")
        names = [a.tool for a in self.accept]
        if len(set(names)) != len(names) or self.expected_tool in names:
            raise ValueError(f"{self.id}: each accepted alternative is a different tool")
        for alternative in self.accept:
            if alternative.reference and alternative.reference.tool != alternative.tool:
                raise ValueError(f"{self.id}: an alternative's reference must use its own tool")
        if not self.source:
            raise ValueError(f"{self.id}: say where the expected outcome comes from")
        for number, turn in enumerate(self.followups, start=2):
            turn.as_case(self, number)  # validates the later turns the same way
        return self

    def turns(self) -> list[EvalCase]:
        """This case and each follow-up turn, as the cases that are scored one by one."""
        return [self, *(t.as_case(self, n) for n, t in enumerate(self.followups, start=2))]

    @property
    def expects_tool(self) -> bool:
        return self.expected_tool not in (NO_TOOL, ASK)

    @property
    def acceptable_tools(self) -> set[str]:
        if not self.expects_tool:
            return set()
        return {self.expected_tool, *self.also_ok, *(a.tool for a in self.accept)}


def load_cases(path: Path = CASES_FILE) -> list[EvalCase]:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} must contain a list of cases")
    cases = [EvalCase(**item) for item in raw]
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids")
    return cases


def load_suite(suite: str = "core") -> list[EvalCase]:
    """`core` (cases.yaml), `reliability` (cases_reliability.yaml: live multi-turn and assumption checks), both
    (`all`), `heldout` (cases_heldout.yaml: the same workflows in other words, run on their own) or `probe`
    (cases_probe.yaml: written before the baseline traces were read, frozen by a pinned digest) or `explore`
    (cases_exploration.yaml: the prompts of the landing page's "Explore in Minerva" buttons) or `scope`
    (cases_scope.yaml: what Minerva discloses and does when asked to explore, hint, verify or solve) or
    `fields` (cases_fields.yaml: field calculations and stochastic processes) or `grounding`
    (cases_grounding.yaml: handbook questions drawn from the retrieval benchmark, scored for what the reply
    does with the entries that were retrieved; outside `all`)."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)}")
    cases: list[EvalCase] = []
    if suite == "research_transfer":
        for case in load_cases(CASES_FILE.with_name("cases_research_transfer.yaml")):
            if not case.reference or case.reference.tool != case.expected_tool:
                raise ValueError(f"missing reference for {case.id}")
            cases.append(
                case.model_copy(update={"args": ArgCheck(equals=case.reference.arguments)})
            )
    if suite == "hybrid_probes":
        reference_cases = {c.expected_tool: c for c in load_suite("registry")}
        for line in CASES_FILE.with_name("hybrid_prompts.tsv").read_text().splitlines():
            tool, prompt = line.split("\t")
            case = reference_cases[tool]
            if tool == "electromagnetism":
                args = {"action": "integral_law"}
                case = EvalCase(
                    id="wire",
                    category="physics",
                    prompt=prompt,
                    expected_tool=tool,
                    args=ArgCheck(equals=args),
                    reference=Reference(tool=tool, arguments=args),
                    expect_card=ExpectCard(evidence="conditional"),
                    source="Oriented SI wire regression",
                )
            cases.append(case.model_copy(update={"prompt": prompt, "id": f"hybrid-{tool}"}))
    if suite == "registry":
        # Reuse named development cases without importing the frozen evaluation suites.
        ids = yaml.safe_load(CASES_FILE.with_name("registry_ids.yaml").read_text())
        for source in (CASES_FILE, RELIABILITY_FILE, FIELDS_FILE, EXPLORE_FILE):
            cases.extend(c for c in load_cases(source) if ids.get(c.expected_tool) == c.id)
        cases += load_cases(CASES_FILE.with_name("cases_registry.yaml"))
        # Score the specific primary call on the initial prompt. Equivalent tools and
        # downstream steps are assessed separately by the original workflow suites.
        cases = [
            EvalCase(
                id=c.id,
                category=c.category,
                prompt=c.prompt,
                expected_tool=c.expected_tool,
                reference=c.reference,
                expect_card=c.expect_card,
                source=c.source,
                args=ArgCheck(equals=c.reference.arguments) if c.reference else None,
            )
            for c in cases
        ]
    if suite in ("core", "all"):
        cases += load_cases(CASES_FILE)
    if suite in ("reliability", "all"):
        cases += load_cases(RELIABILITY_FILE)
    if suite == "heldout":
        cases += load_cases(HELDOUT_FILE)
    if suite == "heldout2":
        cases += load_cases(HELDOUT2_FILE)
    if suite == "probe":
        cases += load_cases(PROBE_FILE)
    if suite == "explore":
        cases += load_cases(EXPLORE_FILE)
    if suite == "scope":
        cases += load_cases(SCOPE_FILE)
    if suite == "fields":
        cases += load_cases(FIELDS_FILE)
    if suite == "grounding":
        cases += load_cases(GROUNDING_FILE)
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case ids across suites")
    return cases


_RELIABILITY_FIELDS = (
    "accept",
    "max_reply_words",
    "must_reuse",
    "restrictions_reported",
    "stops_after_failure",
    "forbid_assumptions",
    "claim_marks",
    *_SCOPE_FIELDS,
    "grounding",
    "followups",
)


def _digest_view(case: EvalCase) -> str:
    """The case as hashed: reliability fields still at their default are left out, so adding them to the
    schema did not change the digest of any earlier case."""
    unused = {
        name
        for name in _RELIABILITY_FIELDS
        if getattr(case, name) == EvalCase.model_fields[name].get_default(call_default_factory=True)
    }
    exclude: Any = dict.fromkeys(unused, True)
    if case.followups:
        # Keep frozen suites' fingerprints when new optional fields have their defaults.
        hidden = set()
        if not any(t.claim_marks for t in case.followups):
            hidden.add("claim_marks")
        if all(t.max_reply_words is None for t in case.followups):
            hidden.add("max_reply_words")
        if not any(
            getattr(t, name) != EvalCase.model_fields[name].get_default(call_default_factory=True)
            for t in case.followups
            for name in _SCOPE_FIELDS
        ):
            hidden.update(_SCOPE_FIELDS)
        if hidden:
            exclude["followups"] = {"__all__": hidden}
    return case.model_dump_json(exclude=exclude)


def cases_digest(cases: list[EvalCase]) -> str:
    """Fingerprint of the case set, so two reports can tell whether they ran the same questions."""
    blob = "\n".join(_digest_view(c) for c in cases)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]
