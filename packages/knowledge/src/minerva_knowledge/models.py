"""Schema of the knowledge base.

Entries live in YAML files under `data/entries/`; chapters in `data/chapters.yaml`.
Adding content means adding YAML, not code. Every entry declares how it can be verified
(`verification`) and the test suite runs the matching checker, so an entry cannot claim
more than it has been checked for.
"""

from __future__ import annotations

from typing import Annotated, Literal

from minerva_engine import Rule, RuleCondition
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EntryKind = Literal[
    "identity",
    "derivative",
    "integral",
    "series",
    "symmetry",
    "equation",
    "constant",
    "theorem",
    "method",
]

# How an entry is checked by the test suite and the build:
#   symbolic    - SymPy proves/checks it (rule verification, differentiation)
#   numeric     - checked by numerical evaluation at sample points (integrals, series)
#   structural  - checked by the tensor canonicalizer
#   dimensional - dimensional consistency only (physics equations)
#   distributional - an identity between distributions (Dirac delta, Heaviside): exact conditions plus
#                    a test-function pairing; pointwise sampling cannot see a delta
#   stated      - recorded from the literature, NOT machine-checked; never auto-applied
Verification = Literal[
    "symbolic", "numeric", "structural", "dimensional", "distributional", "stated"
]


class Reference(BaseModel):
    """Pointer to a source. Citation only: no text from the source is reproduced."""

    # An unquoted comma in a one-line YAML mapping cuts the source short and turns the rest into a stray key.
    model_config = ConfigDict(extra="forbid")

    source: str
    locator: str | None = None
    url: str | None = None

    @field_validator("url")
    @classmethod
    def _http_only(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("https://", "http://")):
            raise ValueError("reference url must be http(s)")
        return value


class SymbolDoc(BaseModel):
    name: str
    meaning: str
    unit: str | None = None  # SI base-unit expression such as "kg*m/s**2"; "1" if dimensionless


class DerivativeCheck(BaseModel):
    kind: Literal["derivative"] = "derivative"
    function: str
    variable: str
    result: str


class AntiderivativeCheck(BaseModel):
    kind: Literal["antiderivative"] = "antiderivative"
    integrand: str
    antiderivative: str
    variable: str


class ParamRange(BaseModel):
    min: float
    max: float

    @model_validator(mode="after")
    def _ordered(self) -> ParamRange:
        if self.min >= self.max:
            raise ValueError("min must be below max")
        return self


class IntegralCheck(BaseModel):
    kind: Literal["integral"] = "integral"
    integrand: str
    variable: str
    lower: str
    upper: str
    result: str
    params: dict[str, ParamRange] = Field(default_factory=dict)


class SeriesCheck(BaseModel):
    kind: Literal["series"] = "series"
    term: str
    index: str
    lower: int
    upper: str = "oo"
    result: str
    params: dict[str, ParamRange] = Field(default_factory=dict)


class RootFormulaCheck(BaseModel):
    """A closed-form root formula: substituting each root into the polynomial must give zero."""

    kind: Literal["root_formula"] = "root_formula"
    polynomial: str
    variable: str
    roots: list[str]
    index: str | None = None  # symbol used for branches such as k = 0, 1, 2
    index_values: list[int] = Field(default_factory=lambda: [0])
    params: dict[str, ParamRange] = Field(default_factory=dict)


class TensorCheck(BaseModel):
    kind: Literal["tensor"] = "tensor"
    input: str
    tensors: dict[str, dict[str, int | str]]
    expected: str


class EquationCheck(BaseModel):
    kind: Literal["equation"] = "equation"
    lhs: str
    rhs: str
    units: dict[str, str]


class DistributionCheck(BaseModel):
    """One concrete instance of a distribution identity, run through the engine's distribution
    operation (exact conditions plus a test-function pairing) and compared with ``expected``."""

    kind: Literal["distribution"] = "distribution"
    action: Literal["simplify", "integrate", "differentiate"]
    input: str  # text syntax, e.g. DiracDelta(a*x + b)
    expected: str  # the result written by hand, text syntax
    variable: str = "x"
    assumptions: dict[str, list[str]] = Field(default_factory=dict)  # `variable` is added as real
    lower: str | None = None
    upper: str | None = None
    endpoint: Literal["half", "include", "exclude"] | None = None


class PointSourceField(BaseModel):
    """A field of a point-source check, given explicitly (components in text syntax)."""

    name: str
    kind: Literal["scalar", "vector"]
    components: list[str]


class PointSourceCheck(BaseModel):
    """One concrete instance of a point-source identity (`div F = K delta^(3)(r - a)`, `lap f = K delta^(3)`),
    run through the engine's `distributional` action: the hypotheses of the shrinking-sphere argument are
    checked exactly, independent test-function pairings must agree, and the engine must confirm `target` (the
    right-hand side written by hand, LaTeX) with the same coefficient and source. Pointwise sampling is never
    used: a delta is zero at every point a sampler can draw."""

    kind: Literal["point_source"] = "point_source"
    expression: str  # LaTeX: \\nabla\\cdot(...) or \\nabla^{2}(...)
    coordinates: Literal["cartesian", "cylindrical", "spherical"] = "cartesian"
    fields: list[PointSourceField] = Field(default_factory=list)
    constants: list[str] = Field(default_factory=list)
    assumptions: dict[str, list[str]] = Field(default_factory=dict)
    target: str  # the identity's right-hand side, LaTeX, e.g. 4\\pi\\delta^{(3)}(\\mathbf r)


class VectorIdentityCheck(BaseModel):
    """An identity between vector expressions, checked by the engine's vector calculus: the difference
    of the two sides is evaluated for abstract fields in Cartesian, cylindrical and spherical
    coordinates (exact components and an independent Cartesian finite-difference reading) and must be
    zero. `requires: [c2]` means the identity needs equal mixed partial derivatives: it is checked for
    fields declared twice continuously differentiable and applied only to such fields."""

    kind: Literal["vector_identity"] = "vector_identity"
    lhs: str  # text syntax over the typed variables of `fields`
    rhs: str
    fields: dict[str, Literal["scalar", "vector"]]
    requires: list[Literal["c2"]] = Field(default_factory=list)


class VectorEquationCheck(BaseModel):
    """A field equation with vector operators, checked for dimensional consistency only (units): the
    gradient, divergence and curl divide by a length, the Laplacian by a length squared, a time
    derivative by a time. `premise: true` means a user may adopt it as a premise of a derivation: it is
    then a field equation they supply, never a verified identity."""

    kind: Literal["vector_equation"] = "vector_equation"
    lhs: str  # text syntax, e.g. "curl(E)"
    rhs: str
    fields: dict[str, Literal["scalar", "vector"]]
    units: dict[str, str]  # SI base-unit expression of every symbol
    constants: list[str] = Field(
        default_factory=list
    )  # symbols that do not depend on position or time
    premise: bool = False


Check = Annotated[
    DerivativeCheck
    | AntiderivativeCheck
    | IntegralCheck
    | SeriesCheck
    | RootFormulaCheck
    | TensorCheck
    | EquationCheck
    | DistributionCheck
    | PointSourceCheck
    | VectorIdentityCheck
    | VectorEquationCheck,
    Field(discriminator="kind"),
]


class ConstantValue(BaseModel):
    value: str  # decimal string, e.g. "299792458" or "6.67430e-11"
    uncertainty: str | None = None  # None means exact (defined) value
    unit: str


class Entry(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
    title: str
    kind: EntryKind
    chapter: str  # chapter id from chapters.yaml, e.g. "math.trigonometry"
    section: str | None = None
    statement_latex: str | None = None  # defaults to lhs = rhs of `rule`
    validity: str = ""
    tags: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    reference: Reference | None = None
    provenance: Literal["original", "public-domain-fact"] = "original"
    verification: Verification
    rule: Rule | None = None
    check: Check | None = None
    symbols: list[SymbolDoc] = Field(default_factory=list)
    # Problem features this method applies to (e.g. `poly:degree:5`); used to retrieve methods for a problem.
    applies_to: list[str] = Field(default_factory=list)
    constant: ConstantValue | None = None
    notes: str = ""

    @field_validator("tags", "keywords")
    @classmethod
    def _short(cls, value: list[str]) -> list[str]:
        if len(value) > 30:
            raise ValueError("too many tags/keywords")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Entry:
        v = self.verification
        if v == "stated":
            if self.rule is not None or self.check is not None:
                raise ValueError("a `stated` entry must not carry machine-checkable content")
            if not self.statement_latex:
                raise ValueError("a `stated` entry needs statement_latex")
            return self
        if self.rule is None and self.check is None:
            raise ValueError("a checked entry needs a `rule` or a `check`")
        if self.rule is not None and self.rule.id != self.id:
            raise ValueError("rule.id must equal the entry id")
        if self.rule is None and not self.statement_latex:
            raise ValueError("entries without a rule need statement_latex")
        expected = {
            "symbolic": ("rule", "derivative", "antiderivative", "vector_identity"),
            "numeric": (
                "rule",
                "derivative",
                "antiderivative",
                "integral",
                "series",
                "root_formula",
            ),
            "structural": ("tensor",),
            "dimensional": ("equation", "vector_equation"),
            "distributional": ("distribution", "point_source"),
        }[v]
        source = "rule" if self.rule is not None else (self.check.kind if self.check else "")
        if source not in expected:
            raise ValueError(f"verification {v!r} does not match content {source!r}")
        return self


class Section(BaseModel):
    id: str
    title: str


class Chapter(BaseModel):
    id: str
    book: Literal["mathematics", "physics"]
    title: str
    summary: str = ""
    planned: bool = False  # in the outline but without entries yet
    sections: list[Section] = Field(default_factory=list)


__all__ = [
    "AntiderivativeCheck",
    "Chapter",
    "Check",
    "ConstantValue",
    "DerivativeCheck",
    "Entry",
    "EntryKind",
    "EquationCheck",
    "IntegralCheck",
    "ParamRange",
    "PointSourceCheck",
    "PointSourceField",
    "Reference",
    "RootFormulaCheck",
    "Rule",
    "RuleCondition",
    "Section",
    "SeriesCheck",
    "SymbolDoc",
    "TensorCheck",
    "VectorEquationCheck",
    "VectorIdentityCheck",
    "Verification",
]
