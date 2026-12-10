"""Checked answers for bounded vector requests."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from minerva_engine.vector.models import VectorInput, VectorResult

from .equations import Equation
from .segments import normalize
from .tools import ToolOutput

_FIELD = r"[A-Za-z\u2113]"
_TIMES = "\u00d7"
_ELL = "\u2113"
_CROSS = rf"(?:\({_FIELD}{_TIMES}{_FIELD}\){_TIMES}{_FIELD}|{_FIELD}{_TIMES}\({_FIELD}{_TIMES}{_FIELD}\))"
_COMPONENT_REQUEST = re.compile(
    r"(?:Please )?(?:use [^.!?]+? tool to )?(?P<before>only |just )?"
    r"(?:check|verify|compute|evaluate) (?P<after>only |just )?(?:the )?components of "
    r"(?P<expression>.+?)(?: from (?:these|the) supplied vectors)?\.?",
    re.IGNORECASE,
)
_TUPLE = re.compile(rf"(?<!\w)(?P<name>{_FIELD})\s*=\s*\((?P<values>[^()]*)\)")
_COMPONENT = re.compile(r"-?(?:[A-Za-z]|[0-9]+(?:\.[0-9]+)?)")
_POSITIVE = re.compile(r"(?<!\w)([A-Za-z])\s*>\s*0(?!\w|\.\d)")
_EXTRA_CONDITIONS = re.compile(
    r"[0-9=<>\\\u2260-\u2265\u2208]|"
    r"\b(?:assuming|assume|provided|suppose|if|units?|positive|negative|nonnegative|nonzero|"
    r"spherical|cylindrical|left-handed|nonorthogonal|newtons?|metres?|meters?|kilograms?)\b",
    re.IGNORECASE,
)
_DECLARATION_SUFFIX = re.compile(r"\s*(?:$|[.,;)]|(?:and|or|with)\b)", re.IGNORECASE)
_SCOPE = re.compile(r"I only need this (?:[A-Za-z -]+ )?check(?: before I [^.!?]+ myself)?\.", re.I)
_OTHER_REQUEST = re.compile(
    r"\?|\b(?:please|also|can you|could you|want you to|need you to|tell me)\b|"
    r"(?:^|\b(?:and|then)\s+)(?:show|find|calculate|derive|explain|prove|check)\b",
    re.I,
)


def _notation(text: str) -> str:
    text = text.replace("\u2212", "-").replace(r"\times", _TIMES).replace(r"\ell", _ELL)
    text = re.sub(r"\\(?:left|right|mathbf|boldsymbol|vec)\b", "", text)
    return re.sub(r"[\s${}]", "", text)


@dataclass(frozen=True)
class CrossCheck:
    expression: str
    supplied: str

    def summary(self, output: ToolOutput) -> str:
        if output.status != "ok" or output.card.type != "vector":
            return ""
        result = VectorResult.model_validate(output.card.data["result"])
        if (
            result.action != "evaluate"
            or result.coordinates != "cartesian"
            or not result.result_latex
            or result.verification is None
            or not result.verification.passed
            or len(result.intermediates) != 1
            or _notation(result.input_latex) != self.expression
        ):
            return ""
        request = VectorInput.model_validate(output.card.data["request"])
        names = set(re.findall(_FIELD, self.expression))
        fields = {_ELL if field.name == "ell" else field.name: field for field in request.fields}
        if set(fields) != names or len(fields) != len(request.fields) or request.premises:
            return ""
        written = list(_TUPLE.finditer(self.supplied))
        if len(written) != len(fields) or {match["name"] for match in written} != names:
            return ""
        for match in written:
            field = fields[match["name"]]
            parts = [part.strip().replace("\u2212", "-") for part in match["values"].split(",")]
            if (
                field.kind != "vector"
                or parts != field.components
                or any(_COMPONENT.fullmatch(part) is None for part in parts)
                or not _DECLARATION_SUFFIX.match(self.supplied, match.end())
            ):
                return ""
        positive = _POSITIVE.findall(self.supplied)
        context = _POSITIVE.sub("", _TUPLE.sub("", self.supplied))
        if _EXTRA_CONDITIONS.search(context):
            return ""
        if request.assumptions != {symbol: ["positive"] for symbol in positive}:
            return ""
        assumptions = [f"{symbol} > 0" for symbol in dict.fromkeys(positive)]

        inner = result.intermediates[0]
        summary = [
            f"For the supplied Cartesian vectors, the inner cross product ${inner.input_latex}$ "
            f"gives ${inner.result_latex}$, numerically checked at {inner.points_agreed} sample points.",
            f"The requested product ${result.input_latex}$ gives ${result.result_latex}$, numerically "
            f"checked at {result.verification.points_agreed} sample points.",
        ]
        if assumptions:
            summary[0] += " The computation used " + " and ".join(assumptions) + "."
        for label, restrictions, complete in (
            ("inner cross product", inner.restrictions_latex, inner.restrictions_complete),
            ("requested product", result.restrictions_latex, result.restrictions_complete),
        ):
            if restrictions:
                described = ", ".join(f"${value}$" for value in restrictions)
                summary.append(f"The {label} is valid only where {described}.")
            if not complete:
                summary.append(f"Additional restrictions may apply to the {label}.")
        return "\n\n".join(summary)


def bounded_cross_check(text: str) -> CrossCheck | None:
    """Recognize a bounded directive plus a literal nested expression, or leave the turn to the model."""
    if _TIMES not in text and r"\times" not in text:
        return None
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    has_scope = _SCOPE.fullmatch(sentences[-1]) is not None
    if has_scope:
        sentences.pop()
    if not sentences or any(_OTHER_REQUEST.search(sentence) for sentence in sentences[:-1]):
        return None
    match = _COMPONENT_REQUEST.fullmatch(sentences[-1])
    if match is None or not (has_scope or match["before"] or match["after"]):
        return None
    expression = _notation(match["expression"])
    if re.fullmatch(_CROSS, expression) is None:
        return None
    return CrossCheck(expression, " ".join(sentences[:-1]))


def referenced_electric_field(text: str, equations: Mapping[int, Equation]) -> Equation | None:
    """A divergence or charge-density request for a numbered E. Leave compound requests open."""
    match = re.fullmatch(
        r"(?:can you |please )?(?:take|compute|find|calculate|give) (?:the )?"
        r"(?:divergence of|(?:SI )?charge density (?:for|of)) "
        r"(?:equation|eq\.?)\s*\(?(\d{1,9})\)?[?.!]?",
        text.strip(),
        re.I,
    )
    if not match:
        return None
    equation = equations.get(int(match[1]))
    if (
        equation
        and equation.latex.partition("=")[0].strip() in (r"\mathbf{E}", r"\vec{E}", "E")
        and "=" in equation.latex
    ):
        return equation
    return None


def electric_divergence_result(output: ToolOutput, equation: Equation) -> VectorResult | None:
    """Tie the checked calculation to the exact field the user selected."""
    if output.status != "ok" or output.card.type != "vector":
        return None
    request = VectorInput.model_validate(output.card.data["request"])
    rhs = equation.latex.rsplit("=", 1)[-1].strip()
    if (
        request.fields
        or request.premises
        or request.target
        or request.assumptions
        or normalize(request.expression) != normalize(rf"\nabla\cdot\left({rhs}\right)")
    ):
        return None
    result = VectorResult.model_validate(output.card.data["result"])
    if not result.charge_density_latex or not result.verification or not result.verification.passed:
        return None
    return result


def electric_divergence_summary(result: VectorResult, equation: Equation) -> str:
    s = result.singular
    if s is None or s.proof_status != "derived":
        return ""
    text = (
        f"For the field in equation ({equation.number}) as written, the classical divergence "
        f"where ${s.classical_domain_latex}$ is ${s.classical_latex}$. The shrinking-sphere flux gives the point-source "
        f"coefficient ${s.strength_latex}$. The distributional divergence is "
        f"${s.distributional_latex}$.\n\nIn SI units, Gauss's law gives ${result.charge_density_latex}$."
    )
    if equation.source == "written_by_model":
        text += " The calculation takes the earlier model-written field as input."
    return text
