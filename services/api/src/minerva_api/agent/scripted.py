"""A deterministic stand-in for the language model.

Used for tests, for developing the chat interface without a model host, and for design review.
It follows simple keyword rules and emits real tool calls, so the tools, cards and verification
marks in the interface are the real ones; only the "thinking" is scripted.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .llm import Chunk, LLMError, ToolCall

_DOLLAR = re.compile(r"\$([^$]+)\$")


_GEOMETRIES: dict[str, dict[str, Any]] = {
    "polar": {
        "coordinates": ["r", "theta"],
        "metric": [["1", "0"], ["0", "r^2"]],
        "assumptions": {"r": ["positive"]},
    },
    "sphere": {
        "coordinates": ["theta", "phi"],
        "metric": [["a^2", "0"], ["0", "a^2 \\sin^2\\theta"]],
        "assumptions": {"a": ["positive"]},
    },
    "schwarzschild": {
        "coordinates": ["t", "r", "theta", "phi"],
        "metric": [
            ["-(1-2M/r)", "0", "0", "0"],
            ["0", "(1-2M/r)^{-1}", "0", "0"],
            ["0", "0", "r^2", "0"],
            ["0", "0", "0", "r^2 \\sin^2\\theta"],
        ],
        "assumptions": {"M": ["positive"], "r": ["positive"]},
    },
    # The metric of the chat of 2026-11-26, entries in two syntaxes: read entry by entry under `format: auto`.
    "mixed": {
        "coordinates": ["t", "r", "theta", "phi"],
        "metric": [
            ["-(1-2M/r)", "0", "0", "0"],
            ["0", "(1-2M/r)^{-1}", "0", "0"],
            ["0", "0", "r^2", "0"],
            ["0", "0", "0", "r^2*sin(theta)^2"],
        ],
        "assumptions": {"M": ["positive"], "r": ["positive"]},
    },
}
_GEOMETRY_WORDS = (
    ("christoffel", "christoffel"),
    ("riemann", "riemann"),
    ("ricci scalar", "ricci_scalar"),
    ("ricci", "ricci"),
    ("einstein", "einstein"),
    ("kretschmann", "kretschmann"),
    ("geodesic", "geodesics"),
)


def _scripted_geometry(lower: str) -> dict[str, Any]:
    name = next((n for n in _GEOMETRIES if n in lower), "polar")
    quantities = [q for word, q in _GEOMETRY_WORDS if word in lower] or ["christoffel"]
    if "ricci scalar" in lower and "ricci" in quantities:
        quantities.remove("ricci")
    return {**_GEOMETRIES[name], "quantities": quantities}


def _scripted_vector(latex: str, lower: str) -> dict[str, Any]:
    """Development stand-in: bold letters are vector fields, other single letters scalar fields."""
    # `\mathbf{r}` is the position vector, never a declared field
    vectors = sorted(set(re.findall(r"\\mathbf\{([A-Za-z])\}", latex)) - {"r"})
    bare = re.sub(r"\\[A-Za-z]+|\{[^}]*\}", " ", latex)
    scalars = sorted(set(re.findall(r"(?<![A-Za-z])([a-z])(?![A-Za-z])", bare)) - set(vectors))
    if "spherical" in lower:
        system, coordinates = "spherical", "r"
    elif "cylindrical" in lower:
        system, coordinates = "cylindrical", "z"
    else:
        system, coordinates = "cartesian", "xyz"
    scalars = [n for n in scalars if n not in coordinates and n != "t"]
    fields = [{"name": n, "kind": "vector"} for n in vectors]
    fields += [{"name": n, "kind": "scalar"} for n in scalars]
    args: dict[str, Any] = {"expression": latex, "coordinates": system, "fields": fields}
    if "distribution" in lower or "delta" in lower or "point charge" in lower:
        args["action"] = (
            "distributional"  # a point source: the delta term, not only the classical 0
        )
    return args


_MVN_WORDS = ("bivariate normal", "bivariate gaussian", "multivariate normal", "joint normal")
_MVN_MODEL_LINE = re.compile(
    r"model \(send exactly this again for a follow-up\): mean=(\[.*?\]); covariance=(\[\[.*?\]\])"
    r"(?:; variables=(\[.*?\]))?$",
    re.M,
)
_NUMBER_TEXT = r"-?\d+(?:\.\d+)?(?:/\d+)?"


def _scripted_mvn(
    user: str, lower: str, messages: Sequence[dict[str, Any]]
) -> dict[str, Any] | None:
    """Development stand-in for a model asked about a bivariate Normal: the model (mean, covariance, names)
    is taken from the user's own message, else from the model line an earlier result printed; nothing is
    defaulted, and a missing piece is a question."""
    mean: list[str] | None = None
    covariance: list[list[str]] | None = None
    variables: list[str] | None = None
    if found := re.search(r"mean\s*\(([^()]*)\)", lower):
        mean = [p.strip() for p in found.group(1).split(",")]
    if found := re.search(r"covariance\s*\[\s*\[([^\]]*)\]\s*,\s*\[([^\]]*)\]\s*\]", lower):
        covariance = [[p.strip() for p in row.split(",")] for row in found.groups()]
    if found := re.search(r"\bfor \(([A-Za-z]\w*)\s*,\s*([A-Za-z]\w*)\)", user):
        variables = list(found.groups())
    if mean is None or covariance is None:
        for message in reversed(messages):
            if message["role"] != "tool":
                continue
            line = _MVN_MODEL_LINE.search(str(message.get("content", "")))
            if line:
                mean, covariance = json.loads(line.group(1)), json.loads(line.group(2))
                if variables is None and line.group(3):
                    variables = json.loads(line.group(3))
                break
    if mean is None or covariance is None or len(mean) != 2:
        return None
    args: dict[str, Any] = {"mean": mean, "covariance": covariance}
    if variables:
        args["variables"] = variables
    names = variables or []
    if "marginal" in lower:
        kept = re.search(r"marginal of \$?([A-Za-z]\w*)", user)
        args.update(action="marginal", keep=kept.group(1) if kept else (names or ["x"])[0])
    elif "condition" in lower or "given" in lower:
        value = re.search(rf"([A-Za-z]\w*)\s*=\s*({_NUMBER_TEXT})", user)
        if value is None:
            return None
        args.update(action="conditional", given={value.group(1): value.group(2)})
    elif "correlation" in lower or "moments" in lower:
        args["action"] = "moments"
    else:
        args["action"] = "density"
    return args


_PLOT_WORDS = re.compile(r"\b(plot|graph|sketch)\b")
# multiples of pi first (else "2pi" reads as 2), then numbers with an optional exponent ("1.5e3")
_PLOT_NUMBER = r"-?(?:\d*(?:\.\d+)?\*?pi|\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
_PLOT_WINDOW = re.compile(
    rf"\b(?:from|between|on)\s+(?:\w\s*=\s*)?\[?\s*({_PLOT_NUMBER})\s*(?:to|and|,)\s*({_PLOT_NUMBER})"
)
_PLOT_FAMILY = re.compile(r"density of (?:an? |the )?([a-z]+)")
_PLOT_PARAMETER = re.compile(
    r"\b(mu|sigma|lambda|lam|alpha|beta|p|n|k|theta)\s*(?:=|is|of)?\s*(-?\d+(?:\.\d+)?)"
)
_PLOT_KNOWN = {"sin", "cos", "tan", "exp", "log", "ln", "sqrt", "abs", "pi", "sinh", "cosh", "tanh"}


def _scripted_plot(user: str, lower: str) -> dict[str, Any] | None:
    """Development stand-in for a model asked to plot: the window and every number are read from the user's
    own message, nothing is defaulted, and a missing piece is a question (None)."""
    window = _PLOT_WINDOW.search(lower)
    # text syntax reads no juxtaposition: "2pi" is sent as "2*pi"
    ends = [re.sub(r"(\d)pi", r"\1*pi", g) for g in window.groups()] if window else []
    bounds = {"lower": ends[0], "upper": ends[1]} if window else None
    family = _PLOT_FAMILY.search(lower)
    if family:
        curve: dict[str, Any] = {"family": family.group(1)}
        params = dict(
            _PLOT_PARAMETER.findall(lower.split("with", 1)[-1] if "with" in lower else "")
        )
        if not params:
            return None
        curve["parameters"] = params
        args: dict[str, Any] = {"curves": [curve]}
        if bounds:
            args["window"] = bounds
        return args
    found = re.search(
        r"\b(?:plot|graph|sketch)\s+(?:the function\s+)?\$?([^$]+?)\$?\s+(?:from|between|on)\b",
        user,
        re.I,
    )
    if found is None or bounds is None:
        return None
    expression = found.group(1).strip().rstrip(",")
    letters = set(re.findall(r"[A-Za-z]+", expression)) - _PLOT_KNOWN
    if len(letters) != 1:
        return None
    return {
        "curves": [{"expression": expression, "variable": letters.pop()}],
        "window": bounds,
    }


_APPROXIMATION = re.compile(
    r"pad[eé]|chebyshev|fourier|legendre|laurent|spline|continued fraction|euler.?maclaurin|asymptotic|approximat"
)
_NUMBER = r"(-?[\w\\./]+)"


def _approximation_args(lower: str, latex: str) -> dict[str, Any]:
    """The arguments of an `approximation` call, taken only from what the user wrote (nothing is defaulted)."""
    args: dict[str, Any] = {"latex": latex}
    methods = (
        ("continued fraction", "continued_fraction"),
        ("maclaurin", "euler_maclaurin"),
        ("pad", "pade"),
        ("chebyshev", "chebyshev"),
        ("fourier", "fourier"),
        ("legendre", "legendre"),
        ("laurent", "laurent"),
        ("spline", "piecewise"),
        ("asymptotic", "asymptotic"),
    )
    args["method"] = next((m for key, m in methods if key in lower), "auto")
    if found := re.search(r"\[(\d+)\s*/\s*(\d+)\]", lower):
        args["degree"], args["denominator_degree"] = int(found.group(1)), int(found.group(2))
    if found := re.search(r"degree (\d+)", lower):
        args["degree"] = int(found.group(1))
    if found := re.search(r"order (\d+)", lower):
        args["order"] = int(found.group(1))
    if found := re.search(r"(\d+) (?:fourier )?modes?", lower):
        args["modes"] = int(found.group(1))
    if found := re.search(rf"about {_NUMBER}", lower):
        args["point"] = found.group(1)
    elif "infinity" in lower or "large x" in lower:
        args["point"] = "oo"
    if found := re.search(rf"from {_NUMBER} to {_NUMBER}", lower):
        args["lower"], args["upper"] = found.group(1), found.group(2)
    if found := re.search(rf"period {_NUMBER}", lower):
        args["period"] = found.group(1)
    if found := re.search(
        r"(?:below|within|tolerance of|error of)\s+(\d*\.?\d+(?:e-?\d+)?)", lower
    ):
        args["tolerance"] = found.group(1)
        for kind in ("absolute", "relative"):
            if kind in lower:
                args["tolerance_kind"] = kind
    return args


class ScriptedLLM:
    name = "scripted"
    provider = "scripted"

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay

    async def _say(self, text: str) -> AsyncIterator[Chunk]:
        for word in re.findall(r"\S+\s*", text):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield Chunk(text=word)

    async def chat(
        self, messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]
    ) -> AsyncIterator[Chunk]:
        last = messages[-1]
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        lower = user.lower()
        latex = (_DOLLAR.findall(user) or [""])[0].strip()
        # Two behaviours a real model can show, to exercise the interface and the loop without one.
        if "simulate a model host failure" in lower:
            raise LLMError("The model host is not reachable.")
        if "repeat the same call" in lower:
            yield Chunk(tool_calls=[ToolCall("simplify", {"latex": latex or "x"})])
            return
        if last["role"] == "tool":
            async for chunk in self._after_tool(messages):
                yield chunk
            return

        if (re.search(r"\bode\b", lower) or "differential equation" in lower) and latex:
            async for chunk in self._ode(user, lower):
                yield chunk
            return

        if "without tools" in lower or "just tell me" in lower:
            async for c in self._say(
                "Here is the value from memory: $\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}$. "
                "I did not run a tool for this."
            ):
                yield c
        elif any(w in lower for w in _MVN_WORDS):
            mvn_args = _scripted_mvn(user, lower, messages)
            if mvn_args is None:
                async for c in self._say(
                    "I need the mean and the covariance matrix (and the names of the two components). "
                    "I will not choose them."
                ):
                    yield c
            else:
                async for c in self._say("I will compute it and check it by quadrature. "):
                    yield c
                yield Chunk(tool_calls=[ToolCall("multivariate_normal", mvn_args)])
        elif _PLOT_WORDS.search(lower):
            plot_args = _scripted_plot(user, lower)
            if plot_args is None:
                async for c in self._say(
                    "I need the expression and the window (where to draw it), or the family and its numbers, "
                    "from you. I will not choose them."
                ):
                    yield c
            else:
                async for c in self._say("I will draw it. "):
                    yield c
                yield Chunk(tool_calls=[ToolCall("plot", plot_args)])
        elif "substitut" in lower and len(_DOLLAR.findall(user)) >= 2:
            # Development stand-in: the first formula is the expression, the others are the user's relations.
            formulas = [f.strip() for f in _DOLLAR.findall(user)]
            args_sub: dict[str, Any] = {"latex": formulas[0], "relations": formulas[1:5]}
            if "all at once" in lower:
                args_sub["order"] = "simultaneous"
            elif "in order" in lower or "as listed" in lower:
                args_sub["order"] = "given"
            async for c in self._say("I will substitute your relation and verify each step. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("substitute", args_sub)])
        elif ("solve for" in lower or "isolate" in lower or "rearrange" in lower) and "=" in latex:
            unknown = (
                m.group(1)
                if (
                    m := re.search(
                        r"(?:solve for|isolate|rearrange for)\s+\$?([A-Za-z]\w*)", user, re.I
                    )
                )
                else "x"
            )
            async for c in self._say(
                "I will solve it for that variable and check every solution. "
            ):
                yield c
            yield Chunk(
                tool_calls=[ToolCall("isolate_variable", {"equation": latex, "variable": unknown})]
            )
        elif ("collect" in lower or "only the part" in lower or "just the part" in lower) and latex:
            formulas = [f.strip() for f in _DOLLAR.findall(user)]
            action = next(
                (a for a in ("collect", "expand", "factor", "cancel", "simplify") if a in lower),
                "expand",
            )
            args_rw: dict[str, Any] = {"latex": formulas[0], "action": action}
            if action == "collect":
                args_rw["by"] = [m.group(1) if (m := re.search(r"by\s+(\w+)", user)) else "x"]
            if len(formulas) > 1:
                args_rw["part"] = formulas[1]
            async for c in self._say(
                "I will change just that part and verify the whole expression. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("rewrite_part", args_rw)])
        elif latex and "\\nabla" in latex:
            vector_args = _scripted_vector(latex, lower)
            async for c in self._say("I will compute that and check it independently. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("vector_calculus", vector_args)])
        elif "moments" in lower and "normal" in lower and "variance" in lower:
            # Development stand-in: the moments of a Normal with variance v, with no assumption on v
            # (its constraint is then a premise of the result, never silently true).
            async for c in self._say(
                "I will derive the moments and check them against the density. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "statistical_model",
                        {
                            "family": "normal",
                            "parametrization": "variance",
                            "parameters": {"mu": "0", "v": "v"},
                            "action": "moments",
                        },
                    )
                ]
            )
        elif "maximum likelihood" in lower or "mle" in lower.split() or "estimator" in lower:
            # Development stand-in: independence must be stated by the user, as a real model must ask.
            independent = any(w in lower for w in ("independent", "i.i.d", "iid"))
            if not independent:
                async for c in self._say(
                    "Before I derive it: are the observations independent and identically distributed?"
                ):
                    yield c
            else:
                stat_args: dict[str, Any] = {
                    "family": "normal",
                    "parametrization": "variance",
                    "observation": "x",
                    "sample_size": "n",
                    "iid": True,
                    "action": "mle",
                    "assumptions": {"n": ["integer", "positive"], "x": ["real"], "v": ["positive"]},
                }
                if "known variance" in lower:
                    stat_args.update(parameters={"v": "v"}, estimate=["mu"])
                else:
                    stat_args.update(estimate=["mu", "v"])
                async for c in self._say(
                    "I will derive and verify the estimator from the likelihood. "
                ):
                    yield c
                yield Chunk(tool_calls=[ToolCall("statistical_model", stat_args)])
        elif re.search(r"\bvar(?:iance)?\b", lower) and (
            "var(" in lower or "operatorname{var}" in lower or "variance of" in lower
        ):
            exp_args: dict[str, Any] = {
                "latex": latex or "\\operatorname{Var}(X+Y)",
                "random": ["X", "Y"],
                "action": "expand",
            }
            if "independent" in lower:
                exp_args["independent"] = [["X", "Y"]]
            async for c in self._say("I will expand it by linearity and verify it. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("expectation", exp_args)])
        elif any(w in lower for w in ("partition function", "free energy", "heat capacity")):
            # Development stand-in: a two-level system, or a quantum oscillator if one is mentioned. A real
            # model takes the spectrum from the user and asks when it is missing.
            if "oscillator" in lower:
                sm_args: dict[str, Any] = {
                    "action": "derive",
                    "system": {"kind": "level_family", "energy": "hbar*omega*(n + 1/2)"},
                    "assumptions": {"hbar": ["positive"], "omega": ["positive"]},
                    "quantities": ["Z", "F", "U"],
                }
            else:
                sm_args = {
                    "action": "derive",
                    "system": {
                        "kind": "levels",
                        "levels": [{"energy": "0"}, {"energy": "epsilon"}],
                    },
                    "assumptions": {"epsilon": ["positive"]},
                    "quantities": ["Z", "F", "U"],
                }
                if "heat capacity" in lower:
                    sm_args["partials"] = [
                        {"of": "U", "variable": "T", "held_fixed": [], "label": "C"}
                    ]
            async for c in self._say("I will derive that from the spectrum and have it checked. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("statistical_mechanics", sm_args)])
        elif any(
            w in lower
            for w in ("christoffel", "geodesic", "curvature", "riemann", "ricci", "kretschmann")
        ):
            # Development stand-in: three named metrics; a real model asks the user for the metric.
            geometry_args = _scripted_geometry(lower)
            async for c in self._say("I will compute that for the metric you named. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("geometry", geometry_args)])
        elif "matrix" in lower and latex:
            # Development stand-in: every capital letter is a 2x2 abstract matrix; the action comes from
            # the wording. "A and B commute" declares that pair. A real model asks for sizes first.
            bare = re.sub(r"\\[A-Za-z]+", "", latex)
            letters = sorted(set(re.findall(r"[A-Z]", bare)))
            mat_args: dict[str, Any] = {
                "latex": latex,
                "matrices": [{"name": n, "rows": 2} for n in letters],
                "action": "simplify",
            }
            var = next((v for v in "wtxs" if v in bare), "t")
            bounds = re.search(r"from\s+(-?[\w\\]+)\s+to\s+(-?[\w\\]+)", lower)
            if "evolution" in lower or "evolve" in lower:
                mat_args.update(action="evolve", variable="t")
                if (end := re.search(r"until\s+(-?[\d.]+)", lower)) is not None:
                    mat_args["upper"] = end.group(1)
            elif "integra" in lower:
                mat_args.update(action="integrate", variable=var)
                if bounds:
                    mat_args.update(lower=bounds.group(1), upper=bounds.group(2))
            elif "deriv" in lower or "differentiate" in lower:
                mat_args.update(action="differentiate", variable=var)
            if pair := re.search(r"\b([A-Z]) and ([A-Z]) commute", user):
                mat_args["commuting"] = [[pair.group(1), pair.group(2)]]
            if "time-dependent" in lower or "depends on" in lower:
                mat_args.setdefault("variable", "t")
                for decl in mat_args["matrices"]:
                    decl["depends_on"] = mat_args["variable"]
            async for c in self._say(
                "I will treat these as 2x2 matrices and run the matrix calculus. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("matrix_calculus", mat_args)])
        elif (
            "dirac" in lower
            or "heaviside" in lower
            or "step function" in lower
            or re.search(r"\\(?:delta|theta)\s*\(", user)
        ) and latex:
            # Development stand-in: x is the real variable; the action comes from the wording. A limit
            # convention is passed only if the user wrote one ("convention half").
            dist_args: dict[str, Any] = {
                "latex": latex,
                "assumptions": {"x": ["real"]},
                "variable": "x",
                "action": "simplify",
            }
            limits = re.search(r"from\s+(-?[\w\\]+)\s+to\s+(-?[\w\\]+)", lower)
            if "integra" in lower:
                dist_args.update(action="integrate", lower="-oo", upper="oo")
                if limits:
                    dist_args.update(lower=limits.group(1), upper=limits.group(2))
                if conv := re.search(r"convention (half|include|exclude)", lower):
                    dist_args["endpoint"] = conv.group(1)
            elif "deriv" in lower or "differentiate" in lower:
                dist_args["action"] = "differentiate"
            async for c in self._say("I will run the distribution calculus on that. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("distribution", dist_args)])
        elif "dimension" in lower and re.search(r"\w+\s*\[[^\]]+\]", user):
            # Development stand-in: quantities are written `name [unit]`, the unknown as `unknown name`.
            quantities = [
                {"name": n, "unit": u.strip()} for n, u in re.findall(r"(\w+)\s*\[([^\]]+)\]", user)
            ]
            found = re.search(r"unknown\s+(\w+)", lower)
            dim_args: dict[str, Any] = {"quantities": quantities}
            if found:
                dim_args["unknown"] = next(
                    (q["name"] for q in quantities if q["name"].lower() == found.group(1)), None
                )
            async for c in self._say("I will find the dimensionless groups and check the units. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("dimensional_analysis", dim_args)])
        elif "units" in lower and latex and re.search(r"\w+\s*\[[^\]]+\]", user):
            quantities = [
                {"name": n, "unit": u.strip()} for n, u in re.findall(r"(\w+)\s*\[([^\]]+)\]", user)
            ]
            unit_args: dict[str, Any] = {"equation": latex, "quantities": quantities}
            asked = re.findall(r"unknown\s+(\w+)", user)  # "unknown C_3": the unit to be found
            if asked:
                unit_args["unknown"] = asked
            async for c in self._say("I will check the dimensions of that equation. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("check_units", unit_args)])
        elif "numerically" in lower and latex:
            # Development stand-in: fixed numbers for a unit-mass oscillator, optionally swept in k.
            args: dict[str, Any] = {
                "lagrangian": latex,
                "coordinates": ["x"],
                "parameters": {"m": 1.0, "k": 4.0},
                "initial_positions": [1.0],
                "initial_velocities": [0.0],
                "t_end": 10.0,
            }
            if "sweep" in lower:
                args["parameters"] = {"m": 1.0}
                args["sweep"] = {"name": "k", "values": [1.0, 2.0, 4.0]}
            async for c in self._say(
                "I will integrate the equations of motion and verify the run. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("integrate_motion", args)])
        elif ("perturbation" in lower or "lindstedt" in lower or "period" in lower) and latex:
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            order = int(m.group(1)) if (m := re.search(r"order (\d+)", lower)) else 2
            small = m.group(1) if (m := re.search(r"small parameter (\w+)", user)) else None
            args3: dict[str, Any] = {
                "lagrangian": latex,
                "coordinates": names or ["x"],
                "order": order,
            }
            if small:
                args3["small_parameter"] = small
            if "compare" in lower:
                # Development stand-in: numbers are read from "name=value" pairs in the message, never invented.
                given = {
                    k: float(v)
                    for k, v in re.findall(
                        r"(\w+)\s*=\s*(-?\d+(?:\.\d+)?)", re.sub(r"\$[^$]*\$", "", user)
                    )
                }
                spec = {
                    "epsilon": given.pop("epsilon", 0.1),
                    "amplitude": given.pop("amplitude", None),
                    "t_end": given.pop("t_end", 20.0),
                    "parameters": given,
                }
                args3["compare"] = {k: v for k, v in spec.items() if v is not None}
            async for c in self._say(
                "I will solve it by perturbation theory and verify the result. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("perturbation_solve", args3)])
        elif ("equilibrium" in lower or "small oscillation" in lower) and latex:
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            order = int(m.group(1)) if (m := re.search(r"order (\d+)", lower)) else 3
            at = re.search(r"at (\w+)\s*=\s*([\w/*]+)", user)
            args2: dict[str, Any] = {
                "lagrangian": latex,
                "coordinates": names or ["x"],
                "order": order,
            }
            if at:
                args2["equilibrium"] = {at.group(1): at.group(2)}
            async for c in self._say(
                "I will expand the equations of motion about the equilibrium. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("expand_motion", args2)])
        elif ("hidden" in lower or "more conserved" in lower or "runge" in lower) and latex:
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            angle_names = [n for n in names if n in ("theta", "phi", "varphi", "psi")]
            async for c in self._say(
                "I will search a declared family for constants of motion beyond Noether's easy cases. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "search_invariants",
                        {
                            "lagrangian": latex,
                            "coordinates": names or ["x"],
                            "angles": angle_names,
                        },
                    )
                ]
            )
        elif ("conserved quantit" in lower or "find the conserved" in lower) and latex:
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            async for c in self._say(
                "I will search for the conserved quantities, expanding the families as needed. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "find_conserved_quantities",
                        # a stand-in on a loaded machine must not lose to the search's 30 s wall clock
                        {"lagrangian": latex, "coordinates": names or ["x"], "budget": "thorough"},
                    )
                ]
            )
        elif ("telescop" in lower or "differentiating under" in lower) and latex:
            # Development stand-in: the parameter is named in the prompt ("parameter a"), default a.
            named = re.search(r"parameter\s+([A-Za-z])\b", lower)
            tel_args: dict[str, Any] = {
                "latex": latex,
                "variable": "x",
                "parameter": named.group(1) if named else "a",
            }
            bounds = re.search(r"from\s+(-?[\w\\]+)\s+to\s+(-?[\w\\]+)", lower)
            if bounds:
                tel_args["lower"], tel_args["upper"] = bounds.group(1), bounds.group(2)
            if named:
                tel_args["assumptions"] = {named.group(1): ["positive"], "x": ["real"]}
            async for c in self._say("I will search for a telescoping relation and check it. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("creative_telescoping", tel_args)])
        elif (
            "variation" in lower or "euler-lagrange" in lower or "action functional" in lower
        ) and latex:
            # Development stand-in: x is the unknown function, other letters are parameters.
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?([A-Za-z])", latex))) or ["x"]
            async for c in self._say(
                "I will derive the first variation and check it numerically. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "variation", {"action": "first", "integrand": latex, "functions": names[:1]}
                    )
                ]
            )
        elif (
            "routh" in lower
            and latex
            and (removed := re.search(r"\bby (?:the )?(?:cyclic )?(?:coordinate )?([a-z]+)", lower))
        ):
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            async for c in self._say(
                "I will hold the momentum of the cyclic coordinate fixed and check the reduction. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "routh_reduce",
                        {
                            "lagrangian": latex,
                            "coordinates": names or ["x"],
                            "cyclic": [removed.group(1)],
                        },
                    )
                ]
            )
        elif "lagrangian" in lower and latex:
            names = list(dict.fromkeys(re.findall(r"\\dot\s*\{?\\?([A-Za-z]+)", latex)))
            async for c in self._say(
                "I will derive the equations of motion and look for symmetries. "
            ):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "analyze_lagrangian", {"lagrangian": latex, "coordinates": names or ["x"]}
                    )
                ]
            )
        elif ("differentiat" in lower or "derivative" in lower) and latex:
            order = 2 if "second" in lower else 1
            name = "y" if re.search(r"\bwith respect to y\b|\bin y\b", lower) else "x"
            async for c in self._say("I will differentiate it and check every step. "):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "differentiate",
                        {"latex": latex, "variables": [{"name": name, "order": order}]},
                    )
                ]
            )
        elif latex and _APPROXIMATION.search(lower):
            args = _approximation_args(lower, latex)
            async for c in self._say("I will find the approximation and check it independently. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("approximation", args)])
        elif ("series" in lower or "taylor" in lower or "expand" in lower) and latex:
            order = int(m.group(1)) if (m := re.search(r"order (\d+)", lower)) else 4
            about = m.group(1) if (m := re.search(r"about (-?\d+(?:/\d+)?)", lower)) else "0"
            async for c in self._say("I will expand it and verify the coefficients. "):
                yield c
            yield Chunk(
                tool_calls=[
                    ToolCall(
                        "series",
                        {"latex": latex, "variable": "x", "point": about, "order": order},
                    )
                ]
            )
        elif ("integra" in lower or "antiderivative" in lower) and latex:
            name = "y" if re.search(r"\bwith respect to y\b|\bin y\b|\bdy\b", lower) else "x"
            int_args: dict[str, Any] = {"latex": latex, "variable": name}
            bounds = re.search(r"from\s+(-?[\w\\]+)\s+to\s+(-?[\w\\]+)", lower)
            if bounds:
                int_args["lower"], int_args["upper"] = bounds.group(1), bounds.group(2)
            async for c in self._say(
                "I will integrate it and verify the value. "
                if bounds
                else "I will find an antiderivative and verify it. "
            ):
                yield c
            yield Chunk(tool_calls=[ToolCall("integrate", int_args)])
        elif "solve" in lower and latex:
            async for c in self._say("I will solve the equation and check the roots. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("solve_polynomial", {"equation": latex})])
        elif "solve" in lower:
            async for c in self._say(
                "Which equation should I solve? Write it with an equals sign, for example "
                "$x^3+x^2+x+1=0$. "
            ):
                yield c
        elif "identit" in lower or "split" in lower:
            args = {"latex": latex or "\\log(xy)"}
            if "positive" in lower or not latex:
                args["assumptions"] = {"x": ["positive"], "y": ["positive"]}
            async for c in self._say("I will check which handbook identities apply. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("find_identities", args)])
        elif "simplif" in lower or "factor" in lower or "expand" in lower or latex:
            goal = "factor" if "factor" in lower else "expand" if "expand" in lower else "simplify"
            async for c in self._say(f"I will {goal} that and verify each step. "):
                yield c
            args = {"latex": latex or "\\sin^2 x + \\cos^2 x"}
            if goal != "simplify":
                args["goal"] = goal
            yield Chunk(tool_calls=[ToolCall("simplify", args)])
        elif any(
            w in lower for w in ("gaussian", "formula", "integral", "series", "constant", "law")
        ):
            async for c in self._say("Let me search the handbook. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("search_handbook", {"query": user[:100]})])
        else:
            async for c in self._say(
                "What would you like to do with it: simplify an expression, look for applicable "
                "identities, or find a formula in the handbook? If it has symbols with properties "
                "(positive, real, integer), tell me which."
            ):
                yield c

    async def _ode(self, user: str, lower: str) -> AsyncIterator[Chunk]:
        """Development stand-in for differential equations. Every number is read from the message and
        nothing is invented: a request that lacks one is answered with a question, as a model should."""
        equations = [f.strip() for f in _DOLLAR.findall(user)]
        plain = re.sub(r"\$[^$]*\$", " ", user)
        conditions = [
            f"{name}({point}) = {value}"
            for name, point, value in re.findall(
                r"([A-Za-z]\w*'*)\(\s*(-?[\d.]+)\s*\)\s*=\s*(-?[\d.]+)", plain
            )
        ]
        found = re.search(r"independent (?:variable )?(?:is )?([A-Za-z]\w*)", plain, re.I)
        args: dict[str, Any] = {"equations": equations, "conditions": conditions}
        if found:
            args["independent"] = found.group(1)
        elif not any("dot" in e for e in equations):
            async for c in self._say("Which variable is independent (for example t or x)?"):
                yield c
            return
        if re.search(r"equilibri|stability|phase plane", lower):
            given = {
                k: float(v)
                for k, v in re.findall(r"(\w+)\s*=\s*(-?\d+(?:\.\d+)?)", plain)
                if k != "window"
            }
            args.update({"detail": "qualitative", "parameters": given})
            box = re.search(
                r"window\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", plain
            )
            if box:
                args["window"] = [float(x) for x in box.groups()]
            args.pop("conditions", None)
            async for c in self._say("I will find the equilibria and classify them locally. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_analyze", args)])
        elif "boundary" in lower and conditions:
            parameters = {
                k: float(v)
                for k, v in re.findall(r"(\w+)\s*=\s*(-?\d+(?:\.\d+)?)", plain)
                if k not in ("rtol", "atol")
            }
            args.update({"parameters": parameters, "kind": "bvp"})
            async for c in self._say("I will solve the boundary-value problem and check it. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_solve_numerical", args)])
        elif "series" in lower:
            order = int(m.group(1)) if (m := re.search(r"order (\d+)", lower)) else 6
            args.update({"method": "series", "order": order})
            async for c in self._say("I will build the series and check it. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_solve_symbolic", args)])
        elif "numerical" in lower:
            given = {
                k: float(v)
                for k, v in re.findall(r"(\w+)\s*=\s*(-?\d+(?:\.\d+)?)", plain)
                if not re.fullmatch(r"[A-Za-z]\w*'*\(.*", k)
            }
            end = given.pop("t_end", None)
            parameters = {k: v for k, v in given.items() if k not in ("rtol", "atol")}
            if end is None or not conditions:
                async for c in self._say(
                    "I need the initial values and the end of the interval (t_end), and a value for "
                    "every parameter. I will not choose them."
                ):
                    yield c
                return
            args.update({"parameters": parameters, "t_end": end})
            async for c in self._say("I will integrate it and check the result. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_solve_numerical", args)])
        elif "closed form" in lower or "exact" in lower or "symbolic" in lower:
            async for c in self._say("I will look for a closed form and verify it. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_solve_symbolic", args)])
        else:
            async for c in self._say("I will read the equation and see which methods apply. "):
                yield c
            yield Chunk(tool_calls=[ToolCall("ode_analyze", args)])

    async def _after_tool(self, messages: Sequence[dict[str, Any]]) -> AsyncIterator[Chunk]:
        tool = messages[-1].get("name", "")
        content = str(messages[-1]["content"])
        if tool == "simplify":
            result = re.search(r"result=\$([^$]*)\$", content)
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok" and result:
                text = (
                    f"**What I understood:** you want a simpler form.\n\n**Result:** $${result.group(1)}$$\n\n"
                    "Minerva verified it numerically and symbolically (details in the card). "
                    "Do you want me to look for the identities behind it?"
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "An identity matches, but its conditions are not provable from what you declared, "
                    "so nothing was applied. The card names the conditions: do they hold?"
                )
            elif status == "unchanged":
                text = (
                    "Nothing better was found, so the expression is returned unchanged. If some "
                    "symbols are known to be positive or real, tell me and I will try again."
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "creative_telescoping":
            found = re.search(r"status=(\w+)", content)
            reached = re.search(r"outcome=(\w+)", content)
            status = found.group(1) if found else "failed"
            outcome = reached.group(1) if reached else "none"
            if status == "ok" and outcome == "evaluated":
                text = (
                    "The card shows the operator, the proved certificate, the boundary terms, the "
                    "differential equation and the value derived from it. The value agrees with "
                    "numerical quadrature (evidence, not a proof)."
                )
            elif status == "ok":
                text = (
                    "Only part of the integral was established: the card shows what was proved and "
                    "what remains unresolved. The integral itself has not been evaluated."
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "variation":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card lists every integration by parts, the Euler-Lagrange equation and the "
                    "boundary terms. Minerva checked them against finite differences of the action "
                    "(numerical evidence, not a proof). Boundary conditions are yours to declare: "
                    "which derivatives are fixed at each end, and which are free?"
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "differentiate":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the derivative and each step. Minerva compared every step with "
                    "an independent numerical derivative at random points."
                )
            else:
                text = (
                    f"I could not differentiate that ({status}). The card says why; for example "
                    "|x| needs x declared real."
                )
        elif tool == "statistical_mechanics":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the partition function and the derived quantities. Each one was "
                    "compared with an independent enumeration of the levels, with the other state "
                    "variables held fixed as listed. Numerical agreement is evidence, not a proof."
                )
            elif "ASK THE USER" in content:
                text = (
                    "A convention is needed before I can go on: the card asks for it. It is your choice, "
                    "not mine."
                )
            else:
                text = f"I could not complete that ({status}). The card gives the reason."
        elif tool == "perturbation_solve":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the frequency shift, the period series and the solution. The truncated "
                    "solution was put into the unexpanded equation of motion and its residual falls at the "
                    "claimed order. It is local: it says nothing about large amplitudes. To compare with a "
                    "numerical run I need parameter values, the amplitude and an end time from you."
                )
            else:
                text = (
                    f"I could not solve that perturbatively ({status}). The card says why; this works "
                    "for one coordinate whose acceleration depends on the position only."
                )
        elif tool == "expand_motion":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the expansion about the equilibrium. Each expansion was checked "
                    "independently of SymPy's series. It is local: it says nothing about large motion."
                )
            else:
                text = (
                    f"I could not expand that ({status}). The card says why; the point must be an "
                    "equilibrium, and L must not depend explicitly on time."
                )
        elif tool == "approximation":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the approximation. It was checked by a method that does not use the one "
                    "that produced it; any error shown is measured on sampled points, not a bound."
                )
            else:
                text = (
                    f"I could not give a verified approximation ({status}). The card gives the reason or "
                    "the question I need you to answer."
                )
        elif tool == "series":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card shows the Taylor polynomial. Its coefficients were re-derived with an "
                    "independent contour-integral estimate and the remainder order was confirmed. "
                    "The measured errors are measurements, not guarantees."
                )
            else:
                text = (
                    f"I could not give a series ({status}). The card says why; a pole or branch point "
                    "at the expansion point has no Taylor series."
                )
        elif tool == "integrate":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok" and "value=$" in content:
                text = (
                    "The card shows the value. Minerva compared it with independent numerical "
                    "quadrature at sampled parameter values."
                )
            elif status == "ok":
                text = (
                    "The card shows an antiderivative. Minerva differentiated it numerically at "
                    "random points and compared it with your integrand."
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "The integral exists only under the conditions on the card, and nothing you "
                    "declared implies them. Do they hold?"
                )
            else:
                text = f"I could not integrate that ({status}). The card says why."
        elif tool == "find_identities":
            applicable = [ln for ln in content.splitlines() if ": applicable" in ln]
            blocked = [ln for ln in content.splitlines() if "conditions_not_satisfied" in ln]
            if applicable:
                ident = applicable[0].split(" ")[1]
                text = f"Found an applicable identity: `{ident}`. The card shows where it applies and the verified rewrite."
            elif blocked:
                text = (
                    "A matching identity exists, but its conditions are not provable from what you "
                    "declared, so I did not apply it. Are the variables positive?"
                )
            else:
                text = "No handbook identity applies to this expression."
        elif tool == "routh_reduce":
            text = (
                "The card shows the Routhian R for the remaining coordinates, the momentum held fixed as a "
                "symbol, the velocity of the removed coordinate and where the reduction holds."
            )
        elif tool == "analyze_lagrangian":
            text = (
                "The card lists the equations of motion, the accelerations, and the constants of motion "
                "that Minerva verified on those equations, and says which symmetries it did not search for."
            )
        elif tool == "find_conserved_quantities":
            text = (
                "The card lists every constant that was verified on the equations of motion, which are "
                "already known, how many are functionally independent, the exact relations among them and "
                "the families that were and were not searched. Nothing outside those families was searched."
            )
        elif tool == "search_invariants":
            text = (
                "The card lists the constants of motion that were verified on the equations of motion, "
                "the exact family that was searched, and what was already known. Nothing outside that "
                "family was searched."
            )
        elif tool == "dimensional_analysis":
            text = (
                "The card lists how each unit was read, the dimensionless groups (each checked), "
                "what the dimensions fix about the unknown, and, if its units cannot be built from "
                "the knowns, the dimension that is missing and which constants would supply it."
            )
        elif tool == "check_units":
            text = (
                "The card shows the dimension of each side and, if they differ, the missing factor."
            )
        elif tool == "matrix_calculus":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            result = re.search(r"result=\$([^$]*)\$", content)
            if status == "ok" and "numerical approximation" in content:
                text = (
                    "Minerva solved this numerically on the span you gave: it is a **numerical "
                    "approximation, not a closed form**, and the card lists the checks it passed."
                )
            elif status == "ok" and "evaluated=NO" in content:
                text = (
                    "Minerva verified an exact result, but it was **not evaluated** into entries: the card "
                    "shows the equation it satisfies or a representation (a block-matrix exponential "
                    "or an integral), not a matrix of values."
                )
            elif status == "ok" and result:
                text = (
                    f"**Result:** $${result.group(1)}$$\n\n"
                    "The card shows the method, the assumptions used and how it was verified."
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "A step needs a condition that is not established, so nothing was changed. "
                    "The card names it (for example that two matrices commute): does it hold?"
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "geometry":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card lists each quantity with the conventions used, where the coordinates break "
                    "down, and the checks it passed. Numerical agreement is evidence; a quantity is only "
                    "marked as proved when a symbolic test also succeeded."
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "vector_calculus":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            result = re.search(r"result=\$([^$]*)\$", content)
            if status == "ok" and result and "proof status: derived" in content:
                text = (
                    f"**Result:** $${result.group(1)}$$\n\n"
                    "This is an equality as distributions, not pointwise: the classical value is 0 away from "
                    "the source and the delta carries the flux. It is derived (not proved); the card lists the "
                    "classical and the distributional result, the derivation and the independent pairings."
                )
            elif status == "ok" and result:
                text = (
                    f"**Result:** $${result.group(1)}$$\n\n"
                    "It is numerically checked against an independent Cartesian evaluation (evidence, "
                    "not a proof); the card lists the conventions and where the coordinates break down."
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "The result needs mixed partial derivatives to commute, and no smoothness was "
                    "declared, so nothing is shown. Is the field twice continuously differentiable?"
                )
            else:
                text = f"I could not complete that ({status}). The card says why; tell me how to rephrase it."
        elif tool == "distribution":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            reason = re.search(r"reason=(\w+)", content)
            result = re.search(r"result=\$([^$]*)\$", content)
            if status == "ok" and result:
                kind = "as distributions" if "AS DISTRIBUTIONS" in content else "as a value"
                text = (
                    f"**Result ({kind}):** $${result.group(1)}$$\n\n"
                    "The card lists the handbook identity of each step, the conditions that were "
                    "established, and how many test-function pairings agreed."
                )
            elif reason and reason.group(1) == "notation_unconfirmed":
                text = (
                    "I am not sure that is a Dirac delta or a step function: outside this tool those "
                    "names are ordinary symbols. The card asks you; answer there and I will continue."
                )
            elif reason and reason.group(1) == "integration_domain_ambiguous":
                text = (
                    "A delta sits exactly on an integration limit, and its contribution depends on a "
                    "convention. Which do you want: half, include or exclude?"
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "A condition is not established from what was declared, so nothing was changed. "
                    "The card names it (for example that a scale factor is nonzero): does it hold?"
                )
            else:
                text = f"I could not complete that ({status}). The card gives the reason."
        elif tool == "plot":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok":
                text = (
                    "The card draws the curve from samples. A plot shows samples; it is not a proof, and "
                    "the gaps it marks are points the curve does not pass through."
                )
            else:
                text = f"I could not draw that ({status}). The card gives the reason; I will not choose a window or a number for you."
        elif tool == "multivariate_normal":
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok" and "HOLDS GIVEN" in content:
                text = (
                    "The card shows the result, which holds **given** the condition it lists (for example "
                    "that the covariance is positive definite): Minerva did not check that it is true."
                )
            elif status == "ok":
                text = (
                    "The card shows the mean, the covariance and the result. Minerva checked the printed "
                    "result by numerical quadrature: that is evidence, not a proof."
                )
            else:
                text = f"I could not complete that ({status}). The card gives the reason; no partial answer is shown."
        elif tool in ("statistical_model", "expectation", "sums"):
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status == "ok" and "HOLDS GIVEN" in content:
                text = (
                    "The card shows the derivation and its checks. The result holds **given** the "
                    "premises the card lists (for example the independence you stated): Minerva "
                    "did not check that they are true."
                )
            elif status == "ok":
                text = (
                    "The card shows each step and the checks it passed. Numerical and explicit-instance "
                    "agreement is evidence, not a proof for every case."
                )
            elif "independent" in content and "Ask the user" in content:
                text = "Are the observations independent and identically distributed?"
            else:
                text = f"I could not complete that ({status}). The card gives the reason; no partial answer is shown."
        elif tool == "integrate_motion":
            text = (
                "The card shows the verified trajectory, the drift of the constants of motion and the "
                "phase portrait. Runs that failed verification carry no data."
            )
        elif tool in ("substitute", "rewrite_part", "isolate_variable"):
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            reason = re.search(r"result=none \((\w+)", content)
            if tool == "substitute" and status == "ok" and "HOLDS GIVEN" in content:
                text = (
                    "The card shows each substitution. The result holds **given your relation**: "
                    "Minerva checked that the replacement reproduces the original expression, not that "
                    "your relation is true."
                )
            elif (
                tool == "substitute"
                and reason
                and reason.group(1) in ("order_dependent", "cyclic", "deadline")
            ):
                text = (
                    "Those relations give different results depending on the order (or rewrite each "
                    "other), so I will not choose. Should I apply them in the order listed, or all at once?"
                )
            elif tool == "isolate_variable" and status == "ok":
                text = (
                    "The card lists every solution with the conditions each one needs, the values the "
                    "equation excludes, and the parameter values where it degenerates. Each solution was "
                    "substituted back into your equation, and a separate check showed none was dropped."
                )
            elif tool == "isolate_variable" and status == "unsupported":
                text = (
                    "Minerva does not support that form (for example a periodic inverse, or a higher-degree "
                    "polynomial with symbolic coefficients), so I have no solution to give you."
                )
            elif status == "conditions_not_satisfied":
                text = (
                    "The identity matches that part, but its conditions are not provable from what you "
                    "declared, so nothing was applied. Do they hold?"
                )
            elif status == "ok":
                text = "The card shows the move and the whole expression after it, verified."
            else:
                text = f"I could not do that ({status}). The card says why; tell me how to rephrase it."
        elif tool in ("ode_analyze", "ode_solve_symbolic", "ode_solve_numerical"):
            found = re.search(r"status=(\w+)", content)
            status = found.group(1) if found else "failed"
            if status != "ok":
                text = (
                    f"Minerva could not do that ({status}), so I have no result to give you. The card says "
                    "why. That is not a statement that no solution exists."
                )
            elif tool == "ode_analyze":
                text = (
                    "The card shows how I read the equation, its structure and the methods Minerva can try, "
                    "in order. For a numerical solution I need every initial value, every parameter value and "
                    "the end of the interval from you; the card has a form for them."
                )
            elif tool == "ode_solve_symbolic":
                text = (
                    "The card shows the closed form. Minerva substituted it back into your equation at "
                    "sample points, with derivatives taken numerically, and checked the conditions separately."
                )
            else:
                text = (
                    "The card shows the trajectory on the interval you gave. It is a numerical approximation: "
                    "an independent integrator agreed, and refining the tolerance converged."
                )
        elif tool == "solve_polynomial":
            text = (
                "The card shows the factorisation, whether a formula in radicals exists, the verified roots "
                "and the handbook methods that apply."
            )
        elif tool in ("search_handbook", "get_entry"):
            text = "These are the closest handbook entries; the cards show each statement and how it was verified."
        else:
            text = "Done; see the card."
        async for c in self._say(text):
            yield c
