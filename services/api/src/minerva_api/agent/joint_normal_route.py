"""Read explicit numeric Normal/inverse-gamma declarations in a single posterior request."""

import re

_NUMBER = r"[+-]?(?:[0-9]{1,16}/[1-9][0-9]{0,15}|[0-9]{1,16}(?:\.[0-9]{1,16})?)"
_SEPARATOR = r"\s*[.;]\s*"
_MODEL = re.compile(
    r"(?:my observed data vector is\s+|my data (?:are|is)\s+)?x\s*=\s*\["
    rf"(?P<data>{_NUMBER}(?:\s*,\s*{_NUMBER}){{0,63}})\]"
    + _SEPARATOR
    + r"(?P<sampling>both draws are independent from|the observations are independent draws from|iid)\s+"
    + r"n\(\s*mu\s*,\s*v\s*\)"
    + _SEPARATOR
    + r"(?:use\s+)?v\s*~\s*inverse[- ]gamma\(\s*shape\s*=\s*"
    + rf"(?P<alpha>{_NUMBER})\s*,\s*scale\s*=\s*(?P<beta>{_NUMBER})\s*\)"
    + r"(?:\s+and\s+|\s*;\s*)mu\s*(?:given|\|)\s*v\s*~\s*n\(\s*"
    + rf"(?P<m>{_NUMBER})\s*,\s*v\s*/\s*(?P<kappa>{_NUMBER})\s*\)"
    + r"(?:,\s*with both parameters unknown)?"
    + _SEPARATOR
    + r"(?P<intent>.+)",
    re.IGNORECASE,
)
_INTENT_WORDS = frozenset(
    [
        "by",
        "completing",
        "the",
        "square",
        "derive",
        "compute",
        "find",
        "give",
        "obtain",
        "joint",
        "posterior",
        "update",
        "and",
        "normalized",
        "marginal",
        "densities",
        "distributions",
        "of",
        "for",
        "mu",
        "sigma",
        "including",
        "their",
        "domains",
        "support",
        "variance",
        "standard",
        "deviation",
        "mean",
        "v",
    ]
)


def joint_normal_arguments(text: str) -> dict[str, object] | None:
    if len(text) > 2400:
        return None
    match = _MODEL.fullmatch(" ".join(text.strip().split()))
    if match is None:
        return None
    data = [item.strip() for item in match["data"].split(",")]
    if match["sampling"].lower().startswith("both") and len(data) != 2:
        return None
    # Require the caller's variance convention and an explicit posterior intent.
    intent = match["intent"].lower().rstrip(".?!")
    variance_marker = r"sigma\s*=\s*sqrt\(\s*v\s*\)"
    if not re.search(variance_marker, intent):
        return None
    words = set(re.sub(variance_marker, "sigma", intent).replace(",", " ").split())
    if not words <= _INTENT_WORDS or not {"mu", "sigma"} <= words:
        return None
    if not words & {"derive", "compute", "find", "give", "obtain"} or not words & {
        "posterior",
        "marginal",
    }:
        return None
    return {
        "family": "normal",
        "action": "posterior",
        "parametrization": "variance",
        "estimate": ["mu", "v"],
        "sample_size": str(len(data)),
        "data": data,
        "iid": True,
        "prior": {
            "family": "normal_inverse_gamma",
            "parameters": {
                "m0": match["m"],
                "kappa0": match["kappa"],
                "alpha": match["alpha"],
                "beta": match["beta"],
            },
        },
    }
