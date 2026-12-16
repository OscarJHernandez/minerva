"""Read one complete SI law request from the researcher. No model-selected signs or premises."""

import re

from minerva_engine.vector.models import IntegralLawProblem

# Geometry, units and orientation are part of the user's statement.
_FORMS = {
    "gauss": (
        "isolated_vacuum_point",
        "isolated static vacuum point charge",
        "Q",
        "C",
        "outward",
        "inward",
    ),
    "ampere": (
        "infinite_vacuum_wire",
        "isolated infinite steady vacuum wire along +z",
        "I",
        "A",
        "ccw",
        "cw",
    ),
    "faraday": (
        "fixed_uniform_disk",
        "fixed circular loop in uniform axial field along +z",
        "dBz/dt",
        "T/s",
        "ccw",
        "cw",
    ),
    "gauss_d": (
        "regular_interface",
        "regular interface with bounded fields and bulk charge",
        "sigma_free",
        "C/m2",
        "1 to 2",
        "2 to 1",
    ),
}
LAW_GUIDE = (
    "Use exactly one SI request. CCW and CW are seen from +z. The source keeps its sign when reversing orientation. Replace placeholders with decimal numbers.\n"
    + "\n".join(
        f"{key} SI: {geometry}, {name}=<signed value> {unit}, "
        + ("r=<radius> m, " if key != "gauss_d" else "")
        + f"{positive} or {negative}"
        for key, (_, geometry, name, unit, positive, negative) in _FORMS.items()
    )
)


def read_law(text: str) -> IntegralLawProblem | None:
    for key, (geometry, words, name, unit, positive, negative) in _FORMS.items():
        prefix = f"{key} SI: {words}, {name}="
        if not text.strip().startswith(prefix):
            continue
        pattern = (
            re.escape(prefix) + r"([+-]?[0-9]{1,12}(?:[.][0-9]{1,12})?) " + re.escape(unit) + ", "
        )
        if key != "gauss_d":
            pattern += r"r=([0-9]{1,12}(?:[.][0-9]{1,12})?) m, "
        match = re.fullmatch(pattern + f"({positive}|{negative})[.]?", text.strip())
        if not match:
            return None
        return IntegralLawProblem.model_validate(
            dict(
                kind="integral_law",
                law=key,
                geometry=geometry,
                source_si=match[1],
                radius_m=match[2] if key != "gauss_d" else None,
                orientation="positive" if match.groups()[-1] == positive else "negative",
            )
        )
    return None
