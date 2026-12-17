"""Presentation aliases for comparing claims. Never used to parse tool input."""

import re

from .transport import GREEK

_SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SYMBOLS = {**GREEK, "⊕": "oplus", "⊗": "otimes", "·": "cdot"}
_UNICODE = re.compile("[" + "".join(_SYMBOLS) + "]")


def claim_aliases(text: str) -> str:
    text = re.sub("[₀-₉]+", lambda m: "_{" + m[0].translate(_SUBSCRIPT) + "}", text)
    text = re.sub(r"(?<![0-9])([0-9]+)\u0304", r"\\bar{\1}", text)
    return _UNICODE.sub(lambda m: "\\" + _SYMBOLS[m[0]] + " ", text)


def lie_display(text: str) -> str:
    """Only numeric representation labels, preserving conjugation and multiplicities."""
    if not (r"\otimes" in text or re.match(r"\s*(?:C_(?:2|\{2\})|T)\s*\(", text)):
        return text
    # Retain the product sign between multiplicity and representation before removing boldface.
    text = re.sub(r"(\d)\s*(?:\\,)?\s*(?=\\mathbf\{\d+\})", r"\1\\cdot ", text)
    text = re.sub(r"\\mathbf\{([0-9]+)\}", r"\1", text)
    return re.sub(
        r"\\(?:overline|bar)\s*(?:\{([0-9]+)\}|([0-9])(?![0-9]))",
        lambda m: r"\bar{" + (m[1] or m[2]) + "}",
        text,
    )
