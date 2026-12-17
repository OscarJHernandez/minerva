"""Fully specified static pion exchange requests and summaries of their checked cards."""

from __future__ import annotations

import re

from .events import Card

_EXCHANGE = re.compile(
    r"(?:please )?(?:derive|calculate|compute|give|show)(?: me)? (?:the )?"
    r"(?:(lo|nlo|nnlo) )?(?:static )?"
    r"(?:(one|two|1|2)[ -]pion[ -]exchange|([ot]pe))"
    r"(?: (?:nn |nucleon-nucleon )?(potential|terms?|force))?"
    r"(?: from (?:the )?(?:chiral |heavy-baryon chiral )lagrangian)?"
    r"(?: at (lo|nlo|nnlo))?"
    r"(?: in (?:both )?(momentum(?: space)? and (?:position|coordinate)|momentum|coordinate|position)[ -]space)?"
    r"(?: at (lo|nlo|nnlo))?[.?!]?"
)


def pion_arguments(text: str) -> dict[str, object] | None:
    if len(text) > 300:
        return None
    match = _EXCHANGE.fullmatch(" ".join(text.lower().split()))
    if match is None:
        return None
    first, number, short, quantity, middle, space, last = match.groups()
    if short and not re.search(r"\b(?:nn|nucleon-nucleon|chiral)\b", text.lower()):
        return None  # OPE can also denote an operator product expansion.
    orders = [o.upper() for o in (first, middle, last) if o]
    if len(orders) > 1:
        return None
    position = bool(space and space != "momentum")
    if number in {"one", "1"} or short == "ope":
        if orders and orders != ["LO"]:
            return None
        if quantity == "force" and space == "momentum":
            return None
        args: dict[str, object] = {"action": "one_pion_exchange"}
        position = position or quantity == "force"
    else:
        if (
            "lagrangian" in text.lower()
            or not orders
            or orders[0] not in {"NLO", "NNLO"}
            or quantity == "force"
        ):
            return None
        args = {"action": "two_pion_exchange", "order": orders[0]}
    if position:
        args["coordinate_space"] = True
    return args


def pion_close(card: Card, text: str) -> str:
    args = pion_arguments(text)
    if not args or card.tool != "nuclear_forces" or card.data.get("status") != "ok":
        return ""
    checks = card.data.get("checks", [])
    if not checks or not all(isinstance(c, dict) and c.get("passed") is True for c in checks):
        return ""
    labels = {r["label"] for r in card.data.get("rows", []) if r.get("latex")}
    position = args.get("coordinate_space")
    if args["action"] == "one_pion_exchange":
        if "one-pion exchange, momentum space" not in labels:
            return ""
        if position and "one-pion exchange, coordinate space" not in labels:
            return ""
        return (
            "The linear pion coupling gives a spin-momentum vertex at each nucleon. "
            "The momenta at the two vertices are opposite, giving the minus sign in the static potential. "
            "The card checks the spin and isospin components against the derived vertices."
            + (
                " In position space the two momentum factors become derivatives of the Yukawa kernel. "
                "Its trace supplies the contact term. Away from the origin the force includes both radial and angular derivatives."
                if position
                else ""
            )
        )
    order = args["order"]
    terms = ("W_C", "V_S", "V_T") if order == "NLO" else ("V_C", "W_S", "W_T")
    if not all(f"{order} two-pion exchange, {t}" in labels for t in terms):
        return ""
    if position and sum(label.startswith("coordinate space,") for label in labels) != 3:
        return ""
    return (
        f"The card gives the static {order} contribution alone. "
        "It checks the nonpolynomial terms against the irreducible loop integrals after three derivatives in squared momentum transfer. "
        "This leaves contact terms undetermined."
        + (
            " The spectral integrals give the central, spin-spin and tensor coefficients at positive separation."
            if position
            else ""
        )
    )
