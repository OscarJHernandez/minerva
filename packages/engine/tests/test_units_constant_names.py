"""A quantity named `eps0` gives its unit to the `\\varepsilon_0` of the equation, only when nothing else could."""

from minerva_engine import Status
from minerva_engine.models import Limits
from minerva_engine.pi_groups import QuantitySpec, check_units

COULOMB = r"F = \frac{q_1 q_2}{4 \pi \varepsilon_0 r^2}"
KNOWN = [("F", "N"), ("q_1", "C"), ("q_2", "C"), ("r", "m")]


def run(*extra: tuple[str, str]):  # type: ignore[no-untyped-def]
    specs = [QuantitySpec(name=n, unit=u) for n, u in [*KNOWN, *extra]]
    return check_units(COULOMB, specs, Limits())


def test_eps0_is_the_epsilon_0_of_the_equation_and_the_units_are_still_checked() -> None:
    right = run(("eps0", "F/m"))
    assert right.status is Status.OK and right.consistent is True, right.message
    assert any("eps0 was read as the epsilon_0" in note for note in right.notes)
    wrong = run(("eps0", "H/m"))
    assert wrong.status is Status.OK and wrong.consistent is False


def test_two_candidate_names_are_not_chosen_between() -> None:
    both = run(("eps0", "F/m"), ("epsilon0", "H/m"))
    assert both.status is Status.PARSE_ERROR and "epsilon_0" in both.message
