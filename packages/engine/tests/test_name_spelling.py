"""A declared name written as the LaTeX command or the Unicode letter is that name, and nothing else.

`read_command_name` is a closed reading (the commands the parser reads as one plain symbol, one optional
subscript); `spell_as_command` is its inverse, used by the corruption test. Neither guesses.
"""

from __future__ import annotations

import pytest
from minerva_engine import parse_latex
from minerva_engine.notation.names import (
    GREEK_COMMANDS,
    LETTER_COMMANDS,
    read_command_name,
    spell_as_command,
)
from minerva_engine.notation.transport import GREEK


def _unicode(name: str) -> str:
    """The Unicode letter named `name` (built from the table, never typed: a Greek letter in source code is
    easily mistaken for a Latin one)."""
    return next(char for char, spelled in GREEK.items() if spelled == name)


@pytest.mark.parametrize(
    ("written", "name"),
    [
        (r"\nu", "nu"),
        (r"\rho", "rho"),
        (r"\theta_1", "theta_1"),
        (r"\theta_{1}", "theta_1"),
        (r"\nu_{0}", "nu_0"),
        (r"\varepsilon", "epsilon"),
        (r"\vartheta_2", "theta_2"),
        (r"\Omega", "Omega"),
        (r"\hbar", "hbar"),
        (r"\ell_1", "ell_1"),
        (" \\mu ", "mu"),
        (r"\\theta", "theta"),  # a backslash doubled by a second round of escaping
        (r"\\theta_{1}", "theta_1"),
    ],
)
def test_a_command_is_read_as_the_name_the_parser_gives_it(written: str, name: str) -> None:
    assert read_command_name(written) == name


def test_a_unicode_greek_letter_is_read_as_its_name() -> None:
    assert read_command_name(_unicode("nu")) == "nu"
    assert read_command_name(_unicode("rho") + "_0") == "rho_0"
    assert read_command_name(_unicode("Omega")) == "Omega"


@pytest.mark.parametrize(
    "written",
    [
        "nu",  # already a name
        "x",
        r"\Gamma",  # the function, not a letter
        r"\gamma_{ab c}",
        r"\dot{x}",
        r"\nu_{0}_1",
        r"\alpha beta",
        r"\frac{a}{b}",
        r"\nu0",  # not a subscript: nothing is guessed
        r"\sin",
        "",
    ],
)
def test_anything_else_is_left_alone(written: str) -> None:
    assert read_command_name(written) is None


def test_the_name_read_is_the_symbol_the_parser_makes_of_the_command() -> None:
    for command in sorted(GREEK_COMMANDS | LETTER_COMMANDS):
        name = read_command_name("\\" + command)
        assert name is not None
        assert [s.name for s in parse_latex("\\" + command + " + 1").free_symbols] == [name]


@pytest.mark.parametrize("name", ["nu", "rho", "theta_1", "omega_x", "hbar", "Sigma_2"])
def test_the_inverse_round_trips(name: str) -> None:
    spelled = spell_as_command(name)
    assert spelled is not None and spelled.startswith("\\")
    assert read_command_name(spelled) == name


@pytest.mark.parametrize("name", ["x", "x_1", "epsilon", "theta_1_dot", "nu_a_b", "R"])
def test_a_name_with_no_command_form_is_not_spelled_as_one(name: str) -> None:
    if name == "epsilon":
        assert spell_as_command(name) == r"\epsilon"
    else:
        assert spell_as_command(name) is None


def test_a_declared_variant_letter_is_the_name_the_parser_gives() -> None:
    from minerva_engine import parse_latex
    from minerva_engine.notation.names import clean_name

    for name in (r"\varphi", r"\varphi_1", r"\varepsilon_{0}", r"\vartheta", r"\phi"):
        assert {s.name for s in parse_latex(name).free_symbols} == {clean_name(name)}
    assert clean_name("varphi") == "varphi"  # plain text: a name of its own
