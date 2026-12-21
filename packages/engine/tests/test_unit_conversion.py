"""Unit conversion: reference values written by hand from the definitions, refusals, wrong twins."""

from __future__ import annotations

import dataclasses

import pytest
import sympy as sp
from minerva_engine import Engine
from minerva_engine import unit_conversion as uc
from minerva_engine.dimensions import ParseError, read_unit
from minerva_engine.models import Status
from minerva_engine.pi_groups import check_units
from minerva_engine.testing import budget_limits
from minerva_engine.unit_conversion import ConvertUnitsInput, read

ENGINE = Engine(budget_limits())
LIMITS = budget_limits()


def run(**kw):
    return ENGINE.convert_units(ConvertUnitsInput.model_validate(kw))


def text(report):
    return " ".join([report.message] + [r.latex for r in report.rows] + report.conditions)


# Hand-written: (unit, value in coherent SI). Each is the definition, not read back from the code.
SI_REFERENCE = [
    ("g", sp.Rational(1, 1000)),
    ("cm", sp.Rational(1, 100)),
    ("eV", sp.Rational(1602176634, 10**28)),
    ("keV", sp.Rational(1602176634, 10**25)),
    ("MeV", sp.Rational(1602176634, 10**22)),
    ("GeV", sp.Rational(1602176634, 10**19)),
    ("erg", sp.Rational(1, 10**7)),
    ("dyn", sp.Rational(1, 10**5)),
    ("G", sp.Rational(1, 10**4)),
    ("angstrom", sp.Rational(1, 10**10)),
    ("fermi", sp.Rational(1, 10**15)),
    ("barn", sp.Rational(1, 10**28)),
    ("atm", 101325),
    ("bar", 100000),
    ("torr", sp.Rational(101325, 760)),
    ("cal", sp.Rational(4184, 1000)),
    ("min", 60),
    ("h", 3600),
    ("d", 86400),
    ("yr", 31557600),
    ("au", 149597870700),
    ("ly", 9460730472580800),
]


@pytest.mark.parametrize(("unit", "expected"), SI_REFERENCE)
def test_table_value_equals_hand_written_definition(unit, expected):
    assert sp.simplify(read(unit, "table").factor - expected) == 0
    assert sp.simplify(read(unit, "definition").factor - expected) == 0


def test_degree_parsec_and_statcoulomb():
    assert sp.simplify(read("deg", "table").factor - sp.pi / 180) == 0
    # 1 pc = 648000/pi au, hence 1 pc / 1 ly = 3.26156377716743...
    ratio = sp.N(read("pc", "table").factor / read("ly", "table").factor, 20)
    assert str(ratio).startswith("3.261563777167")
    # Gaussian statcoulomb: 1 statC = 1/(10 c) coulomb in the stated convention = 3.33564095198e-10 C
    assert str(sp.N(read("statC", "table").factor, 15)).startswith("3.33564095198")
    assert read("statC", "table").conventions == {"gaussian_cgs"}


def test_every_unit_two_routes_agree_at_sixty_digits():
    for name in uc.UNITS:
        a = read(name, "table")
        b = read(name, "definition")
        assert a.dim == b.dim, name
        assert (
            abs(sp.N(a.factor - b.factor, 60)) <= abs(sp.N(a.factor, 60)) * sp.Float(10) ** -55
        ), name


def test_gev_to_erg_is_exact():
    r = run(value="1", from_unit="GeV", to_unit="erg")
    assert r.status == Status.OK
    assert "0.001602176634" in r.message
    assert all(c.passed for c in r.checks if not isinstance(c, str))


def test_composite_units_and_prefixes():
    r = run(value="3", from_unit="g/cm^3", to_unit="kg/m^3")
    assert r.status == Status.OK and "3000" in r.message
    r = run(value="1", from_unit="kcal", to_unit="kJ")
    assert r.status == Status.OK and "4.184" in r.message
    r = run(value="1", from_unit="Mpc", to_unit="ly")
    assert r.status == Status.OK and "3261563.77716" in r.message


def test_light_year_exact():
    r = run(value="1", from_unit="ly", to_unit="m")
    assert r.status == Status.OK and "9460730472580800" in r.message


# ----------------------------------------------------------------------------------------- natural units


def test_natural_units_inverse_gev_to_metres():
    # hbar c = 197.3269804593... MeV fm, so 1 GeV^-1 = 0.1973269804593 fm = 1.973269804593e-16 m
    r = run(value="1", from_unit="GeV^-1", to_unit="m", natural_constants=["hbar", "c"])
    assert r.status == Status.OK
    assert "1.9732698045930" in r.message
    r = run(value="1", from_unit="m", to_unit="GeV^-1", natural_constants=["hbar", "c"])
    assert r.status == Status.OK and "5067730" in r.message  # 1 m = 5.0677307e15 GeV^-1


def test_natural_units_temperature_and_mass():
    # With k_B = 1, 1 eV = 11604.518... K
    r = run(value="1", from_unit="eV", to_unit="K", natural_constants=["hbar", "c", "k_B"])
    assert r.status == Status.OK and "11604.518121" in r.message
    # With c = 1, 1 GeV = 1.78266192e-27 kg
    r = run(value="1", from_unit="GeV", to_unit="kg", natural_constants=["c"])
    assert r.status == Status.OK and "1.7826619" in r.message


def test_unlike_dimensions_need_a_stated_convention():
    r = run(value="1", from_unit="m", to_unit="s")
    assert r.status == Status.UNSUPPORTED and "convention" in r.message
    # not enough constants to bridge the dimensions
    r = run(value="1", from_unit="GeV", to_unit="m", natural_constants=["c"])
    assert r.status == Status.UNSUPPORTED


def test_electromagnetic_convention_is_not_defaulted():
    r = run(value="1", from_unit="statC", to_unit="C")
    assert r.status == Status.OK  # a like-dimension conversion states its Gaussian convention
    assert "Gaussian" in text(r)
    both = run(
        value="1",
        from_unit="C",
        to_unit="GeV^0",
        natural_constants=["hbar", "c", "gaussian", "heaviside_lorentz"],
    )
    assert both.status != Status.OK


# --------------------------------------------------------------------------------------------- refusals


def test_temperature_needs_absolute_or_difference():
    r = run(value="20", from_unit="degC", to_unit="K")
    assert r.status == Status.UNSUPPORTED and "absolute" in r.message
    absolute = run(value="20", from_unit="degC", to_unit="K", temperature_kind="absolute")
    assert absolute.status == Status.OK and "293.15" in absolute.message
    diff = run(value="20", from_unit="degC", to_unit="K", temperature_kind="difference")
    assert diff.status == Status.OK and "20 K" in diff.message
    f = run(value="212", from_unit="degF", to_unit="degC", temperature_kind="absolute")
    assert f.status == Status.OK and "100 degC" in f.message


def test_unknown_unit_lists_close_names():
    r = run(value="1", from_unit="gauus", to_unit="T")
    assert r.status == Status.UNSUPPORTED
    assert "gauss" in r.message.lower() or "G" in r.message
    assert "not in the table" in r.message


def test_bad_value_and_empty_unit_refused():
    assert run(value="one", from_unit="m", to_unit="cm").status != Status.OK
    assert run(value="1", from_unit="m +", to_unit="cm").status != Status.OK


# --------------------------------------------------------------------------------------------- wrong twins


def test_wrong_table_factor_is_not_shown(monkeypatch):
    wrong = dataclasses.replace(uc.UNITS["erg"], factor=sp.Rational(1, 10**6))
    monkeypatch.setitem(uc.UNITS, "erg", wrong)
    r = uc.convert_units(ConvertUnitsInput(value="1", from_unit="GeV", to_unit="erg"))
    assert r.status == Status.NOT_VERIFIED and not r.rows


def test_wrong_dimension_in_table_is_not_shown(monkeypatch):
    wrong = dataclasses.replace(uc.UNITS["erg"], si="N")
    monkeypatch.setitem(uc.UNITS, "erg", wrong)
    r = uc.convert_units(ConvertUnitsInput(value="1", from_unit="GeV", to_unit="erg"))
    assert r.status != Status.OK and not r.rows


# ------------------------------------------------------------------------------------ check_units reads them


def test_check_units_accepts_table_units_but_dimensional_analysis_stays_coherent_si():
    from minerva_engine.pi_groups import QuantitySpec

    report = check_units(
        "E = p c",
        [
            QuantitySpec(name="E", unit="GeV"),
            QuantitySpec(name="p", unit="MeV s/cm"),
            QuantitySpec(name="c", unit="m/s"),
        ],
        LIMITS,
    )
    assert report.status == Status.OK and report.consistent is True
    bad = check_units(
        "E = p",
        [QuantitySpec(name="E", unit="GeV"), QuantitySpec(name="p", unit="cm")],
        LIMITS,
    )
    assert bad.consistent is False
    with pytest.raises(ParseError):
        read_unit("cm")


@pytest.mark.parametrize(
    "source,target,kind",
    [("degC", "m", "absolute"), ("degF", "s", "difference"), ("kg", "degF", "absolute")],
)
def test_temperature_requires_temperature_on_both_ends(source, target, kind):
    result = run(value="2", from_unit=source, to_unit=target, temperature_kind=kind)
    assert result.status == Status.UNSUPPORTED and not result.rows


def test_affine_round_trip_checks_the_actual_destination_scale(monkeypatch):
    request = ConvertUnitsInput(
        value="2", from_unit="degC", to_unit="mK", temperature_kind="absolute"
    )
    assert "275150 mK" in uc.convert_units(request).message
    monkeypatch.setitem(
        uc.UNITS, "degF_diff", dataclasses.replace(uc.UNITS["degF_diff"], factor=sp.Integer(1))
    )
    result = uc.convert_units(
        request.model_copy(update={"to_unit": "degF_diff", "temperature_kind": "difference"})
    )
    assert result.status == Status.NOT_VERIFIED and not result.rows


@pytest.mark.parametrize("value", ["1,5", "1,,2", "1,000", "1/2,5"])
def test_ambiguous_decimal_is_not_silently_rescaled(value):
    result = run(value=value, from_unit="m", to_unit="cm")
    assert result.status == Status.UNSUPPORTED and not result.rows
    assert "decimal point" in result.message


@pytest.mark.parametrize(("unit", "uncertainty"), [("F/m", "1.6e-10"), ("(F/m)^2", "3.2e-10")])
def test_measured_constant_is_not_exact(unit, uncertainty):
    result = run(value="1", from_unit=unit, to_unit="1", natural_constants=["heaviside_lorentz"])
    assert result.status == Status.OK and "exact" not in text(result)
    assert "≈" in result.message and uncertainty in text(result)
    assert all(r"\approx" in row.latex for row in result.rows)
    assert result.rows[0].condition == "measured constant"


def test_rounded_decimal_does_not_inherit_exact_fraction_label():
    result = run(value="1/3", from_unit="m", to_unit="cm")
    assert result.status == Status.OK
    assert "≈" in result.message and "exact" not in result.message
    assert r"\frac{100}{3}" in result.rows[0].latex


# --------------------------------------------------------------------- unit names in words and readable numbers


@pytest.mark.parametrize(
    ("value", "source", "target", "expected"),
    [
        ("3", "hours", "minutes", "180 minutes"),
        ("5", "kilometers", "meters", "5000 meters"),
        ("5", "Kilometres", "m", "5000 m"),
        ("2", "days", "seconds", "172800 seconds"),
        ("4", "millijoules", "J", "0.004 J"),
        ("1", "megaelectronvolt", "eV", "1000000 eV"),
    ],
)
def test_units_written_in_words(value, source, target, expected):
    result = run(value=value, from_unit=source, to_unit=target)
    assert result.status == Status.OK and expected in result.message


@pytest.mark.parametrize("unit", ["kilohours", "decades", "mev", "gas", "M", "miles"])
def test_a_word_or_symbol_outside_the_table_is_still_refused(unit):
    result = run(value="1", from_unit=unit, to_unit="s")
    assert result.status == Status.UNSUPPORTED and not result.rows


def test_same_unit_reads_names_not_magnitudes():
    assert uc.same_unit("h", "hours") and uc.same_unit("°C", "degC") and uc.same_unit("K", "kelvin")
    for a, b in [("meV", "MeV"), ("m", "km"), ("m", "min"), ("degC", "K"), ("degC", "degF")]:
        assert not uc.same_unit(a, b), (a, b)
    assert not uc.same_unit("miles", "miles")  # nothing is known about it


@pytest.mark.parametrize(
    ("value", "source", "target", "shown"),
    [
        ("938.272", "MeV", "J", r"= 1.503277474736448\times 10^{-10}\ "),
        ("1", "GeV", "erg", r"= 0.001602176634\ "),
        ("1", "J", "eV", r"\approx 6.2415090744607626078\times 10^{18}\ "),
        ("1", "pc", "ly", r"\approx 3.2615637771674335621\ "),
        ("0", "m", "cm", r"= 0\ "),
    ],
)
def test_result_is_a_readable_number(value, source, target, shown):
    result = run(value=value, from_unit=source, to_unit=target)
    assert shown in result.rows[0].latex
    assert (result.rows[0].condition == "exact") == (r"\approx" not in shown)


def test_scientific_notation_has_no_trailing_zeros():
    message = run(value="938.272", from_unit="MeV", to_unit="J").message
    assert message == "938.272 MeV = 1.503277474736448e-10 J (exact)"


def test_temperature_reading_is_named():
    for unit in ("degC", "°C", "Celsius"):
        result = run(value="25", from_unit=unit, to_unit="K", temperature_kind="absolute")
        assert "298.15 K (exact), read as an absolute temperature." in result.message
    assert run(value="25", from_unit="Celsius", to_unit="K").status == Status.UNSUPPORTED
