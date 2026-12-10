"""Independent oscillator normalization, causal support and covariant-gauge checks."""

import pytest
from minerva_engine.free_field_kernel import op_free_field_kernel


def call(observable="retarded", **fields):
    args = dict(field="scalar", mass="2", momentum=["0", "0", "0"], observable=observable)
    return op_free_field_kernel({"input": args | fields})


@pytest.mark.parametrize(
    ("observable", "before", "after", "source"),
    [
        ("retarded", "0", r"\frac{\sin{\left(2 t \right)}}{2}", "1"),
        ("advanced", r"- \frac{\sin{\left(2 t \right)}}{2}", "0", "1"),
        ("time_ordered", r"\frac{e^{2 i t}}{4}", r"\frac{e^{- 2 i t}}{4}", "- i"),
        ("wightman", r"\frac{e^{- 2 i t}}{4}", r"\frac{e^{- 2 i t}}{4}", "0"),
        (
            "anticommutator",
            r"\frac{\cos{\left(2 t \right)}}{2}",
            r"\frac{\cos{\left(2 t \right)}}{2}",
            "0",
        ),
        (
            "commutator",
            r"- \frac{i \sin{\left(2 t \right)}}{2}",
            r"- \frac{i \sin{\left(2 t \right)}}{2}",
            "0",
        ),
    ],
)
def test_mixed_kernel_jump_and_ordering(observable, before, after, source):
    out = call(observable)
    assert out["status"] == "ok"
    expected = ["2", before, after, source]
    if observable == "time_ordered":
        expected.append(r"\frac{e^{- 2 i \left|{t}\right|}}{4}")
    assert [r["latex"] for r in out["rows"]] == expected


def test_massless_frequency_and_photon_metric():
    out = call(
        "commutator", field="photon", mass="0", gauge_parameter="1", momentum=["3", "4", "0"]
    )
    assert out["status"] == "ok"
    assert out["rows"][0]["latex"] == "5"
    assert out["rows"][-1]["latex"].count("-1") == 1


def test_feynman_gauge_photon_commutator_relative_to_matched_scalar():
    out = call(
        "commutator",
        field="photon",
        mass="0",
        momentum=None,
        gauge_parameter="1",
        representation="relative_to_scalar",
    )
    assert out["status"] == "ok"
    assert len(out["rows"]) == 1
    assert out["rows"][0]["latex"] == (r"[A^{\mu}(x),A^{\nu}(y)] = -\eta^{\mu\nu}[\phi(x),\phi(y)]")
    assert any("inverse of the Feynman-gauge kinetic tensor" in check for check in out["checks"])
    assert any("upper-index potentials" in condition for condition in out["conditions"])
    assert any("matched normalization" in condition for condition in out["conditions"])


@pytest.mark.parametrize(
    "fields",
    [
        {"field": "scalar"},
        {"observable": "retarded"},
        {"mass": "1"},
        {"gauge_parameter": "2"},
        {"gauge_parameter": None},
        {"momentum": ["0", "0", "0"]},
        {"parameters": {"m": "real"}},
    ],
)
def test_relative_to_scalar_refuses_ambiguous_or_conflicting_arguments(fields):
    arguments = dict(
        field="photon",
        observable="commutator",
        mass="0",
        momentum=None,
        gauge_parameter="1",
        representation="relative_to_scalar",
    )
    arguments.update(fields)
    out = op_free_field_kernel({"input": arguments})
    assert out["status"] == "unsupported"
    assert out["rows"] == []


def test_relative_commutator_runs_in_engine_sandbox(engine):
    from minerva_engine.free_field_kernel import FreeFieldKernelInput

    report = engine.free_field_kernel(
        FreeFieldKernelInput(
            field="photon",
            observable="commutator",
            mass="0",
            gauge_parameter="1",
            representation="relative_to_scalar",
        )
    )
    assert report.status.value == "ok"
    assert len(report.rows) == 1
    assert "-\\eta^{\\mu\\nu}" in report.rows[0].latex


def test_covariant_gauge_longitudinal_direction_and_inverse():
    out = call(
        "covariant_inverse", field="photon", mass="0", gauge_parameter="2", momentum=["1", "0", "0"]
    )
    assert out["status"] == "ok"
    assert out["rows"][0]["latex"] == r"p_{0}^{2} - 1"
    assert "field-strength" in out["checks"][2]


@pytest.mark.parametrize(
    "fields",
    [
        dict(mass="-1"),
        dict(mass="0"),
        dict(field="photon", mass="0"),
        dict(field="photon", mass="0", gauge_parameter="2", momentum=["0", "1", "0"]),
        dict(gauge_parameter="1"),
        dict(mass="m", parameters={"m": "real"}),
        dict(mass="3**999999"),
        dict(momentum=["i", "0", "1"]),
        dict(mass="1/0"),
        dict(mass="p_0", parameters={"p_0": "positive"}),
    ],
)
def test_unsupported_conventions_or_unreadable_input(fields):
    result = call(**fields)
    assert result["status"] in {"unsupported", "parse_error"}
    assert result["rows"] == []


def test_symbolic_mass_and_momentum_use_declared_domain():
    out = call(
        "wightman", mass="m", momentum=["k", "0", "0"], parameters={"m": "positive", "k": "real"}
    )
    assert out["status"] == "ok"
    assert out["rows"][0]["latex"] == r"\sqrt{k^{2} + m^{2}}"


def test_wrong_homogeneous_normalization_cannot_pass_wave_equation_alone(monkeypatch):
    from minerva_engine import free_field_kernel as kernels

    original = kernels._energy_poles

    def wrong_normalization(observable, frequency):
        before, after, source = original(observable, frequency)
        return 2 * before, 2 * after, source

    monkeypatch.setattr(kernels, "_energy_poles", wrong_normalization)
    result = call("anticommutator")
    assert result["status"] == "not_verified"
    assert result["rows"] == []


def test_massless_position_fourier_integral_and_abel_prescription():
    out = call("anticommutator", mass="0", momentum=None, representation="position_integral")
    assert out["status"] == "ok"
    assert sum("Fourier integral" in row["label"] for row in out["rows"]) == 2
    assert "PV" in out["rows"][-1]["latex"]
    assert out["rows"][3]["latex"] == "0"


def test_reject_fixed_momentum_for_position_integral():
    assert call(representation="position_integral")["status"] == "unsupported"
