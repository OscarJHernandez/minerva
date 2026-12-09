"""Finite real bosonic mode calculations against exact small-system identities."""

import minerva_engine.field_quantization as field_quantization
import pytest
from minerva_engine.field_quantization import op_field_quantization


def calculate(**fields: object) -> dict[str, object]:
    return op_field_quantization(fields)


def row(result: dict[str, object], label: str) -> str:
    rows = result["rows"]
    assert isinstance(rows, list)
    return next(item["latex"] for item in rows if item["label"] == label)


def checks_pass(result: dict[str, object]) -> None:
    checks = result["checks"]
    assert isinstance(checks, list)
    assert all(item["passed"] for item in checks if isinstance(item, dict))


def test_one_mode_canonical_kernel_time_branches_and_jump():
    result = calculate(
        system="oscillator",
        action="all",
        coordinates=["q"],
        mass_matrix=[["2"]],
        stiffness_matrix=[["8"]],
    )
    assert result["status"] == "ok"
    assert (
        row(result, "Canonical momentum p = M qdot")
        == r"\left[\begin{matrix}2 \dot{q}\end{matrix}\right]"
    )
    assert row(result, "Hamiltonian") == r"\frac{p_{0}^{2}}{4} + 4 q^{2}"
    assert r"a_{0}^\dagger a_{0}+\frac12" in row(
        result, "Normal-mode Hamiltonian in ladder operators"
    )
    assert row(result, "Euclidean inverse kernel (hbar-free)") == (
        r"\left[\begin{matrix}\frac{1}{2 \left(\omega_{E}^{2} + 4\right)}\end{matrix}\right]"
    )
    assert row(result, "Decaying time kernel") == (
        r"\left[\begin{matrix}\frac{\mathrm{e}^{- 2 \left|{\tau}\right|}}{8}\end{matrix}\right]"
    )
    assert (
        row(result, "Equal-time derivative jump")
        == r"\left[\begin{matrix}- \frac{1}{2}\end{matrix}\right]"
    )
    assert row(result, "Right derivative at coincidence (tau = 0+)") == (
        r"\left[\begin{matrix}- \frac{1}{4}\end{matrix}\right]"
    )
    assert row(result, "Left derivative at coincidence (tau = 0-)") == (
        r"\left[\begin{matrix}\frac{1}{4}\end{matrix}\right]"
    )
    checks_pass(result)


def test_coupled_modes_use_generalized_normal_modes_and_inverse():
    result = calculate(
        system="oscillator",
        action="euclidean_kernel",
        coordinates=["x", "y"],
        mass_matrix=[["1", "0"], ["0", "1"]],
        stiffness_matrix=[["2", "1"], ["1", "2"]],
    )
    assert result["status"] == "ok"
    assert row(result, "Euclidean inverse kernel (hbar-free)") == (
        r"\left[\begin{matrix}\frac{\omega_{E}^{2} + 2}{\omega_{E}^{4} + 4 \omega_{E}^{2} + 3} & - \frac{1}{\omega_{E}^{4} + 4 \omega_{E}^{2} + 3}\\"
        r"- \frac{1}{\omega_{E}^{4} + 4 \omega_{E}^{2} + 3} & \frac{\omega_{E}^{2} + 2}{\omega_{E}^{4} + 4 \omega_{E}^{2} + 3}\end{matrix}\right]"
    )
    assert r"\sqrt{3}" in row(result, "Time kernel branch for tau > 0")
    assert (
        row(result, "Equal-time derivative jump")
        == r"\left[\begin{matrix}-1 & 0\\0 & -1\end{matrix}\right]"
    )
    checks_pass(result)


def test_safe_lagrangian_extraction_derives_canonical_data():
    result = calculate(
        system="oscillator",
        action="canonical",
        coordinates=["q"],
        velocities=["v"],
        lagrangian="m*v**2/2 - k*q**2/2 + f*q",
        assumptions={"m": ["positive"], "k": ["positive"], "f": ["real"]},
    )
    assert result["status"] == "ok"
    assert row(result, "Mass matrix") == r"\left[\begin{matrix}m\end{matrix}\right]"
    assert row(result, "Stiffness matrix") == r"\left[\begin{matrix}k\end{matrix}\right]"
    assert (
        row(result, "Static force shifts the vacuum coordinate to")
        == r"\left[\begin{matrix}\frac{f}{k}\end{matrix}\right]"
    )
    assert row(result, "Hamiltonian") == r"- f q + \frac{k q^{2}}{2} + \frac{p_{0}^{2}}{2 m}"
    checks_pass(result)


def test_scalar_field_fourier_mode_keeps_symbolic_momentum_and_hbar_factor():
    result = calculate(
        system="scalar_field_mode",
        action="all",
        kinetic="Zt",
        mass_squared="mu2",
        gradient_coefficient="Zx",
        momentum=["k"],
        spatial_dimension=1,
        assumptions={"Zt": ["positive"], "mu2": ["positive"], "Zx": ["positive"], "k": ["real"]},
        hbar="hbar",
        # hbar is declared as a positive parameter as well.
    )
    # A symbolic hbar is deliberately not implicitly declared by the operation.
    assert result["status"] == "conditions_not_satisfied"

    result = calculate(
        system="scalar_field_mode",
        action="all",
        kinetic="Zt",
        mass_squared="mu2",
        gradient_coefficient="Zx",
        momentum=["k"],
        spatial_dimension=1,
        assumptions={
            "Zt": ["positive"],
            "mu2": ["positive"],
            "Zx": ["positive"],
            "k": ["real"],
            "hbar": ["positive"],
        },
        hbar="hbar",
    )
    assert result["status"] == "ok"
    assert row(result, "Mode frequency squared") == r"\frac{Zx k^{2} + \mu_{2}}{Zt}"
    assert "hbar" in row(result, "Physical Fourier two-point function")
    assert row(result, "Equal-time derivative jump") == r"- \frac{\hbar}{Zt}"
    checks_pass(result)


def test_scalar_field_density_extracts_isotropic_coefficients():
    result = calculate(
        system="scalar_field_mode",
        action="all",
        lagrangian="Zt*phidot**2/2 - Zx*(grad_x**2 + grad_y**2)/2 - mu2*phi**2/2",
        momentum=["kx", "ky"],
        spatial_dimension=2,
        assumptions={
            "Zt": ["positive"],
            "Zx": ["positive"],
            "mu2": ["positive"],
            "kx": ["real"],
            "ky": ["real"],
        },
    )
    assert result["status"] == "ok"
    frequency = row(result, "Mode frequency squared")
    assert "kx^{2}" in frequency and "ky^{2}" in frequency and "Zt" in frequency
    checks_pass(result)


@pytest.mark.parametrize(
    "lagrangian",
    [
        "phidot**2/2 - grad_x**2/2 - 2*grad_y**2 - phi**2/2",
        "phidot**2/2 - grad_x**2/2 - phi**2/2 - phi**4",
        "phidot**2/2 - grad_x**2/2 + phidot*grad_x - phi**2/2",
    ],
)
def test_scalar_density_anisotropy_interaction_and_mixed_terms_are_refused(lagrangian: str) -> None:
    result = calculate(
        system="scalar_field_mode",
        action="all",
        lagrangian=lagrangian,
        momentum=["0"],
        spatial_dimension=1,
    )
    assert result["status"] == "unsupported"
    assert result["rows"] == []


def test_scalar_density_rejects_anisotropic_gradient_coefficients():
    result = calculate(
        system="scalar_field_mode",
        action="all",
        lagrangian="phidot**2/2 - grad_x**2/2 - 2*grad_y**2 - phi**2/2",
        momentum=["0", "0"],
        spatial_dimension=2,
    )
    assert result["status"] == "unsupported"
    assert result["rows"] == []


def test_static_external_source_keeps_force_shift_and_hbar_scale():
    result = calculate(
        system="oscillator",
        action="wick",
        coordinates=["q"],
        mass_matrix=[["2"]],
        stiffness_matrix=[["8"]],
        force=["4"],
        source_kind="static",
        source=["2"],
        hbar="2",
    )
    assert result["status"] == "ok"
    assert (
        row(result, "Static normalized Gaussian source log per unit Euclidean time")
        == r"\frac{5}{8}"
    )
    assert (
        row(result, "Static-source mean coordinate")
        == r"\left[\begin{matrix}\frac{3}{4}\end{matrix}\right]"
    )
    assert (
        row(result, "Static-source connected response per unit time")
        == r"\left[\begin{matrix}\frac{1}{16}\end{matrix}\right]"
    )
    checks_pass(result)


def test_repeated_symbolic_static_source_is_not_split_or_deduplicated():
    result = calculate(
        system="oscillator",
        action="wick",
        coordinates=["x", "y"],
        mass_matrix=[["1", "0"], ["0", "1"]],
        stiffness_matrix=[["2", "1"], ["1", "2"]],
        source_kind="static",
        source=["j", "j"],
        assumptions={"j": ["real"]},
    )
    assert result["status"] == "ok"
    assert (
        row(result, "Static normalized Gaussian source log per unit Euclidean time")
        == r"\frac{j^{2}}{3}"
    )
    checks_pass(result)


def test_fourier_source_profile_is_substituted_and_force_delta_retained():
    result = calculate(
        system="oscillator",
        action="wick",
        coordinates=["q"],
        mass_matrix=[["2"]],
        stiffness_matrix=[["8"]],
        force=["4"],
        source_kind="fourier",
        source=["omega_E + 1"],
    )
    assert result["status"] == "ok"
    integrand = row(result, "Fourier-source functional exponent integrand")
    assert r"\left(1 - \omega_{E}\right) \left(\omega_{E} + 1\right)" in integrand
    assert "DiracDelta" in integrand
    checks_pass(result)


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (
            {
                "system": "oscillator",
                "coordinates": ["q"],
                "mass_matrix": [["1"]],
                "stiffness_matrix": [["-1"]],
            },
            "conditions_not_satisfied",
        ),
        (
            {
                "system": "oscillator",
                "coordinates": ["q"],
                "mass_matrix": [["1"]],
                "stiffness_matrix": [["1"]],
                "force": ["q"],
            },
            "unsupported",
        ),
        (
            {
                "system": "oscillator",
                "coordinates": ["q"],
                "velocities": ["v"],
                "lagrangian": "m*v**2/2 + q**3",
                "assumptions": {"m": ["positive"]},
            },
            "unsupported",
        ),
        (
            {
                "system": "oscillator",
                "coordinates": ["q"],
                "mass_matrix": [["__import__('os')"]],
                "stiffness_matrix": [["1"]],
            },
            "parse_error",
        ),
        (
            {
                "system": "scalar_field_mode",
                "kinetic": "1",
                "mass_squared": "m2",
                "gradient_coefficient": "1",
                "momentum": ["k"],
                "spatial_dimension": 1,
                "assumptions": {"k": ["real"]},
            },
            "conditions_not_satisfied",
        ),
    ],
)
def test_unsupported_unstable_or_unsafe_inputs_withhold_rows(
    payload: dict[str, object], status: str
):
    result = calculate(**payload)
    assert result["status"] == status
    assert result["rows"] == []


def test_decimal_text_number_is_read_as_an_exact_rational():
    result = calculate(
        system="oscillator",
        action="canonical",
        coordinates=["q"],
        mass_matrix=[["1.5"]],
        stiffness_matrix=[["1"]],
    )
    assert result["status"] == "ok"
    assert row(result, "Mass matrix") == r"\left[\begin{matrix}\frac{3}{2}\end{matrix}\right]"


def test_failed_wick_identity_withholds_all_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(field_quantization, "_verify_wick_identity", lambda: False)
    result = calculate(
        system="oscillator",
        action="wick",
        coordinates=["q"],
        mass_matrix=[["2"]],
        stiffness_matrix=[["8"]],
    )
    assert result["status"] == "not_verified"
    assert result["rows"] == []


def test_ok_result_without_any_checks_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        field_quantization,
        "_compute_oscillator",
        lambda *_args, **_kwargs: {
            "status": "ok",
            "message": "bad test double",
            "rows": [{"label": "unverified", "latex": "1"}],
            "checks": [],
            "conditions": [],
        },
    )
    result = calculate(
        system="oscillator",
        action="canonical",
        coordinates=["q"],
        mass_matrix=[["1"]],
        stiffness_matrix=[["1"]],
    )
    assert result["status"] == "not_verified"
    assert result["rows"] == []
