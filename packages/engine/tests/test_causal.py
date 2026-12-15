"""Causal inference: hand-computed answers, refusals and wrong twins."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import sympy as sp
from minerva_engine import Status
from minerva_engine.mlmath import causal
from minerva_engine.mlmath.causal import CausalInferenceInput, CausalInferenceResult


def run(**kwargs: object) -> CausalInferenceResult:
    return causal.causal_inference(CausalInferenceInput(**kwargs))  # type: ignore[arg-type]


def rows(result: CausalInferenceResult) -> dict[str, str]:
    return {r.label: r.latex for r in result.rows}


def edges(*pairs: str) -> list[list[str]]:
    return [list(p.split(">")) for p in pairs]


CHAIN = edges("A>B", "B>C")
COLLIDER = edges("A>C", "B>C", "C>D")
CONFOUNDED = edges("Z>X", "Z>Y", "X>Y")
M_BIAS = edges("U1>X", "U1>Z", "U2>Z", "U2>Y", "X>Y")
FRONT = edges("U>X", "U>Y", "X>M", "M>Y")


# --- d-separation --------------------------------------------------------------------------------------


def test_chain_is_blocked_by_its_middle_node() -> None:
    blocked = run(action="d_separation", edges=CHAIN, x=["A"], y=["C"], z=["B"])
    assert blocked.status is Status.OK and all(c.passed for c in blocked.checks)
    assert any("d-separated" in r.label for r in blocked.rows)
    open_ = run(action="d_separation", edges=CHAIN, x=["A"], y=["C"], z=[])
    assert open_.status is Status.OK
    assert any(r.label == "Open path" for r in open_.rows)
    assert any("faithfulness" in c for c in open_.conditions)


def test_collider_opens_when_it_or_a_descendant_is_conditioned_on() -> None:
    assert any(
        "d-separated" in r.label
        for r in run(action="d_separation", edges=COLLIDER, x=["A"], y=["B"], z=[]).rows
    )
    for z in (["C"], ["D"]):
        result = run(action="d_separation", edges=COLLIDER, x=["A"], y=["B"], z=z)
        assert any("d-connected" in r.label for r in result.rows), z
    assert any(
        "d-separated" in r.label
        for r in run(action="d_separation", edges=COLLIDER, x=["A"], y=["D"], z=["C"]).rows
    )


def test_fork_is_blocked_by_the_common_cause_and_sets_are_allowed() -> None:
    fork = edges("C>A", "C>B")
    assert any(
        "d-separated" in r.label
        for r in run(action="d_separation", edges=fork, x=["A"], y=["B"], z=["C"]).rows
    )
    result = run(action="d_separation", edges=CHAIN + edges("D>C"), x=["A", "D"], y=["C"], z=["B"])
    assert result.status is Status.OK


def test_graph_refusals() -> None:
    assert (
        run(action="d_separation", edges=edges("A>B", "B>A"), x=["A"], y=["B"], z=[]).reason
        == "cyclic_graph"
    )
    assert (
        run(action="d_separation", edges=edges("A>A"), x=["A"], y=["B"], z=[]).reason
        == "cyclic_graph"
    )
    too_big = edges(*[f"N{i}>N{i + 1}" for i in range(10)])
    assert run(action="d_separation", edges=too_big, x=["N0"], y=["N1"], z=[]).reason == "too_large"
    assert (
        run(action="d_separation", edges=CHAIN, x=["A"], y=["Q"], z=[]).status is Status.PARSE_ERROR
    )
    assert (
        run(action="d_separation", edges=CHAIN, x=["A"], y=["A"], z=[]).status is Status.PARSE_ERROR
    )
    # The conditioning set is the user's: leaving it out is a question, not a default of "no conditioning".
    missing = run(action="d_separation", edges=CHAIN, x=["A"], y=["C"])
    assert (
        missing.status is Status.CONDITIONS_NOT_SATISFIED and missing.reason == "convention_missing"
    )
    assert run(action="d_separation", x=["A"], y=["C"], z=[]).reason == "convention_missing"


def test_wrong_d_separation_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._separated_moral
    monkeypatch.setattr(causal, "_separated_moral", lambda *a, **k: not real(*a, **k))
    result = run(action="d_separation", edges=CHAIN, x=["A"], y=["C"], z=["B"])
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- back-door and front-door --------------------------------------------------------------------------


def test_confounder_is_the_minimal_adjustment_set() -> None:
    result = run(action="backdoor", edges=CONFOUNDED, x=["X"], y=["Y"], z=["Z"])
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = [r.latex for r in result.rows if r.label == "Minimal adjustment set"]
    assert found == ["\\{\\mathrm{Z}\\}"]
    assert any("satisfies the back-door criterion" in r.label for r in result.rows)
    empty = run(action="backdoor", edges=CONFOUNDED, x=["X"], y=["Y"], z=[])
    assert any("does not satisfy" in r.label for r in empty.rows)
    assert any(r.label == "Back-door path your set leaves open" for r in empty.rows)


def test_m_bias_adjusting_for_the_collider_is_wrong() -> None:
    wrong = run(action="backdoor", edges=M_BIAS, x=["X"], y=["Y"], z=["Z"])
    assert any("does not satisfy" in r.label for r in wrong.rows)
    sets = [r.latex for r in wrong.rows if r.label == "Minimal adjustment set"]
    assert sets == ["\\varnothing"]


def test_descendant_of_the_treatment_is_refused_as_an_adjustment() -> None:
    graph = edges("Z>X", "Z>Y", "X>M", "M>Y")
    result = run(action="backdoor", edges=graph, x=["X"], y=["Y"], z=["Z", "M"])
    assert any(r.label == "Your set contains descendants of X" for r in result.rows)
    found = [r.latex for r in result.rows if r.label == "Minimal adjustment set"]
    assert found == ["\\{\\mathrm{Z}\\}"]


def test_unobserved_confounder_gives_no_backdoor_set() -> None:
    result = run(
        action="backdoor", edges=edges("U>X", "U>Y", "X>Y"), x=["X"], y=["Y"], unobserved=["U"]
    )
    assert result.status is Status.OK
    assert any(r.label == "No admissible adjustment set" for r in result.rows)
    assert any("front-door" in c for c in result.conditions)


def test_two_minimal_sets() -> None:
    # Z1 and Z2 each block the one back-door path X <- Z1 <- Z2 -> Y ... either alone suffices.
    result = run(action="backdoor", edges=edges("Z2>Z1", "Z1>X", "Z2>Y", "X>Y"), x=["X"], y=["Y"])
    found = sorted(r.latex for r in result.rows if r.label == "Minimal adjustment set")
    assert found == ["\\{\\mathrm{Z1}\\}", "\\{\\mathrm{Z2}\\}"]


def test_backdoor_refusals() -> None:
    assert (
        run(action="backdoor", edges=CONFOUNDED, x=["X", "Z"], y=["Y"]).status is Status.PARSE_ERROR
    )
    assert (
        run(action="backdoor", edges=CONFOUNDED, x=["X"], y=["Y"], z=["X"]).status
        is Status.PARSE_ERROR
    )


def test_wrong_backdoor_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(causal, "_valid_paths", lambda *a, **k: True)
    result = run(action="backdoor", edges=CONFOUNDED, x=["X"], y=["Y"], z=[])
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_frontdoor_criterion() -> None:
    ok = run(action="frontdoor", edges=FRONT, x=["X"], y=["Y"], z=["M"])
    assert ok.status is Status.OK and all(c.passed for c in ok.checks)
    assert any("satisfies the front-door criterion" in r.label for r in ok.rows)
    # A direct edge X -> Y bypasses the mediator: condition (i) fails.
    direct = run(action="frontdoor", edges=FRONT + edges("X>Y"), x=["X"], y=["Y"], z=["M"])
    assert rows(direct)["(i) every directed path from X to Y passes through Z"] == "\\text{fails}"
    # The confounder also causes the mediator: an open back-door path X <- U -> M.
    leaky = run(action="frontdoor", edges=FRONT + edges("U>M"), x=["X"], y=["Y"], z=["M"])
    assert rows(leaky)["(ii) no unblocked back-door path from X to Z"] == "\\text{fails}"
    assert not any("satisfies the front-door" in r.label for r in leaky.rows)
    assert run(action="frontdoor", edges=FRONT, x=["X"], y=["Y"]).reason == "convention_missing"


def test_wrong_frontdoor_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._separated_moral
    monkeypatch.setattr(causal, "_separated_moral", lambda *a, **k: not real(*a, **k))
    assert (
        run(action="frontdoor", edges=FRONT, x=["X"], y=["Y"], z=["M"]).status
        is Status.NOT_VERIFIED
    )


# --- adjustment formula --------------------------------------------------------------------------------

PREMISES = ["ignorability", "positivity"]
PZ = Fraction(1, 2)
PX1 = {"0": Fraction(1, 4), "1": Fraction(3, 4)}  # P(X=1 | Z)
PY1 = {
    ("0", "0"): Fraction(1, 5),
    ("0", "1"): Fraction(2, 5),
    ("1", "0"): Fraction(1, 2),
    ("1", "1"): Fraction(9, 10),
}


def joint_table() -> list[list[str]]:
    rows_: list[list[str]] = []
    for z, x, y in product("01", "01", "01"):
        px = PX1[z] if x == "1" else 1 - PX1[z]
        py = PY1[(z, x)] if y == "1" else 1 - PY1[(z, x)]
        rows_.append([z, x, y, str(PZ * px * py)])
    return rows_


def cpts() -> dict[str, list[list[str]]]:
    return {
        "Z": [["0", "1/2"], ["1", "1/2"]],
        "X": [[z, x, str(PX1[z] if x == "1" else 1 - PX1[z])] for z in "01" for x in "01"],
        "Y": [
            [x, z, y, str(PY1[(z, x)] if y == "1" else 1 - PY1[(z, x)])]
            for x in "01"
            for z in "01"
            for y in "01"
        ],
    }


def test_adjustment_formula_matches_a_hand_computation() -> None:
    result = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        table=joint_table(),
        x=["X"],
        y=["Y"],
        z=["Z"],
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    # do(X=1): 1/2 * 2/5 + 1/2 * 9/10 = 13/20 ; do(X=0): 1/2 * 1/5 + 1/2 * 1/2 = 7/20
    assert found["P(Y = 1 | do(X = 1)) = sum_z P(Y | X, z) P(z)"] == "\\frac{13}{20}"
    assert found["P(Y = 1 | do(X = 0)) = sum_z P(Y | X, z) P(z)"] == "\\frac{7}{20}"
    # Observational: P(Y=1 | X=1) = (1/8 * 2/5 + 3/8 * 9/10) / (1/2) = 31/40
    assert (
        found["P(Y = 1), the observational conditional".replace("P(Y = 1)", "P(Y = 1 | X = 1)")]
        == "\\frac{31}{40}"
    )
    assert all("ignorability" in c or "positivity" in c for c in result.conditions[:2])


def test_truncated_factorisation_agrees_for_a_valid_set_and_differs_for_an_invalid_one() -> None:
    graph = edges("Z>X", "Z>Y", "X>Y")
    valid = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        cpts=cpts(),
        edges=graph,
        x=["X"],
        y=["Y"],
        z=["Z"],
    )
    assert valid.status is Status.OK and all(c.passed for c in valid.checks)
    assert (
        rows(valid)["P(Y = 1 | do(X = 1)) by truncated factorisation of your model"]
        == "\\frac{13}{20}"
    )
    invalid = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        cpts=cpts(),
        edges=graph,
        x=["X"],
        y=["Y"],
        z=[],
    )
    assert invalid.status is Status.OK
    # With no adjustment the formula is the observational conditional 31/40, not the interventional 13/20.
    assert rows(invalid)["P(Y = 1 | do(X = 1)) = sum_z P(Y | X, z) P(z)"] == "\\frac{31}{40}"
    assert (
        rows(invalid)["P(Y = 1 | do(X = 1)) by truncated factorisation of your model"]
        == "\\frac{13}{20}"
    )
    assert any("does not satisfy the back-door criterion" in c for c in invalid.conditions)


def test_adjustment_needs_premises_and_positivity() -> None:
    base = dict(variables=["Z", "X", "Y"], table=joint_table(), x=["X"], y=["Y"], z=["Z"])
    refused = run(action="adjustment", premises=["positivity"], **base)
    assert (
        refused.status is Status.CONDITIONS_NOT_SATISFIED and refused.reason == "convention_missing"
    )
    assert "ignorability" in refused.message
    assert run(action="adjustment", **base).reason == "convention_missing"
    # P(X=1 | Z=0) = 0: positivity fails inside the table.
    zero = [r for r in joint_table() if not (r[0] == "0" and r[1] == "1")]
    total = sum(Fraction(r[3]) for r in zero)
    zero = [[*r[:3], str(Fraction(r[3]) / total)] for r in zero]
    bad = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        table=zero,
        x=["X"],
        y=["Y"],
        z=["Z"],
    )
    assert bad.reason == "positivity_violated"
    assert (
        run(
            action="adjustment",
            premises=PREMISES,
            variables=["Z", "X", "Y"],
            table=joint_table(),
            x=["X"],
            y=["Y"],
        ).reason
        == "convention_missing"
    )


def test_adjustment_input_refusals() -> None:
    table = joint_table()
    table[0][3] = "1/2"
    assert (
        run(
            action="adjustment",
            premises=PREMISES,
            variables=["Z", "X", "Y"],
            table=table,
            x=["X"],
            y=["Y"],
            z=["Z"],
        ).reason
        == "not_normalised"
    )
    inconsistent = cpts()
    inconsistent["Z"] = [["0", "1/4"], ["1", "3/4"]]
    result = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        table=joint_table(),
        cpts=inconsistent,
        edges=edges("Z>X", "Z>Y", "X>Y"),
        x=["X"],
        y=["Y"],
        z=["Z"],
    )
    assert result.reason == "inconsistent_inputs"


def test_wrong_adjustment_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._adjustment_formula

    def wrong(*args, **kwargs):  # type: ignore[no-untyped-def]
        out = real(*args, **kwargs)
        key = next(iter(out))
        out[key] += sp.Rational(1, 10**6)
        return out

    monkeypatch.setattr(causal, "_adjustment_formula", wrong)
    result = run(
        action="adjustment",
        premises=PREMISES,
        variables=["Z", "X", "Y"],
        table=joint_table(),
        x=["X"],
        y=["Y"],
        z=["Z"],
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- potential outcomes --------------------------------------------------------------------------------

UNITS = [["1", "3", "1"], ["2", "4", "1"], ["2", "2", "0"], ["4", "5", "0"]]


def test_ate_table_and_the_selection_bias_decomposition() -> None:
    result = run(action="ate_table", premises=["consistency"], potential_outcomes=UNITS)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    # effects 2, 2, 0, 1: ATE 5/4, ATT 2, ATC 1/2. Observed treated 3, 4 (7/2), control 2, 4 (3): naive 1/2.
    # E[Y(0) | T=1] = 3/2, E[Y(0) | T=0] = 3: bias -3/2, and 2 - 3/2 = 1/2.
    assert (
        found["Average treatment effect, ATE = mean of Y(1) - Y(0) over all units"]
        == "\\frac{5}{4}"
    )
    assert found["Effect on the treated, ATT"] == "2"
    assert found["Effect on the controls, ATC"] == "\\frac{1}{2}"
    assert found["Naive difference E[Y | T=1] - E[Y | T=0]"] == "\\frac{1}{2}"
    assert found["Selection bias E[Y(0) | T=1] - E[Y(0) | T=0]"] == "- \\frac{3}{2}"


def test_ate_table_refusals() -> None:
    assert run(action="ate_table", potential_outcomes=UNITS).reason == "convention_missing"
    all_treated = [[a, b, "1"] for a, b, _ in UNITS]
    assert (
        run(action="ate_table", premises=["consistency"], potential_outcomes=all_treated).reason
        == "positivity_violated"
    )
    assert (
        run(
            action="ate_table",
            premises=["consistency"],
            potential_outcomes=[["1", "2", "2"], ["1", "1", "0"]],
        ).status
        is Status.PARSE_ERROR
    )


def test_wrong_ate_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._mean
    monkeypatch.setattr(causal, "_mean", lambda values: real(values) + sp.Rational(1, 10**6))
    assert (
        run(action="ate_table", premises=["consistency"], potential_outcomes=UNITS).status
        is Status.NOT_VERIFIED
    )


IPW_PREMISES = ["ignorability", "positivity", "consistency"]
POT = [["1", "3"], ["2", "4"], ["2", "2"], ["4", "5"]]


def test_ipw_estimates_and_exact_unbiasedness() -> None:
    result = run(
        action="ipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "1", "0", "0"],
        propensity=["1/2"] * 4,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["True ATE of the finite population"] == "\\frac{5}{4}"
    # observed 3, 4, 2, 4: HT = (6 + 8 - 4 - 8) / 4 = 1/2 ; Hajek = 7/2 - 3 = 1/2
    assert found["Horvitz-Thompson (IPW) estimate from the realised treatment"] == "\\frac{1}{2}"
    assert found["Hajek (normalised IPW) estimate from the realised treatment"] == "\\frac{1}{2}"
    assert found["E[Horvitz-Thompson] over the assignment mechanism"] == "\\frac{5}{4}"
    assert any("2^n" in c.name or "assignments" in c.name for c in result.checks)  # type: ignore[union-attr]


def test_ipw_with_unequal_propensities_is_still_exactly_unbiased() -> None:
    result = run(
        action="ipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "0", "0", "1"],
        propensity=["1/4", "1/3", "2/3", "4/5"],
    )
    assert result.status is Status.OK
    assert rows(result)["E[Horvitz-Thompson] over the assignment mechanism"] == "\\frac{5}{4}"


def test_ipw_with_stratum_propensities() -> None:
    result = run(
        action="ipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "0", "1", "0"],
        covariates=[["0"], ["0"], ["1"], ["1"]],
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    # Observed outcomes: unit 0 treated y = Y(1) = 3, unit 1 control y = Y(0) = 2, unit 2 treated y = 2,
    # unit 3 control y = 4. Stratum differences 3 - 2 = 1 and 2 - 4 = -2, equal weights: -1/2.
    assert (
        rows(result)["Horvitz-Thompson (IPW) estimate from the realised treatment"]
        == "- \\frac{1}{2}"
    )


def test_ipw_refusals() -> None:
    base = dict(potential_outcomes=POT, treatment=["1", "1", "0", "0"])
    assert (
        run(action="ipw", premises=["positivity"], propensity=["1/2"] * 4, **base).reason
        == "convention_missing"
    )
    assert run(action="ipw", premises=IPW_PREMISES, **base).reason == "convention_missing"
    assert (
        run(
            action="ipw", premises=IPW_PREMISES, propensity=["1", "1/2", "1/2", "1/2"], **base
        ).reason
        == "positivity_violated"
    )
    assert (
        run(
            action="ipw", premises=IPW_PREMISES, covariates=[["0"], ["0"], ["1"], ["1"]], **base
        ).reason
        == "positivity_violated"
    )


def test_wrong_ipw_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._ht
    monkeypatch.setattr(causal, "_ht", lambda *a: real(*a) + sp.Rational(1, 10**6))
    result = run(
        action="ipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "1", "0", "0"],
        propensity=["1/2"] * 4,
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_aipw_double_robustness() -> None:
    bad_model = [["0", "0"]] * 4
    result = run(
        action="aipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "1", "0", "0"],
        propensity=["1/2"] * 4,
        outcome_model=bad_model,
    )
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    # With m = 0 AIPW is IPW: 1/2. Its expectation over assignments is still the ATE 5/4.
    assert found["AIPW (doubly robust) estimate from the realised treatment"] == "\\frac{1}{2}"
    assert found["E[AIPW] over the assignment mechanism"] == "\\frac{5}{4}"
    exact = run(
        action="aipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "1", "0", "0"],
        propensity=["1/2"] * 4,
        outcome_model=[[a, b] for a, b in POT],
    )
    assert (
        rows(exact)["AIPW (doubly robust) estimate from the realised treatment"] == "\\frac{5}{4}"
    )
    assert (
        run(
            action="aipw",
            premises=IPW_PREMISES,
            potential_outcomes=POT,
            treatment=["1", "1", "0", "0"],
            propensity=["1/2"] * 4,
        ).reason
        == "convention_missing"
    )


def test_wrong_aipw_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._aipw_estimate
    monkeypatch.setattr(causal, "_aipw_estimate", lambda *a: real(*a) + sp.Rational(1, 10**6))
    result = run(
        action="aipw",
        premises=IPW_PREMISES,
        potential_outcomes=POT,
        treatment=["1", "1", "0", "0"],
        propensity=["1/2"] * 4,
        outcome_model=[["0", "0"]] * 4,
    )
    assert result.status is Status.NOT_VERIFIED and not result.rows


# --- instruments and difference in differences --------------------------------------------------------

IV = ["exclusion_restriction", "instrument_independence", "monotonicity"]


def test_wald_from_instrument_means() -> None:
    result = run(action="iv_wald", premises=IV, instrument_means=[["1/5", "2"], ["3/5", "4"]])
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["First stage, ITT_D = E[D | Z=1] - E[D | Z=0]"] == "\\frac{2}{5}"
    assert (
        found["Wald estimator ITT_Y / ITT_D = local average treatment effect among compliers"]
        == "5"
    )


def test_wald_equals_the_complier_effect_of_the_strata() -> None:
    strata = dict(
        complier_share="2/5",
        always_taker_share="1/5",
        never_taker_share="2/5",
        complier_mean_untreated="1",
        complier_mean_treated="6",
        always_taker_mean="4",
        never_taker_mean="2",
    )
    # E[D|Z=0] = 1/5, E[D|Z=1] = 3/5; E[Y|Z=0] = 2/5 + 4/5 + 4/5 = 2, E[Y|Z=1] = 12/5 + 4/5 + 4/5 = 4.
    result = run(action="iv_wald", premises=IV, **strata)
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    assert rows(result)["Compliers' mean effect mu_c1 - mu_c0 from your strata"] == "5"
    both = run(
        action="iv_wald", premises=IV, instrument_means=[["1/5", "2"], ["3/5", "4"]], **strata
    )
    assert both.status is Status.OK
    clash = run(
        action="iv_wald", premises=IV, instrument_means=[["1/5", "2"], ["3/5", "5"]], **strata
    )
    assert clash.reason == "inconsistent_inputs"


def test_iv_refusals() -> None:
    means = [["1/5", "2"], ["3/5", "4"]]
    missing = run(action="iv_wald", premises=["exclusion_restriction"], instrument_means=means)
    assert missing.reason == "convention_missing" and "monotonicity" in missing.message
    assert (
        run(action="iv_wald", premises=IV, instrument_means=[["1/2", "2"], ["1/2", "4"]]).reason
        == "instrument_irrelevant"
    )
    assert (
        run(action="iv_wald", premises=IV, instrument_means=[["3/5", "2"], ["1/5", "4"]]).reason
        == "premise_contradicted"
    )
    assert run(action="iv_wald", premises=IV).reason == "convention_missing"
    assert run(action="iv_wald", premises=IV, complier_share="1/2").reason == "convention_missing"


def test_wrong_wald_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._wald
    monkeypatch.setattr(causal, "_wald", lambda a, b: real(a, b) + sp.Rational(1, 10**6))
    result = run(action="iv_wald", premises=IV, instrument_means=[["1/5", "2"], ["3/5", "4"]])
    assert result.status is Status.NOT_VERIFIED and not result.rows


def test_difference_in_differences() -> None:
    result = run(action="did", premises=["parallel_trends"], did_means=[["10", "12"], ["20", "27"]])
    assert result.status is Status.OK and all(c.passed for c in result.checks)
    found = rows(result)
    assert found["Difference in differences"] == "5"
    assert found["Counterfactual treated post mean under parallel trends"] == "22"
    missing = run(action="did", did_means=[["10", "12"], ["20", "27"]])
    assert missing.reason == "convention_missing" and "parallel_trends" in missing.message
    assert (
        run(action="did", premises=["parallel_trends"], did_means=[["1", "2"]]).reason
        == "shape_mismatch"
    )


def test_wrong_did_is_withheld(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    real = causal._did_estimate
    monkeypatch.setattr(causal, "_did_estimate", lambda *a: real(*a) + sp.Rational(1, 10**6))
    result = run(action="did", premises=["parallel_trends"], did_means=[["10", "12"], ["20", "27"]])
    assert result.status is Status.NOT_VERIFIED and not result.rows
