"""Feynman rules and diagrams: hand-derived symmetry factors and wrong twins of the check.

Source locators (values only): Peskin and Schroeder, section 4.4 (symmetry factors of phi^4 diagrams);
Srednicki, chapters 9 and 10 (the 1/2 of the one-loop bubble, the 1/6 sunset); Peskin and Schroeder
section 10.1 (Yukawa vertex and self-energy).
"""

import dataclasses
from fractions import Fraction

import pytest
from minerva_engine.qft.diagrams import (
    FeynmanDiagramsInput,
    build_records,
    op_feynman_diagrams,
    read_setup,
    verify,
    vertex_counts,
)

PHI4 = dict(
    fields={"phi": "real_scalar"},
    couplings=["lambda"],
    interaction=[r"-\frac{\lambda}{4!}\phi^4"],
)
YUK = dict(
    fields={"phi": "real_scalar", "psi": "dirac_fermion"},
    couplings=["g"],
    interaction=[r"-g\bar\psi\psi\phi"],
)


def run(base, **kw):
    return op_feynman_diagrams({"input": {**base, **kw}})


def diagrams(base, external, order, select="connected", amputated=False):
    r = run(
        base,
        action="diagrams",
        external=external,
        order=order,
        select=select,
        amputated=amputated,
    )
    assert r["status"] == "ok", r["message"]
    return [x for x in r["rows"] if x["label"].startswith("diagram")]


def factors(rows):
    return sorted(int(x["condition"].split("symmetry factor ")[1].split(";")[0]) for x in rows)


def test_vertex_factor_reads_the_normalisation_from_the_term():
    r = run(PHI4, action="vertices")
    assert r["rows"][0]["latex"] == r"- \mathrm{i} \lambda"
    other = dict(PHI4, interaction=[r"-\frac{\lambda}{4}\phi^4"])
    assert run(other, action="vertices")["rows"][0]["latex"] == r"- 6 \mathrm{i} \lambda"
    cubic = dict(PHI4, interaction=[r"-\frac{\lambda}{3!}\phi^3"])
    assert run(cubic, action="vertices")["rows"][0]["latex"] == r"- \mathrm{i} \lambda"
    mixed = dict(
        fields={"phi": "real_scalar", "chi": "real_scalar"},
        couplings=["g"],
        interaction=[r"-\frac{g}{2}\phi^2\chi"],
    )
    assert run(mixed, action="vertices")["rows"][0]["latex"] == r"- \mathrm{i} g"
    assert run(YUK, action="vertices")["rows"][0]["latex"] == r"- \mathrm{i} g"


def test_tree_four_point_is_one_contact_vertex_minus_i_lambda():
    rows = diagrams(PHI4, ["phi"] * 4, {"lambda": 1}, "connected", True)
    assert len(rows) == 1 and rows[0]["latex"] == r"- \mathrm{i} \lambda"
    assert factors(rows) == [1]


def test_one_loop_four_point_has_three_bubbles_of_symmetry_factor_two():
    rows = diagrams(PHI4, ["phi"] * 4, {"lambda": 2}, "one_particle_irreducible", True)
    assert factors(rows) == [2, 2, 2]
    assert all(x["latex"] == r"- \frac{\lambda^{2}}{2}" for x in rows)


def test_vacuum_diagrams():
    one = diagrams(PHI4, [], {"lambda": 1})
    assert factors(one) == [8]
    two = diagrams(PHI4, [], {"lambda": 2})
    assert factors(two) == [16, 48]
    allv = diagrams(PHI4, [], {"lambda": 2}, "all")
    assert factors(allv) == [16, 48, 128]  # 128 = 8 * 8 * 2: two separate figure eights


def test_two_point_order_lambda_squared():
    rows = diagrams(PHI4, ["phi"] * 2, {"lambda": 2})
    assert factors(rows) == [4, 4, 6]
    names = " ".join(x["label"] for x in rows)
    assert "sunset" in names and "double scoop" in names
    assert factors(diagrams(PHI4, ["phi"] * 2, {"lambda": 1})) == [2]


def test_normalized_drops_vacuum_bubbles_all_keeps_them():
    n = diagrams(PHI4, ["phi"] * 2, {"lambda": 1}, "normalized")
    a = diagrams(PHI4, ["phi"] * 2, {"lambda": 1}, "all")
    assert len(a) == len(n) + 1


def test_yukawa_self_energy_and_vertex_correction_counts():
    se = diagrams(YUK, ["psi", "psibar"], {"g": 2})
    own = next(x for x in se if "self-energy" in x["label"])
    assert "internal propagators: 1 x phi, 1 x psi" in own["condition"]
    assert own["latex"] == "- g^{2}" and "vertices: 2 x vertex 1" in own["condition"]
    loop = next(x for x in se if "closed fermion loop" in x["label"])
    assert "sign -" in loop["condition"] and loop["latex"] == "g^{2}"
    vc = diagrams(YUK, ["psi", "psibar", "phi"], {"g": 3}, "one_particle_irreducible", True)
    assert len(vc) == 1
    assert "internal propagators: 1 x phi, 2 x psi" in vc[0]["condition"]
    assert vc[0]["latex"] == r"\mathrm{i} g^{3}"


def test_fermion_vacuum_loops_carry_minus_one_per_loop():
    rows = diagrams(YUK, [], {"g": 2})
    signs = sorted(
        ("sign -" in x["condition"], "closed fermion loops" in x["condition"]) for x in rows
    )
    assert ("sign -" in rows[0]["condition"]) != ("sign -" in rows[1]["condition"])
    assert len(signs) == 2


def test_count_action_totals_match_double_factorial():
    r = run(
        PHI4,
        action="count",
        external=["phi"] * 2,
        order={"lambda": 2},
        select="all",
        amputated=False,
    )
    assert r["status"] == "ok"
    assert r["rows"][-1]["latex"] == "945"  # 9!!
    assert sum(int(x["latex"]) for x in r["rows"][:-1]) == 945


def test_refusals():
    assert run(PHI4, action="diagrams")["status"] == "parse_error"
    r = run(
        PHI4,
        action="diagrams",
        external=["phi"] * 2,
        order={"lambda": 1},
        select="one_particle_irreducible",
        amputated=False,
    )
    assert r["status"] == "conditions_not_satisfied"
    r = run(
        PHI4,
        action="diagrams",
        external=["phi"] * 8,
        order={"lambda": 2},
        select="all",
        amputated=False,
    )
    assert r["status"] == "resource_limit"
    bad = dict(PHI4, interaction=[r"-\frac{\kappa}{4!}\phi^4"])
    assert run(bad, action="vertices")["status"] == "parse_error"
    quad = dict(PHI4, interaction=[r"-\lambda\phi^2"])
    assert run(quad, action="vertices")["status"] == "unsupported"


def _setup(base, external, order):
    return read_setup(
        FeynmanDiagramsInput(
            action="diagrams", external=external, order=order, select="all", amputated=False, **base
        )
    )


def _checks_pass(setup, counts, records):
    return all(ok for _, ok in verify(setup, counts, records))


@pytest.mark.parametrize(
    ("base", "external", "order"),
    [
        (PHI4, ["phi"] * 4, {"lambda": 2}),
        (PHI4, [], {"lambda": 2}),
        (YUK, ["psi", "psibar", "psi", "psibar"], {"g": 2}),
        (YUK, [], {"g": 2}),
    ],
)
def test_wrong_twins_are_caught(base, external, order):
    setup = _setup(base, external, order)
    (counts,) = vertex_counts(setup)
    records = build_records(setup, counts)
    assert _checks_pass(setup, counts, records)
    # symmetry factor off by 2
    bad = [dataclasses.replace(records[0], sym_factor=records[0].sym_factor * 2), *records[1:]]
    assert not _checks_pass(setup, counts, bad)
    # a diagram counted twice
    assert not _checks_pass(setup, counts, [*records, records[0]])
    # a diagram dropped
    assert not _checks_pass(setup, counts, records[1:])
    # a missing fermion sign
    if base is YUK:
        flipped = [dataclasses.replace(r, sign=-r.sign) for r in records]
        assert not _checks_pass(setup, counts, flipped)
    # wrong pairing count
    bad = [dataclasses.replace(records[0], n_pairings=records[0].n_pairings + 1), *records[1:]]
    assert not _checks_pass(setup, counts, bad)


def test_symmetry_factors_equal_automorphism_free_pairing_formula():
    setup = _setup(PHI4, [], {"lambda": 2})
    (counts,) = vertex_counts(setup)
    got = {r.sym_factor for r in build_records(setup, counts)}
    assert Fraction(48) in got and Fraction(16) in got
