"""The exploration problem collection: shape, separation of statements from solutions, no spoilers."""

from __future__ import annotations

import builtins
import io
import re
from pathlib import Path

import pytest
from minerva_knowledge import problems as P

IDS = [s.id for s in P.list_problems()]


def _texts(obj: object) -> list[str]:
    """Every string inside a pydantic model, list or dict."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [t for v in obj.values() for t in _texts(v)]
    if isinstance(obj, list | tuple):
        return [t for v in obj for t in _texts(v)]
    if hasattr(obj, "model_dump"):
        return _texts(obj.model_dump())
    return []


def _files(directory: Path) -> set[str]:
    return {p.stem for p in directory.glob("*.yaml")}


def test_collection_size_and_ids() -> None:
    assert len(IDS) >= 27
    assert len(IDS) == len(set(IDS))
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in IDS)


def test_parts_match_each_other() -> None:
    statements = _files(P.STATEMENTS_DIR)
    assert statements == _files(P.HINTS_DIR) == _files(P.SOLUTIONS_DIR) == set(IDS)


@pytest.mark.parametrize("pid", IDS)
def test_statement_validates_and_counts_agree(pid: str) -> None:
    st = P.problem_statement(pid)
    assert st.id == pid
    assert st.n_hints == P.hint_count(pid) >= 3
    assert st.n_references == len(P.problem_references(pid))
    assert st.questions and st.objective.strip() and st.setting.strip()
    assert st.assumptions, "a statement must state its assumptions"
    for a in st.assumptions:
        assert a.alternatives or a.id, "alternatives are optional but ids are required"
    assert st.generalizations, "every problem offers at least one modification"
    for g in st.generalizations:
        assert g.caution.strip()
    summary = next(s for s in P.list_problems() if s.id == pid)
    assert summary.n_hints == st.n_hints and "\n" not in summary.summary


@pytest.mark.parametrize("pid", IDS)
def test_statement_and_generalizations_contain_no_marker(pid: str) -> None:
    st = P.problem_statement(pid)
    summary = next(s for s in P.list_problems() if s.id == pid)
    text = _texts(st) + _texts(summary)
    for m in P.disclosure_markers(pid):
        for t in text:
            assert not m.search(t), f"{pid}: marker {m.pattern!r} found in the statement: {t[:100]}"


@pytest.mark.parametrize("pid", IDS)
def test_hints_respect_marker_levels(pid: str) -> None:
    markers = P.disclosure_markers(pid)
    total = P.problem_hint(pid, 1).total
    for k in range(1, total + 1):
        hint = P.problem_hint(pid, k)
        assert hint.level == k and hint.total == total
        for m in markers:
            if m.first_allowed == "solution" or m.first_allowed > k:
                assert not m.search(hint.text), f"{pid} hint {k} contains {m.pattern!r}"
    with pytest.raises(ValueError):
        P.problem_hint(pid, total + 1)
    with pytest.raises(ValueError):
        P.problem_hint(pid, 0)


@pytest.mark.parametrize("pid", IDS)
def test_solution_has_content_and_markers(pid: str) -> None:
    sol = P.problem_solution(pid)
    assert sol.summary and sol.key_results and sol.method
    assert sol.verified_by, "say how a key result can be checked with Minerva tools"
    refs = {r.id for r in P.problem_references(pid)}
    for src in sol.sources:
        assert src.reference in refs, (
            f"{pid}: source {src.reference} is not a reference of the problem"
        )
    assert P.disclosure_markers(pid), "every problem needs disclosure markers"


def test_references_exist_and_are_consistent() -> None:
    known = set(P._references())
    for pid in IDS:
        for rid in P._statement_file(pid).references:
            assert rid in known, f"{pid}: unknown reference {rid}"
    for ref in P._references().values():
        if not ref.verified:
            assert ref.locator is None
        assert ref.citation.strip()


def test_method_revealing_titles_are_flagged() -> None:
    revealing = re.compile(r"fractional|abel integral|\bAbel\b|laplace transform", re.IGNORECASE)
    flagged = [r for r in P._references().values() if r.reveals_method]
    assert flagged, "the bibliography must contain references whose titles reveal a method"
    for ref in P._references().values():
        title = ref.citation
        if revealing.search(title):
            assert ref.reveals_method, f"{ref.id}: its title reveals a method but it is not flagged"


def test_unreferenced_references_are_not_orphaned() -> None:
    used = {rid for pid in IDS for rid in P._statement_file(pid).references}
    assert used == set(P._references()) or used < set(P._references())
    # every reference should be used by at least one problem
    assert set(P._references()) - used == set()


def test_marker_validation_rejects_bad_patterns() -> None:
    with pytest.raises(ValueError):
        P.Marker(pattern="(", first_allowed=1)
    with pytest.raises(ValueError):
        P.Marker(pattern="x", first_allowed=0)
    assert P.Marker(pattern="x", first_allowed="solution").first_allowed == "solution"


def test_ids_must_be_safe() -> None:
    for bad in ("../x", "A", "a-b", "a b", ""):
        with pytest.raises(ValueError):
            P.problem_statement(bad)
    with pytest.raises(KeyError):
        P.problem_statement("no_such_problem")


def test_statement_path_never_opens_hints_or_solutions(monkeypatch: pytest.MonkeyPatch) -> None:
    P.clear_caches()
    touched: list[str] = []
    real_read_text = Path.read_text
    real_open = builtins.open
    real_path_open = Path.open

    def spy_read_text(self: Path, *a: object, **k: object) -> str:
        touched.append(str(self))
        return real_read_text(self, *a, **k)  # type: ignore[arg-type]

    def spy_open(file: object, *a: object, **k: object) -> io.IOBase:
        touched.append(str(file))
        return real_open(file, *a, **k)  # type: ignore[arg-type,no-any-return]

    def spy_path_open(self: Path, *a: object, **k: object) -> io.IOBase:
        touched.append(str(self))
        return real_path_open(self, *a, **k)  # type: ignore[arg-type,no-any-return]

    monkeypatch.setattr(Path, "read_text", spy_read_text)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(Path, "open", spy_path_open)
    try:
        listing = P.list_problems()
        P.problem_statement(listing[0].id)
        P.problem_statement(listing[-1].id)
    finally:
        monkeypatch.undo()
        P.clear_caches()
    assert touched, "the statement path should have read the statements directory"
    for t in touched:
        assert "/hints/" not in t and "/solutions/" not in t, t
        assert "/statements/" in t


def test_statement_model_has_no_solution_fields() -> None:
    fields = set(P.ProblemStatement.model_fields)
    assert not fields & {"solution", "hints", "markers", "references", "method", "key_results"}


# --- resolving the name a user used ---------------------------------------------------------------------
# Aliases are matching keys: they are never shown to a model or a user. A few of them are the very name of
# the answer (the catenary is the hanging chain's answer, the elastica the rod's): the user who says
# "catenary" asked for that problem by that name, so these, and only these, may carry a marker.
NAMES_THAT_ARE_MARKERS = {
    ("hanging_chain", "catenary"),
    ("hanging_chain", "catenary problem"),
    ("closed_orbits_central_force", "bertrand"),
    ("closed_orbits_central_force", "bertrand theorem"),
    ("closed_orbits_central_force", "bertrand problem"),
    ("elastic_rod_planar", "elastica"),
    ("elastic_rod_planar", "euler elastica"),
    ("elastic_rod_planar", "planar elastica"),
    ("elastic_rod_planar", "bernoulli elastica"),
    ("energy_independent_period_1d", "isochronous potential"),
    ("energy_independent_period_1d", "isochronous well"),
    ("energy_independent_period_1d", "isochronous wells"),
    ("energy_independent_period_1d", "isochronous oscillator"),
    ("energy_independent_period_1d", "isochronous oscillations"),
    ("energy_independent_period_1d", "isochronism"),
    ("fixed_energy_geodesics", "jacobi metric"),
    ("fixed_energy_geodesics", "maupertuis"),
    ("fixed_energy_geodesics", "maupertuis principle"),
    ("fixed_energy_geodesics", "jacobi maupertuis metric"),
    ("fixed_energy_geodesics", "jacobi maupertuis"),
    ("inverse_lagrangian_problem", "helmholtz conditions"),
    ("minimal_surface_two_rings", "minimal surface"),
    ("optimal_control_double_integrator", "bang bang control"),
    ("second_variation_minimality", "jacobi condition"),
    ("second_variation_minimality", "conjugate points"),
    ("spherical_potential_radial_period_energy_only", "isochrone"),
    ("spherical_potential_radial_period_energy_only", "isochrone potential"),
    ("spherical_potential_radial_period_energy_only", "isochrone model"),
    ("spherical_potential_radial_period_energy_only", "henon isochrone"),
    ("spherical_potential_radial_period_energy_only", "isochrone cluster"),
    ("tautochrone_classical", "huygens tautochrone"),
    ("tautochrone_classical", "huygens isochrone"),
    ("tautochrone_classical", "huygens problem"),
    ("brachistochrone_classical", "bernoulli brachistochrone"),
    ("brachistochrone_classical", "johann bernoulli brachistochrone"),
}


@pytest.mark.parametrize("pid", IDS)
def test_aliases_exist_and_carry_no_unlisted_marker(pid: str) -> None:
    aliases = P.problem_aliases(pid)
    assert aliases, "every problem has names"
    for a in aliases:
        assert a == a.lower()
        for m in P.disclosure_markers(pid):
            if m.search(a):
                assert (pid, a) in NAMES_THAT_ARE_MARKERS, (
                    f"{pid}: alias {a!r} matches {m.pattern!r}"
                )


def test_the_listed_marker_names_really_are_aliases() -> None:
    for pid, alias in NAMES_THAT_ARE_MARKERS:
        assert alias in P.problem_aliases(pid)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("tautochrone", "tautochrone_classical"),
        ("State the tautochrone problem", "tautochrone_classical"),
        ("the tautochrones", "tautochrone_classical"),
        ("Brachistochrone", "brachistochrone_classical"),
        ("the brachistochrone problem", "brachistochrone_classical"),
        ("Dido's problem", "dido_isoperimetric"),
        ("Dido\u2019s problem", "dido_isoperimetric"),
        ("the hanging-chain problem", "hanging_chain"),
        ("Bertrand's theorem", "closed_orbits_central_force"),
        ("Kepler orbits in Schwarzschild", "schwarzschild_equatorial_timelike"),
        ("the brachistochrone in an inverse-square field", "brachistochrone_inverse_square"),
        ("tautochrone in an inverse square central force", "tautochrone_inverse_square"),
        ("a brachistochrone on a surface with a speed field", "brachistochrone_on_manifold"),
        ("generalized brachistochrone", "brachistochrone_generalized"),
        ("tautochrone with a prescribed descent time", "tautochrone_prescribed_time"),
        ("geodesics on a torus", "geodesics_torus_of_revolution"),
        ("Hamilton-Jacobi equation for a central potential", "hamilton_jacobi_central"),
    ],
)
def test_names_resolve(name: str, expected: str) -> None:
    r = P.find_problem(name)
    assert r.match == expected and r.candidates == []


def test_every_id_and_title_resolves_to_its_problem() -> None:
    for s in P.list_problems():
        assert P.find_problem(s.id).match == s.id
        assert P.find_problem(s.title).match == s.id


def test_qualified_name_beats_the_bare_name() -> None:
    assert P.find_problem("tautochrone").match == "tautochrone_classical"
    assert P.find_problem("tautochrone inverse-square").match == "tautochrone_inverse_square"
    assert P.find_problem("tautochrone in an arbitrary potential").match == (
        "tautochrone_arbitrary_potential"
    )


def test_an_ambiguous_name_gives_only_its_candidates() -> None:
    r = P.find_problem("the isochrone")
    assert r.match is None
    assert {c.id for c in r.candidates} == {
        "tautochrone_classical",
        "spherical_potential_radial_period_energy_only",
    }
    r = P.find_problem("brachistochrone inverse square tautochrone")
    assert r.match is None
    assert {c.id for c in r.candidates} == {
        "brachistochrone_inverse_square",
        "tautochrone_inverse_square",
    }


def test_a_bare_name_with_an_unknown_qualifier_is_not_a_match() -> None:
    r = P.find_problem("the brachistochrone on a torus")
    assert r.match is None
    assert [c.id for c in r.candidates] == ["brachistochrone_classical"]


@pytest.mark.parametrize(
    "name",
    [
        "the fastest descent through a tunnel in the Earth",
        "traveling salesman problem",
        "the three body problem",
        "",
        "the",
    ],
)
def test_a_name_not_in_the_collection_resolves_to_nothing(name: str) -> None:
    r = P.find_problem(name)
    assert r.match is None and r.candidates == []


def test_find_problem_reads_statements_only(monkeypatch: pytest.MonkeyPatch) -> None:
    P.clear_caches()
    real_open = Path.read_text
    seen: list[str] = []

    def spy(self: Path, *a: object, **k: object) -> str:
        seen.append(str(self))
        return real_open(self, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", spy)
    P.find_problem("tautochrone")
    P.clear_caches()
    assert seen and all("/statements/" in p for p in seen)


def test_bertrand_markers_catch_the_answer_pair_not_one_force_law() -> None:
    markers = P.disclosure_markers("closed_orbits_central_force")

    def hit(text: str) -> bool:
        return any(m.search(text) for m in markers)

    assert not hit("Consider a $1/r$ potential and study its nearly circular orbits.")
    assert not hit("The oscillation is harmonic for small amplitudes.")
    assert not hit("Why must the effective potential $L^2/(2mr^2)$ have a minimum?")
    assert hit("only the Kepler 1/r and the harmonic r^2 potentials")
    assert hit("The answer is the inverse-square force and Hooke's law.")
    assert hit("Only the Kepler and Hooke laws close every orbit.")
    assert hit("This is Bertrand's theorem.")
