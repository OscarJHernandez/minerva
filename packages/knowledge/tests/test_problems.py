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
