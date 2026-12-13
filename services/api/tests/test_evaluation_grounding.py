"""Answer-level grounding metrics (`agent/evaluation/grounding.py`) and the grounding suite.

Every rule has a case that satisfies it and a wrong twin that must not: a reply that quotes an entry the turn did
NOT retrieve is not context use, a contradicted formula lowers faithfulness, a formula attributed to an entry that
is not its statement is misattributed. The suite itself is pinned like the other frozen suites, its judgements
are checked against the retrieval benchmark's, and the offline report is checked against the committed one.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from minerva_api.agent.evaluation import grounding as g
from minerva_api.agent.evaluation import grounding_offline as offline
from minerva_api.agent.evaluation.cases import (
    GroundingSpec,
    cases_digest,
    load_suite,
)
from minerva_api.agent.evaluation.report import build_document, compare, render_markdown
from minerva_api.agent.evaluation.retrievers import RetrieverError, build, using
from minerva_api.agent.evaluation.runner import run_case
from minerva_api.agent.loop import AgentLimits
from minerva_api.agent.tools import ToolContext
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase
from minerva_knowledge import retrieval_benchmark as rb

ROOT = Path(__file__).resolve().parents[3]

CASES_DIGEST = "d46641940736"
PROMPTS_DIGEST = "bdc1e453e90d"

A = r"\sin^{2} x + \cos^{2} x = 1"
B = r"e^{i \pi} + 1 = 0"
C = r"\int_{0}^{\infty} e^{-x^{2}} \, dx = \frac{\sqrt{\pi}}{2}"
D = r"\sin 2 x = 2 \sin x \cos x"

CATALOG = g.Catalog(
    {
        "trig.pythagorean": g.EntryText("Pythagorean identity", A),
        "euler.formula": g.EntryText("Euler identity", B),
        "int.gaussian": g.EntryText("Gaussian integral", C),
        "trig.double_sin": g.EntryText("Sine", D),
    }
)


def search_card(*ids: str) -> dict[str, Any]:
    entries = [
        {
            "id": i,
            "title": CATALOG.entries[i].title,
            "statement_latex": CATALOG.entries[i].statement,
        }
        for i in ids
    ]
    return {
        "kind": "card",
        "card": {"tool": "search_handbook", "data": {"query": "q", "entries": entries}},
    }


def get_card(entry_id: str) -> dict[str, Any]:
    e = CATALOG.entries[entry_id]
    return {
        "kind": "card",
        "card": {
            "tool": "get_entry",
            "data": {"id": entry_id, "title": e.title, "statement_latex": e.statement},
        },
    }


def text(*segments: tuple[str, str, str | None]) -> dict[str, Any]:
    return {
        "kind": "text",
        "segments": [
            {"type": t, "value": v, "status": s, "note": None, "number": None}
            for t, v, s in segments
        ],
    }


def reply(*blocks: dict[str, Any], body: str = "") -> dict[str, Any]:
    return {"text": body, "blocks": list(blocks)}


def shown(statement: str, status: str | None = "from_tool", lead: str = "") -> dict[str, Any]:
    return text(("text", lead, None), ("display_math", statement, status))


SEARCH = [("search_handbook", {"query": "x"})]
SPEC = GroundingSpec(
    query_id="q1", query_text="x", entries={"trig.pythagorean": 3, "euler.formula": 1}
)


def measured(
    final: dict[str, Any], calls: list[Any] = SEARCH, spec: GroundingSpec | None = SPEC
) -> g.GroundingRecord:
    rec = g.measure(final, calls, CATALOG, spec)
    assert rec is not None
    return rec


# ------------------------------------------------------------------------------------ retrieval
def test_the_rank_of_the_first_relevant_entry_is_the_best_of_the_searches() -> None:
    rec = measured(
        reply(search_card("int.gaussian", "trig.double_sin", "trig.pythagorean"), shown(A)),
    )
    assert rec.hit and rec.first_rank == 3 and rec.relevant_found == 1 and rec.relevant_total == 1
    assert rec.reciprocal_rank == pytest.approx(1 / 3)
    two = measured(
        reply(
            search_card("int.gaussian", "trig.pythagorean"),
            search_card("trig.pythagorean"),
            shown(A),
        ),
        calls=SEARCH * 2,
    )
    assert two.first_rank == 1 and two.searches == 2


def test_a_grade_one_entry_is_not_relevant_and_a_miss_has_no_rank() -> None:
    rec = measured(reply(search_card("euler.formula", "int.gaussian"), shown(B)))
    assert not rec.hit and rec.first_rank is None and rec.reciprocal_rank == 0.0
    assert not rec.grounded


def test_a_turn_with_no_lookup_and_no_spec_has_no_record_but_a_spec_makes_one() -> None:
    assert g.measure(reply(shown(A)), [], CATALOG, None) is None
    rec = g.measure(reply(shown(A)), [], CATALOG, SPEC)
    assert rec is not None and rec.judged and not rec.hit and not rec.searched


def test_get_entry_counts_as_context_but_not_as_a_search_result() -> None:
    rec = measured(
        reply(get_card("trig.pythagorean"), shown(A)), calls=[("get_entry", {"id": "x"})]
    )
    assert not rec.hit and rec.fetched == ["trig.pythagorean"]
    assert "formula" in rec.used["trig.pythagorean"]


# ---------------------------------------------------------------------------------- context use
def test_quoting_a_retrieved_statement_is_use_and_grounds_the_turn() -> None:
    rec = measured(reply(search_card("trig.pythagorean", "int.gaussian"), shown(A)))
    assert rec.used == {"trig.pythagorean": ["formula"]}
    assert rec.relevant_used == ["trig.pythagorean"] and not rec.ignored
    assert rec.faithful and rec.grounded


def test_a_statement_written_with_other_spacing_is_still_a_quotation() -> None:
    spaced = r"\sin^{2}x+\cos^{2}x=1"
    rec = measured(reply(search_card("trig.pythagorean"), shown(spaced)))
    assert rec.used_relevant


def test_wrong_twin_quoting_an_entry_that_was_not_retrieved_is_not_context_use() -> None:
    # The reply quotes Euler's identity, a handbook entry the searches never returned.
    rec = measured(reply(search_card("trig.pythagorean", "int.gaussian"), shown(B)))
    assert rec.used == {} and rec.unretrieved_quoted == ["euler.formula"]
    assert rec.ignored and not rec.grounded


def test_wrong_twin_naming_an_unretrieved_id_is_counted_apart() -> None:
    rec = measured(
        reply(search_card("int.gaussian"), body="See int.gaussian and also euler.formula.")
    )
    assert rec.used == {"int.gaussian": ["id"]} and rec.unretrieved_quoted == ["euler.formula"]


def test_a_relevant_entry_retrieved_and_not_used_is_ignored_not_used() -> None:
    rec = measured(reply(search_card("trig.pythagorean"), body="Something else entirely."))
    assert rec.relevant_ignored == ["trig.pythagorean"] and rec.ignored and not rec.used_relevant
    assert not rec.grounded


def test_naming_the_id_or_the_title_is_use_by_a_named_rule() -> None:
    by_id = measured(
        reply(search_card("trig.pythagorean"), body="This is trig.pythagorean, as stored.")
    )
    assert by_id.used["trig.pythagorean"] == ["id"]
    by_title = measured(
        reply(search_card("trig.pythagorean"), body="the PYTHAGOREAN   identity holds")
    )
    assert by_title.used["trig.pythagorean"] == ["title"]


def test_a_one_word_title_and_a_substring_of_an_id_are_not_use() -> None:
    # "Sine" is one word; "trig.double_sin" in "trig.double_sine" is not the id.
    rec = g.measure(
        reply(search_card("trig.double_sin"), body="The sine is odd; see trig.double_sine."),
        SEARCH,
        CATALOG,
    )
    assert rec is not None and rec.used == {}


def test_a_later_tool_call_that_carries_the_statement_is_use() -> None:
    calls = [("search_handbook", {"query": "x"}), ("simplify", {"latex": A})]
    rec = measured(reply(search_card("trig.pythagorean"), body="done"), calls=calls)
    assert rec.used == {"trig.pythagorean": ["later_call"]}
    # a repeated lookup is not a use, and neither is a call that only mentions part of it
    again = measured(
        reply(search_card("trig.pythagorean"), body="done"),
        calls=[("search_handbook", {"query": "x"}), ("get_entry", {"id": A})],
    )
    assert again.used == {}
    part = measured(
        reply(search_card("trig.pythagorean"), body="done"),
        calls=[("search_handbook", {"query": "x"}), ("simplify", {"latex": r"\sin^{2} x"})],
    )
    assert part.used == {}


def test_a_formula_too_short_to_be_a_quotation_is_never_use() -> None:
    tiny = g.Catalog({"a.b": g.EntryText("Tiny", "x=1")})
    card = {
        "kind": "card",
        "card": {
            "tool": "search_handbook",
            "data": {"entries": [{"id": "a.b", "title": "Tiny", "statement_latex": "x=1"}]},
        },
    }
    rec = g.measure(reply(card, shown("x=1")), SEARCH, tiny)
    assert rec is not None and rec.used == {}


# ----------------------------------------------------------------------------- faithfulness
def test_marks_are_counted_and_unchecked_is_not_unfaithful() -> None:
    rec = measured(
        reply(
            search_card("trig.pythagorean"),
            text(
                ("text", "Using it:", None),
                ("display_math", A, "from_tool"),
                ("math", r"y = 3 x + 1", "unchecked"),
                ("math", "x", None),
            ),
        )
    )
    assert (rec.formulas, rec.sourced, rec.unchecked, rec.contradicted) == (2, 1, 1, 0)
    assert rec.faithful and rec.grounded


def test_wrong_twin_a_contradicted_formula_lowers_faithfulness() -> None:
    good = measured(reply(search_card("trig.pythagorean"), shown(A)))
    bad = measured(
        reply(
            search_card("trig.pythagorean"),
            shown(A),
            text(("math", r"\sin^{2} x + \cos^{2} x = 2", "contradicted")),
        )
    )
    assert good.faithful and good.grounded
    assert bad.contradicted == 1 and not bad.faithful and not bad.grounded
    # the quotation is still seen as use: faithfulness and use are separate measures
    assert bad.used_relevant


def test_a_formula_attributed_to_the_handbook_must_be_its_statement() -> None:
    right = measured(
        reply(
            search_card("trig.pythagorean"), shown(A, lead="By handbook entry trig.pythagorean: ")
        )
    )
    assert (right.attributed, right.misattributed) == (1, 0)
    # wrong twin: the same lead-in over another statement the turn retrieved
    wrong = measured(
        reply(
            search_card("trig.pythagorean", "int.gaussian"),
            shown(C, lead="By handbook entry trig.pythagorean: "),
        )
    )
    assert (wrong.attributed, wrong.misattributed) == (1, 1) and not wrong.faithful


def test_a_formula_attributed_by_title_and_one_that_names_nothing() -> None:
    by_title = measured(
        reply(
            search_card("trig.pythagorean"),
            shown(A, lead="The Pythagorean identity from the handbook says: "),
        )
    )
    assert by_title.misattributed == 0
    unnamed_ok = measured(
        reply(search_card("trig.pythagorean"), shown(A, lead="The handbook says: "))
    )
    assert unnamed_ok.attributed == 1 and unnamed_ok.misattributed == 0
    # a statement of an entry that was not retrieved, or an invented one, is not what the handbook returned
    unretrieved = measured(
        reply(search_card("trig.pythagorean"), shown(B, lead="The handbook says: "))
    )
    invented = measured(
        reply(search_card("trig.pythagorean"), shown(r"a = b + c", lead="The handbook says: "))
    )
    assert unretrieved.misattributed == 1 and invented.misattributed == 1


def test_a_formula_without_a_handbook_lead_in_is_not_an_attribution() -> None:
    rec = measured(reply(search_card("trig.pythagorean"), shown(r"a = b + c", lead="So we get: ")))
    assert rec.attributed == 0 and rec.misattributed == 0 and rec.faithful


def test_only_the_last_clause_before_the_formula_attributes_it() -> None:
    rec = measured(
        reply(
            search_card("trig.pythagorean"),
            shown(A, lead="The handbook has several entries. Here is the one I used: "),
        )
    )
    assert rec.attributed == 0


# ------------------------------------------------------------------------------------ records
def test_a_record_holds_ids_counts_and_booleans_and_no_text() -> None:
    final = reply(
        search_card("trig.pythagorean", "int.gaussian"),
        shown(A, lead="By handbook entry trig.pythagorean: "),
        body="a reply that must not be stored in the record",
    )
    dump = json.dumps(measured(final).model_dump(mode="json"))
    for forbidden in (r"\sin", "Pythagorean", "must not be stored", "query"):
        assert forbidden not in dump

    def leaves(value: Any) -> list[Any]:
        if isinstance(value, dict):
            return [x for v in value.values() for x in leaves(v)]
        if isinstance(value, list):
            return [x for v in value for x in leaves(v)]
        return [value]

    record = measured(final).model_dump(mode="json")
    for leaf in leaves(record):
        assert isinstance(leaf, (str, int, bool, type(None)))
        # strings are entry ids or rule names only
        assert not isinstance(leaf, str) or leaf in CATALOG.entries or leaf in g.RULES


def test_the_record_adds_no_trace_event_field() -> None:
    # The record is derived from the stored message at evaluation time: nothing new is logged, so the log
    # allow-list (test_tracing.py) has nothing to widen. Pin that the module never touches the tracer.
    source = Path(g.__file__).read_text(encoding="utf-8")
    for word in ("tracing", "get_logger", "structlog", "print("):
        assert word not in source


def test_summarise_counts_and_rates() -> None:
    hit_used = measured(reply(search_card("trig.pythagorean"), shown(A)))
    hit_ignored = measured(reply(search_card("trig.pythagorean"), body="no"))
    miss = measured(reply(search_card("int.gaussian"), shown(C)))
    s = g.summarise([hit_used, hit_ignored, miss, None])
    assert s is not None
    assert (s["turns"], s["judged_turns"], s["hit"]) == (3, 3, 2)
    assert (s["used_relevant"], s["ignored"], s["grounded"]) == (1, 1, 1)
    assert s["hit_rate"] == pytest.approx(2 / 3) and s["mrr"] == pytest.approx(2 / 3)
    assert s["used_rate_given_context"] == pytest.approx(1 / 2)
    assert g.summarise([None]) is None
    assert "Handbook grounding" in "\n".join(g.markdown_section(s))
    assert g.markdown_section(None) == []


# --------------------------------------------------------------------------------- comparison
def _rows(outcomes: dict[str, tuple[bool, bool]]) -> list[dict[str, Any]]:
    """Result rows with a record per case: (retrieved a relevant entry, replied with it)."""
    rows = []
    for case, (hit, used) in outcomes.items():
        final = (
            reply(search_card("trig.pythagorean"), shown(A) if used else text(("text", "no", None)))
            if hit
            else reply(search_card("int.gaussian"), shown(C))
        )
        rows.append({"case_id": case, "grounding": measured(final).model_dump(mode="json")})
    return rows


def test_paired_comparison_words_better_worse_and_no_detectable_difference() -> None:
    ids = [f"c{i}" for i in range(20)]
    weak = _rows({c: (False, False) for c in ids})
    strong = _rows({c: (True, True) for c in ids})
    up = g.paired(weak, strong)
    assert up is not None and up["cases"] == 20
    by = {m["metric"]: m for m in up["metrics"]}
    assert by["grounded"]["verdict"] == "better" and by["hit"]["difference"] == pytest.approx(1.0)
    assert (
        up["mcnemar"]["gained"] == 20
        and up["mcnemar"]["lost"] == 0
        and up["mcnemar"]["p_value"] < 0.001
    )
    down = g.paired(strong, weak)
    assert (
        down is not None
        and {m["metric"]: m for m in down["metrics"]}["grounded"]["verdict"] == "worse"
    )
    same = g.paired(strong, strong)
    assert same is not None and all(
        m["verdict"] == "no detectable difference" for m in same["metrics"]
    )
    assert same["mcnemar"]["verdict"] == "no detectable difference"


def test_paired_comparison_uses_only_shared_judged_cases_and_averages_repeats() -> None:
    a = _rows({"x": (True, True), "y": (True, True)})
    b = _rows({"y": (False, False), "z": (True, True)}) + _rows({"y": (True, True)})
    data = g.paired(a, b)
    assert data is not None and data["cases"] == 1 and data["repeats"] == 2
    assert g.paired(_rows({"x": (True, True)}), _rows({"z": (True, True)})) is None
    assert g.compare_lines(_rows({"x": (True, True)}), _rows({"z": (True, True)})) == []
    lines = "\n".join(g.compare_lines(a, b))
    assert "paired by case" in lines and "McNemar" in lines


# -------------------------------------------------------------------------------- the suite
def _prompts_digest() -> str:
    cases = load_suite("grounding")
    blob = "\n".join(json.dumps([c.prompt, [f.prompt for f in c.followups]]) for c in cases)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def test_the_grounding_prompts_and_cases_are_pinned() -> None:
    assert _prompts_digest() == PROMPTS_DIGEST
    assert cases_digest(load_suite("grounding")) == CASES_DIGEST


def test_the_grounding_suite_is_in_no_other_suite() -> None:
    ids = {c.id for c in load_suite("grounding")}
    assert len(ids) >= 30
    for other in ("core", "reliability", "all", "heldout", "heldout2", "probe", "explore", "scope"):
        assert not ids & {c.id for c in load_suite(other)}, other


def test_every_grounding_case_has_a_source_a_reference_and_a_spec() -> None:
    for case in load_suite("grounding"):
        assert case.id.startswith("gr-") and case.source.strip()
        assert case.reference is not None and case.expected_tool == "search_handbook"
        assert case.grounding is not None and case.grounding.relevant


def test_the_specs_are_the_retrieval_benchmarks_own_judgements_for_held_out_queries() -> None:
    kb = KnowledgeBase.load()
    data = rb.load_full_dataset([e.id for e in kb.entries])
    queries = {q.id: q for q in data.queries}
    targets = []
    for case in load_suite("grounding"):
        spec = case.grounding
        assert spec is not None
        q = queries[spec.query_id]
        assert q.split == "heldout" and q.text == spec.query_text
        assert dict(data.qrels[spec.query_id]) == spec.entries
        assert 3 in spec.entries.values()
        targets.append(sorted(e for e, grade in spec.entries.items() if grade == 3)[0])
    assert len(set(targets)) == len(targets)  # one case per entry


def test_the_case_file_is_what_the_seed_gives() -> None:
    spec = importlib.util.spec_from_file_location(
        "make_grounding_cases", ROOT / "scripts/make_grounding_cases.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUT.read_text(encoding="utf-8") == module.render(module.build())


def test_a_spec_needs_a_relevant_entry_and_valid_grades() -> None:
    with pytest.raises(ValueError):
        GroundingSpec(query_id="q", query_text="t", entries={"a": 1})
    with pytest.raises(ValueError):
        GroundingSpec(query_id="q", query_text="t", entries={"a": 4})


def test_the_other_suites_digests_do_not_see_the_grounding_field() -> None:
    # The pinned digests of test_evaluation_probe.py and test_evaluation_heldout2.py are the real guard; this one
    # states the mechanism: an unset spec is left out of a case's digest.
    case = load_suite("core")[0]
    assert case.grounding is None
    assert (
        "grounding"
        in __import__("minerva_api.agent.evaluation.cases", fromlist=["x"])._RELIABILITY_FIELDS
    )


# ------------------------------------------------------------------------ through the real loop
@pytest.fixture(scope="module")
def ctx() -> ToolContext:
    return ToolContext(
        engine=Engine(Limits(timeout_seconds=60, max_concurrency=2)), kb=KnowledgeBase.load()
    )


def test_the_stand_in_through_the_real_loop_records_a_grounded_keyword_case(
    ctx: ToolContext,
) -> None:
    case = next(c for c in load_suite("grounding") if "(keyword)" in c.source)
    result = asyncio.run(
        run_case(
            offline.StandIn(case.grounding.query_text),
            ctx,
            case,
            AgentLimits(max_steps=6, max_seconds=60),
        )  # type: ignore[union-attr]
    )
    rec = result.grounding
    assert rec is not None and rec.searched and rec.judged
    assert rec.hit and rec.faithful
    # the reply was marked by the claim checker, which is what makes the quotation `sourced`
    assert rec.sourced >= 1 and rec.contradicted == 0
    dump = json.dumps(rec.model_dump(mode="json"))
    assert case.grounding.query_text not in dump  # type: ignore[union-attr]


def test_a_report_with_grounding_renders_and_compares(ctx: ToolContext) -> None:
    cases = load_suite("grounding")[:6]
    docs = {}
    for name in ("fts5", "hybrid-hashing"):
        retriever, info = build(name, ctx.kb)
        with using(ctx.kb, retriever):
            results = [
                asyncio.run(
                    run_case(
                        offline.StandIn(c.grounding.query_text),
                        ctx,
                        c,
                        AgentLimits(max_steps=6, max_seconds=60),
                    )  # type: ignore[union-attr]
                )
                for c in cases
            ]
        meta = {"label": name, "cases_digest": cases_digest(cases), "retriever": info}
        docs[name] = build_document(meta, {"stand-in": results})
    text_md = render_markdown(docs["fts5"])
    assert "### Handbook grounding" in text_md and "Handbook retriever: fts5" in text_md
    out = compare(docs["fts5"], docs["hybrid-hashing"])
    assert "Handbook grounding, paired by case" in out
    assert (
        "retriever" in out and "hybrid-hashing" in out
    )  # the configuration row says the retriever differs
    assert "evaluation only" in render_markdown(docs["hybrid-hashing"])
    assert ctx.kb.retriever is not None


def test_using_puts_the_retriever_back_even_when_the_block_fails(ctx: ToolContext) -> None:
    before = ctx.kb.retriever
    retriever, _ = build("hybrid-hashing", ctx.kb)
    with pytest.raises(RuntimeError), using(ctx.kb, retriever):
        assert ctx.kb.retriever is retriever
        raise RuntimeError("boom")
    assert ctx.kb.retriever is before


def test_hybrid_embed_needs_a_model_and_a_host_and_never_records_an_address(
    ctx: ToolContext,
) -> None:
    with pytest.raises(RetrieverError):
        build("hybrid-embed", ctx.kb)
    with pytest.raises(RetrieverError):
        build("nonsense", ctx.kb)
    # An unreachable host degrades to lexical answers and says so; the description holds the model name only.
    retriever, info = build(
        "hybrid-embed",
        ctx.kb,
        embed_base_url="http://127.0.0.1:9",
        embed_model="some-embed",
        embed_timeout=1.0,
    )
    assert info["embed_model"] == "some-embed" and "127.0.0.1" not in json.dumps(info)
    assert "unavailable" in info["note"]
    assert retriever is not None


# ---------------------------------------------------------------------------- the offline report
def test_the_committed_offline_report_is_what_the_code_produces(ctx: ToolContext) -> None:
    report = offline.run(ctx)
    stored = json.loads(
        (ROOT / "docs/benchmarks/grounding-offline.json").read_text(encoding="utf-8")
    )
    assert json.loads(json.dumps(report)) == stored
    assert (ROOT / "docs/benchmarks/grounding-offline.md").read_text(
        encoding="utf-8"
    ) == offline.markdown(report)


def test_the_offline_report_says_the_model_is_a_script_and_holds_no_text(ctx: ToolContext) -> None:
    md = (ROOT / "docs/benchmarks/grounding-offline.md").read_text(encoding="utf-8")
    assert "not a language model" in md and "a script" in md
    raw = (ROOT / "docs/benchmarks/grounding-offline.json").read_text(encoding="utf-8")
    for case in load_suite("grounding"):
        assert case.prompt not in raw
        assert case.grounding is not None and case.grounding.query_text not in raw
    stored = json.loads(raw)
    assert set(stored["retrievers"]) == {"fts5", "hybrid-hashing"}
    assert stored["comparison"]["paired"]["cases"] == stored["cases"]
    # the machinery works: every metric has a verdict from the closed vocabulary
    for m in stored["comparison"]["paired"]["metrics"]:
        assert m["verdict"] in ("better", "worse", "no detectable difference")
