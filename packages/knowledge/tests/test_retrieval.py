from minerva_knowledge import KnowledgeBase, SearchQuery


def ids(kb: KnowledgeBase, **kw) -> list[str]:  # type: ignore[no-untyped-def]
    return [e.id for e in kb.search(SearchQuery(**kw))]


def test_text_search_finds_gaussian_first(kb: KnowledgeBase) -> None:
    assert ids(kb, text="gaussian integral")[0] == "int.gaussian"


def test_stemming_matches_exponential(kb: KnowledgeBase) -> None:
    assert "trig.euler" in ids(kb, text="euler exponentials")


def test_structural_features_retrieve_log_rules(kb: KnowledgeBase) -> None:
    found = ids(kb, features={"f:log"}, rules_only=True)
    assert {"log.product", "log.quotient", "log.power"} <= set(found)
    assert all(kb.get(i).rule is not None for i in found)  # type: ignore[union-attr]


def test_filters(kb: KnowledgeBase) -> None:
    assert all(
        kb.get(i).chapter == "physics.relativity" for i in ids(kb, chapter="physics.relativity")
    )  # type: ignore[union-attr]
    assert all(kb.get(i).kind == "series" for i in ids(kb, kind="series", limit=50))  # type: ignore[union-attr]


def test_hostile_query_text_is_harmless(kb: KnowledgeBase) -> None:
    for q in ['"; DROP TABLE entries; --', "NEAR(", "* OR 1=1", "'''", "a" * 5000]:
        ids(kb, text=q)  # must not raise
    assert ids(kb, text="") != []  # empty query lists entries


def test_no_match_for_nonsense(kb: KnowledgeBase) -> None:
    assert ids(kb, text="zzzzqqqq") == []


# --- queries made of common words must not be answered with entries that only share "of" -------


def test_a_query_with_one_real_word_and_filler_matches_nothing_irrelevant(
    kb: KnowledgeBase,
) -> None:
    # The handbook has nothing about the brachistochrone; "of" is in more than half of the entries.
    assert ids(kb, text="curve of fastest descent") == []
    assert ids(kb, text="brachistochrone") == []


def test_words_that_are_in_most_entries_are_not_a_query(kb: KnowledgeBase) -> None:
    assert ids(kb, text="of the") == []
    assert ids(kb, text="'''") == []  # nothing in it can be searched for


def test_a_title_or_keyword_match_is_enough_for_two_words(kb: KnowledgeBase) -> None:
    found = ids(kb, text="Kepler Lagrangian")
    assert "method.mech.euler_lagrange" in found  # Lagrangian is one of its keywords
    assert "series.basel" not in ids(kb, text="Kepler problem Lagrangian")


def test_three_words_need_two_of_them(kb: KnowledgeBase) -> None:
    assert ids(kb, text="Kepler problem Lagrangian") == []  # each entry matches only one word
    assert ids(kb, text="euler lagrange equations")[0].startswith("method.mech.euler_lagrange")


def test_a_single_word_that_is_common_is_still_a_query(kb: KnowledgeBase) -> None:
    assert ids(kb, text="derivative") != []
    assert ids(kb, text="variational")[0].startswith("method.mech.")


def test_filler_does_not_hide_the_real_words(kb: KnowledgeBase) -> None:
    assert ids(kb, text="the calculus of variations")[:3] == ids(kb, text="calculus variations")[:3]
    assert ids(kb, text="Basel problem") == ["series.basel"]


def test_structural_hits_are_kept_whatever_the_words_say(kb: KnowledgeBase) -> None:
    # Identity retrieval passes text and features: a rule that fits by structure is a candidate even
    # when none of the words matches it.
    with_features = [e.id for e in kb.candidate_rules({"f:log"}, text="zzzz of the", limit=50)]
    assert {"log.product", "log.quotient", "log.power"} <= set(with_features)
    assert kb.candidate_rules(set(), text="of the") == []


# --- text-search benchmark: questions that once found nothing --------------------------------------


def test_search_cases_find_their_entry_within_the_rank(kb: KnowledgeBase) -> None:
    from minerva_knowledge.benchmark import load_search_cases, run_search_benchmark

    cases = load_search_cases()
    assert len({c.id for c in cases}) == len(cases)
    assert all(kb.get(c.expect) is not None for c in cases), "a case names an unknown entry"
    failed = [
        f"{r.case.id}: rank {r.rank} > {r.case.max_rank} ({r.hits[:5]})"
        for r in run_search_benchmark(kb, cases)
        if not r.passed
    ]
    assert not failed, "\n".join(failed)


def test_a_missing_entry_is_reported_absent_not_ranked(kb: KnowledgeBase) -> None:
    from minerva_knowledge.benchmark import SearchCase, run_search_benchmark

    case = SearchCase(id="x", query="mutual information", expect="no.such_entry")
    [result] = run_search_benchmark(kb, [case])
    assert result.rank is None and not result.passed


# --- a name the stemmer turns into a common word is searched as written ------------------------


def _stated(entry_id: str, title: str, notes: str, keywords: list[str] | None = None):  # type: ignore[no-untyped-def]
    from minerva_knowledge.models import Entry

    return Entry(
        id=entry_id,
        title=title,
        kind="identity",
        chapter="test.chapter",
        verification="stated",
        statement_latex="a = b",
        notes=notes,
        keywords=keywords or [],
    )


def _corpus():  # type: ignore[no-untyped-def]
    # "is" is in a third of the entries (so the stem of "Ising" is common); "Ising" itself is in the
    # title or keywords of one entry and in the notes of another.
    filler = [
        _stated(
            f"test.filler_{i}", f"Filler {i} topic{i}", "this is on the list" if i % 2 else "plain"
        )
        for i in range(60)
    ]
    ising = _stated(
        "statmech.ising_energy", "Ising model energy on a graph", "Sum over edges.", ["ising"]
    )
    potts = _stated(
        "statmech.potts_energy",
        "Potts model energy on a graph",
        "It is a generalisation of the Ising model and the Ising energy.",
    )
    return [*filler, ising, potts]


def test_a_name_the_stemmer_makes_common_is_searched_unstemmed() -> None:
    from minerva_knowledge.kb import Fts5Retriever

    retriever = Fts5Retriever(_corpus())
    assert len(retriever._word_ids("ising")[0]) > 0.25 * retriever._count  # "ising" -> "is"
    assert "=ising" in retriever._content_words("Ising model energy on a graph")
    hits = retriever.search(SearchQuery(text="Ising model energy on a graph"))
    assert hits[0].entry_id == "statmech.ising_energy"
    assert [h.entry_id for h in retriever.search(SearchQuery(text="Ising"))] == [
        "statmech.ising_energy"
    ]


def test_genuinely_common_words_are_still_no_query() -> None:
    from minerva_knowledge.kb import Fts5Retriever

    retriever = Fts5Retriever(_corpus())
    assert retriever.search(SearchQuery(text="is on")) == []
    assert retriever.search(SearchQuery(text="is on this")) == []
    # the unstemmed form is no way back in when it is common too
    assert not any(w.startswith("=") for w in retriever._content_words("is on"))
