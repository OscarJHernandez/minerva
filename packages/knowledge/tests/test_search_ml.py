from pathlib import Path

import pytest
import yaml
from minerva_knowledge import KnowledgeBase, SearchQuery

_FILE = (
    Path(__file__).parents[1]
    / "src"
    / "minerva_knowledge"
    / "data"
    / "benchmark"
    / "search_cases_ml.yaml"
)
CASES = yaml.safe_load(_FILE.read_text())


def test_there_are_enough_cases() -> None:
    assert len(CASES) >= 12


@pytest.mark.parametrize("case", CASES, ids=[c["query"] for c in CASES])
def test_ml_query_finds_its_entry(kb: KnowledgeBase, case: dict[str, object]) -> None:
    ids = [e.id for e in kb.search(SearchQuery(text=str(case["query"]), limit=20))]
    assert case["expect"] in ids, ids
    assert ids.index(str(case["expect"])) + 1 <= int(str(case["max_rank"])), ids
