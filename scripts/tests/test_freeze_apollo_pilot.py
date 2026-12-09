"""Contract tests for the frozen draw, using a local simulated Apollo view."""

import csv
import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "freeze_apollo_pilot.py"
SPEC = importlib.util.spec_from_file_location("freeze_apollo_pilot", SCRIPT)
assert SPEC and SPEC.loader
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)

BASE = "https://example.test/books-api"
VERSION = "pool-version"


def image(problem_id):
    return pilot.PNG_SIGNATURE + problem_id.encode()


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    books = [
        {
            "Book_name": f"{stratum} title {number}",
            "hash_id": str(index * 10 + number),
            "Book_category": "Probability" if stratum == "statistics" else stratum.title(),
        }
        for index, stratum in enumerate(pilot.STRATA, start=1)
        for number in range(1, 7)
    ]
    books[1]["Book_name"] = " PHYSICS   Title 1 "
    books[3]["Book_name"] = "  physics   title 4 "
    old = Path("old.jsonl")
    old.write_text(
        json.dumps({"id": "problems-api:11/1", "meta": {}})
        + "\n"
        + json.dumps({"id": "old:second", "meta": {"book_title": "Physics Title 4"}})
        + "\n",
        encoding="utf-8",
    )
    catalog = Path("catalog.csv")
    write_catalog(catalog, books)
    return books, catalog, old


def write_catalog(catalog, books):
    with catalog.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(books[0]))
        writer.writeheader()
        writer.writerows(books)


def transport(books, *, too_small=(), missing=(), mutated=None):
    catalog = {book["hash_id"]: book for book in books}
    calls = []

    def handler(request):
        calls.append(request)
        params = request.url.params
        route = request.url.path.removeprefix("/books-api/api/problems")
        if not route:
            return httpx.Response(200, json={"pool_version": VERSION})
        assert params["pool_version"] == VERSION
        if route == "/random":
            book = catalog[params["book"]]
            assert params["count"] == "2"
            assert params["category"] == book["Book_category"]
            assert params["subject"] == pilot.category_slug(book["Book_category"])
            count = 1 if params["book"] in too_small else 2
            problems = []
            for number in range(1, count + 1):
                problem_id = f"{params['book']}/{number}"
                problems.append(
                    {
                        "id": problem_id,
                        "subject": params["subject"].replace("-", " ").title(),
                        "subtopic": "Hypothesis testing"
                        if number == 1
                        else "Conditional probability",
                        "difficulty": 3,
                        "concepts": [],
                        "image_url": f"/books-api/api/problems/{problem_id}/image.png",
                        "image_sha256": hashlib.sha256(image(problem_id)).hexdigest(),
                        "book": {
                            "hash": params["book"],
                            "title": book["Book_name"],
                            "category": params["category"],
                            "citation": book["Book_name"],
                        },
                    }
                )
            doc = {"pool_version": VERSION, "problems": problems, "pool_size": count}
            if mutated:
                mutated(doc)
            return httpx.Response(200, json=doc)
        problem_id = route.lstrip("/").removesuffix("/image.png")
        if problem_id in missing:
            return httpx.Response(404)
        return httpx.Response(200, content=image(problem_id))

    return httpx.MockTransport(handler), calls


def test_reproducibility_and_globally_new_books(sample):
    books, catalog, old = sample
    mock, calls = transport(books)
    with httpx.Client(transport=mock) as client:
        manifest = pilot.freeze(client, BASE, catalog, old, Path("qa-runs/first"))
        write_catalog(catalog, list(reversed(books)))
        rerun = pilot.freeze(client, BASE, catalog, old, Path("qa-runs/second"))

    assert manifest["expected_problem_count"] == manifest["frozen_problem_count"] == 30
    assert manifest["shortfalls"] == []
    assert len(manifest["strata"]) == 5
    assert manifest["strata"] == rerun["strata"]
    frozen = Path("qa-runs/first/problems.jsonl").read_bytes()
    assert manifest["problems_sha256"] == hashlib.sha256(frozen).hexdigest()
    assert frozen == Path("qa-runs/second/problems.jsonl").read_bytes()
    problems = [pilot.Problem.from_json(json.loads(line)) for line in frozen.splitlines()]
    assert len({p.meta["book_hash"] for p in problems}) == 15
    assert len({p.meta["image_sha256"] for p in problems}) == 30
    assert {p.meta["book_hash"] for p in problems if p.subject == "physics"}.isdisjoint(
        {"11", "12", "14"}
    )
    assert {p.meta["topic_screening"]["status"] for p in problems if p.subject == "statistics"} == {
        "supported",
        "mislabeled",
    }
    assert calls[-1].url.params["pool_version"] == VERSION


def test_shortfalls_keep_selected_books_and_do_not_substitute_images(sample):
    books, catalog, old = sample
    mock, _ = transport(books, too_small={"13", "15"}, missing={"16/1"})
    with httpx.Client(transport=mock) as client:
        manifest = pilot.freeze(client, BASE, catalog, old, Path("qa-runs/short"))
    physics = manifest["strata"]["physics"]
    assert [b["hash"] for b in physics["books"]] == ["16"]
    assert {
        b["hash"] for b in physics["attempts"] if b["status"] == "too_few_drawable_records"
    } == {"13", "15"}
    assert manifest["frozen_problem_count"] == 25
    assert {s["reason"] for s in manifest["shortfalls"]} == {
        "image_http_404",
        "too_few_eligible_books",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("image_url", "https://other.example.test/image.png", "unexpected image URL"),
        ("subject", "wrong", "violated its subject"),
        ("category", "wrong", "violated its subject"),
        ("pool_version", "other", "different pool version"),
    ],
)
def test_invalid_response_cannot_create_output_or_forward_credentials(
    sample, field, value, message
):
    books, catalog, old = sample

    def mutate(doc):
        target = doc if field == "pool_version" else doc["problems"][0]
        if field == "category":
            target = target["book"]
        target[field] = value

    mock, calls = transport(books, mutated=mutate)
    output = Path("qa-runs/refused")
    with (
        httpx.Client(transport=mock, headers={"CF-Access-Client-Secret": "test-key"}) as client,
        pytest.raises(pilot.FreezeError, match=message),
    ):
        pilot.freeze(client, BASE, catalog, old, output)
    assert not output.exists()
    assert all(request.url.host == "example.test" for request in calls)


def test_wrong_image_hash_is_retained_as_unavailable(sample):
    books, catalog, old = sample

    def mutate(doc):
        doc["problems"][0]["image_sha256"] = "0" * 64

    mock, _ = transport(books, mutated=mutate)
    with httpx.Client(transport=mock) as client:
        manifest = pilot.freeze(client, BASE, catalog, old, Path("qa-runs/wrong-image"))
    assert manifest["frozen_problem_count"] == 15
    assert {s["reason"] for s in manifest["shortfalls"]} == {"image_integrity_failure"}


def test_extraction_flags_require_a_pass_and_an_extracted_book(sample):
    books, catalog, old = sample
    extracted = Path("extracted.csv")
    extracted.write_text(
        "Book,Book_hash,Extracted,Quality Check\n"
        "Same title as old,11,TRUE,pass\n"
        "Selected title,13,TRUE,pass\n"
        "Rejected quality,15,TRUE,fail\n"
        "Awaiting extraction,16,FALSE,pass\n",
        encoding="utf-8",
    )
    mock, calls = transport(books)
    with httpx.Client(transport=mock) as client:
        pilot.freeze(client, BASE, catalog, old, Path("qa-runs/joined"), eligibility_csv=extracted)
    assert [
        request.url.params["book"] for request in calls if request.url.path.endswith("/random")
    ] == ["13"]


def test_interrupted_staging_does_not_publish_a_partial_run(tmp_path, monkeypatch):
    destination = tmp_path / "pilot"
    original = Path.write_text

    def interrupt_manifest(path, contents, **kwargs):
        if path.name == "manifest.json":
            raise KeyboardInterrupt
        return original(path, contents, **kwargs)

    monkeypatch.setattr(Path, "write_text", interrupt_manifest)
    with pytest.raises(KeyboardInterrupt):
        pilot.publish(destination, b"problems", {"seed": 1209})
    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_concurrent_publication_preserves_the_complete_winner(tmp_path, monkeypatch):
    destination = tmp_path / "pilot"
    barrier = Barrier(2, timeout=5)
    original = Path.write_text

    def stage_manifest(path, contents, **kwargs):
        result = original(path, contents, **kwargs)
        if path.name == "manifest.json":
            barrier.wait()
        return result

    def publish(seed):
        try:
            pilot.publish(destination, str(seed).encode(), {"seed": seed})
        except pilot.FreezeError as exc:
            assert "already exists" in str(exc)
            return None
        return seed

    monkeypatch.setattr(Path, "write_text", stage_manifest)
    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [result for result in executor.map(publish, [1, 2]) if result is not None]
    assert len(winners) == 1
    assert (destination / "problems.jsonl").read_text() == str(winners[0])
    assert json.loads((destination / "manifest.json").read_text()) == {"seed": winners[0]}
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("base", ["http://example.test/books-api", "http://192.0.2.1/books-api"])
def test_plaintext_service_token_is_refused_before_any_request(sample, base):
    books, catalog, old = sample
    mock, calls = transport(books)
    with (
        httpx.Client(transport=mock, headers={"CF-Access-Client-Secret": "test-key"}) as client,
        pytest.raises(pilot.FreezeError, match="require HTTPS except on loopback"),
    ):
        pilot.freeze(client, base, catalog, old, Path("qa-runs/plaintext"))
    assert not calls


def test_plaintext_loopback_allows_port_forward(sample):
    books, catalog, old = sample
    mock, _ = transport(books)
    with httpx.Client(transport=mock, headers={"CF-Access-Client-Secret": "test-key"}) as client:
        manifest = pilot.freeze(
            client, "http://127.0.0.1:8000/books-api", catalog, old, Path("qa-runs/loopback")
        )
    assert manifest["frozen_problem_count"] == 30
