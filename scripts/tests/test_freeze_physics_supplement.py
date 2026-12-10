"""Contract checks for the separately frozen local-archive physics supplement."""

import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

from scripts import freeze_physics_supplement as supplement


def write_archive(archives, book_hash, entries):
    with tarfile.open(archives / f"{book_hash}.tar.gz", "w:gz") as archive:
        for name, content in entries.items():
            entry = tarfile.TarInfo(f"{book_hash}/{name}")
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))


def write_catalog(root, books):
    root.mkdir(exist_ok=True)
    (root / "compressed_problem_images").mkdir()
    catalog = root / "parsed.csv"
    with catalog.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Book", "Book_hash", "Book_category", "Extracted", "Quality Check"])
        writer.writerows(books)
    (root / "excluded_problems.txt").write_text("1/1 # Removed crop\n", encoding="utf-8")
    return catalog


def scan(label):
    return supplement.PNG_SIGNATURE + label.encode()


def test_frozen_local_draw_reproduces_and_omits_prior_books_and_solution_members(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    catalog = write_catalog(
        Path("books"),
        [
            ("Classical mechanics", "1", "Physics", "TRUE", "pass"),
            ("Electromagnetism", "2", "Physics", "TRUE", "pass"),
            ("Quantum mechanics", "3", "Physics", "TRUE", "pass"),
            ("Thermodynamics", "4", "Physics", "TRUE", "pass"),
            ("General relativity", "5", "Physics", "TRUE", "pass"),
            ("Hamiltonian Mechanics and Relativity", "6", "Physics", "TRUE", "pass"),
            ("Relativity alternative", "7", "Physics", "TRUE", "pass"),
            ("Thermodynamics alternative", "8", "Physics", "TRUE", "pass"),
            ("Classical mechanics alternative", "9", "Physics", "TRUE", "fail"),
        ],
    )
    archives = catalog.parent / "compressed_problem_images"
    for b in range(1, 10):
        entries = {
            "1.png": scan(f"first-{b}"),
            "2.png": scan(f"second-{b}"),
            "3.png": scan(f"third-{b}"),
            "solutions/4.png": scan(f"solutions-dir-{b}"),
            "solution_5.png": scan(f"solution-{b}"),
            "answer_6.png": scan(f"answer-{b}"),
            "../7.png": scan(f"parent-{b}"),
        }
        if b == 2:
            entries["1.png"] = scan("prior-image")
        write_archive(archives, b, entries)
    prior = Path("prior.jsonl")
    prior.write_text(
        json.dumps({"id": "problems-api:7/a", "meta": {}})
        + "\n"
        + json.dumps(
            {
                "id": "file:other",
                "meta": {"image_sha256": hashlib.sha256(scan("prior-image")).hexdigest()},
            }
        ),
        encoding="utf-8",
    )
    api = Path("api.jsonl")
    api.write_text(
        json.dumps(
            {"id": "file:another", "meta": {"book_title": " Thermodynamics   Alternative "}}
        ),
        encoding="utf-8",
    )

    first = supplement.freeze(catalog, [prior, api], Path("qa-runs/first"))
    second = supplement.freeze(catalog, [prior, api], Path("qa-runs/second"))
    assert first == second
    assert first["frozen_problem_count"] == 10
    assert first["shortfalls"] == []
    assert [row["hash"] for row in first["mixed_titles"]] == ["6"]
    rows = [
        json.loads(line) for line in Path("qa-runs/first/problems.jsonl").read_text().splitlines()
    ]
    assert {row["meta"]["book_hash"] for row in rows} == {"1", "2", "3", "4", "5"}
    assert all(row["subject"] == "physics" and row["source"] == "apollo-archive" for row in rows)
    assert all(
        row["meta"]["archive_member"].endswith(("/1.png", "/2.png", "/3.png")) for row in rows
    )
    assert {row["id"] for row in rows}.isdisjoint({"apollo-archive:1/1", "apollo-archive:2/1"})


def test_archive_unavailability_and_selected_image_failure_do_not_change_stratum(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    catalog = write_catalog(
        Path("books"),
        [
            ("Classical mechanics", "1", "Physics", "TRUE", "pass"),
            ("Electromagnetism", "2", "Physics", "TRUE", "pass"),
        ],
    )
    archives = catalog.parent / "compressed_problem_images"
    write_archive(archives, 1, {"2.png": scan("valid"), "3.png": b"invalid"})
    (archives / "2.tar.gz.part-aa").write_bytes(b"partial")
    prior = Path("prior.jsonl")
    prior.touch()
    manifest = supplement.freeze(catalog, [prior], Path("qa-runs/short"))
    mechanics = manifest["strata"]["classical-mechanics"]
    assert {row["status"] for row in mechanics["books"][0]["problems"]} == {"frozen", "unavailable"}
    assert (
        manifest["strata"]["electromagnetism"]["attempts"][0]["status"]
        == "split_archive_unavailable"
    )
    assert manifest["frozen_problem_count"] == 1


def test_chapter_exercise_scans_are_eligible_but_solutions_stay_excluded(tmp_path):
    write_archive(
        tmp_path,
        "123",
        {
            "ch06_exercise_016.png": scan("exercise"),
            "ch06_exercise_016_solution.png": scan("solution"),
            "solutions/ch06_exercise_017.png": scan("nested"),
        },
    )
    found = supplement.candidate_scans(tmp_path / "123.tar.gz", "123", set(), set())
    assert list(found) == ["ch06_exercise_016"]
