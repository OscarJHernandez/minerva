#!/usr/bin/env python3
"""Freeze a separate, local-archive physics supplement for Tutor QA."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

from minerva_api.tutorqa.problems import Problem

if __package__:
    from .freeze_apollo_pilot import (
        PNG_SIGNATURE,
        FreezeError,
        csv_rows,
        normalize,
        old_exclusions,
        output_path,
        publish,
        read_catalog,
    )
else:
    from freeze_apollo_pilot import (
        PNG_SIGNATURE,
        FreezeError,
        csv_rows,
        normalize,
        old_exclusions,
        output_path,
        publish,
        read_catalog,
    )

SOURCE = "apollo-archive"
TOPIC_PATTERNS = {
    "classical-mechanics": r"\b(classical mechanics|lagrangian|hamiltonian|mechanics and waves|on mechanics)\b",
    "electromagnetism": r"\b(electromagnetism|electrodynamics|electricity)\b",
    "quantum-mechanics-fields": r"\b(quantum mechanics|quantum field theory|gauge theory)\b",
    "thermodynamics-statistical-physics": r"\b(thermodynamics|statistical physics|statistical mechanics)\b",
    "relativity": r"\brelativity\b",
}
PROBLEM_STEM = re.compile(
    r"(?:[0-9]+(?:[._][0-9]+)*|[pP][0-9]+|(?:ch[0-9]+_)?problem_[0-9]+|ch[0-9]+_exercise_[0-9]+)"
)
PROBLEMS_PER_BOOK = 2


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_excluded_ids(path: Path) -> set[str]:
    return {
        line
        for line in (
            line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
        )
        if line
    }


def book_topics(title: str) -> list[str]:
    return [
        topic for topic, pattern in TOPIC_PATTERNS.items() if re.search(pattern, normalize(title))
    ]


def candidate_scans(
    archive: Path,
    book_hash: str,
    excluded_ids: set[str],
    excluded_shas: set[str],
) -> dict[str, tuple[str, str]]:
    """Read only explicitly named problem PNGs. Return one sorted locator per distinct image."""
    scans: dict[str, tuple[str, str]] = {}
    seen_stems: set[str] = set()
    with tarfile.open(archive, "r|gz") as handle:
        for member in handle:
            path = PurePosixPath(member.name)
            if (
                not member.isfile()
                or path.parts != (book_hash, path.name)
                or path.suffix != ".png"
                or not PROBLEM_STEM.fullmatch(path.stem)
                or f"{book_hash}/{path.stem}" in excluded_ids
            ):
                continue
            if path.stem in seen_stems:
                scans.pop(path.stem, None)
                continue
            seen_stems.add(path.stem)
            content = handle.extractfile(member)
            if content is None:
                continue
            with content:
                digest = hashlib.file_digest(content, "sha256").hexdigest()
            if digest not in excluded_shas:
                scans[path.stem] = (member.name, digest)
    unique: dict[str, tuple[str, str]] = {}
    for stem, (member, digest) in sorted(scans.items()):
        unique.setdefault(digest, (stem, member))
    return {stem: (member, digest) for digest, (stem, member) in unique.items()}


def load_selected(archive: Path, members: set[str]) -> dict[str, bytes]:
    result = {}
    with tarfile.open(archive, "r|gz") as handle:
        for entry in handle:
            if entry.name in members and entry.isfile():
                content = handle.extractfile(entry)
                if content is None:
                    continue
                with content:
                    result[entry.name] = content.read()
    return result


def freeze(
    catalog: Path,
    old_files: list[Path],
    output: Path,
    *,
    seed: int = 1210,
) -> dict[str, Any]:
    output = output_path(output)
    books_root = catalog.parent
    archives = books_root / "compressed_problem_images"
    exclusions = books_root / "excluded_problems.txt"
    excluded_ids = read_excluded_ids(exclusions)
    first = next(csv_rows(catalog), {})
    if not {"Book", "Book_hash", "Book_category", "Extracted", "Quality Check"} <= first.keys():
        raise FreezeError(
            "The archive supplement needs Apollo's parsed catalog with extraction and quality flags"
        )
    books, aliases = read_catalog(catalog, None)
    used_hashes: set[str] = set()
    used_titles: set[str] = set()
    used_images: set[str] = set()
    for old in old_files:
        hashes, titles, images = old_exclusions(old, aliases)
        used_hashes.update(hashes)
        used_titles.update(titles)
        used_images.update(images)
        for line in old.read_text(encoding="utf-8").splitlines():
            if line.strip() and (encoded := json.loads(line).get("image_b64")):
                used_images.add(
                    hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
                )

    pools: dict[str, list[dict[str, str]]] = {topic: [] for topic in TOPIC_PATTERNS}
    mixed = []
    for book in sorted(books, key=lambda row: (normalize(row["title"]), row["hash"])):
        if normalize(book["category"]) != "physics":
            continue
        topics = book_topics(book["title"])
        if len(topics) > 1:
            mixed.append({**book, "topics": topics})
        elif topics:
            pools[topics[0]].append(book)

    strata: dict[str, Any] = {}
    shortfalls = []
    frozen = []
    for topic, candidates in pools.items():
        book_seed = f"{seed}:{topic}:books"
        random.Random(book_seed).shuffle(candidates)  # noqa: S311 - reproducible sampling
        attempts = []
        selected = []
        strata[topic] = {"book_seed": book_seed, "books": selected, "attempts": attempts}
        for book in candidates:
            book_hash = book["hash"]
            if book_hash in used_hashes or aliases[book_hash] & used_titles:
                attempts.append({**book, "status": "excluded_book"})
                continue
            archive = archives / f"{book_hash}.tar.gz"
            if not archive.is_file():
                status = (
                    "split_archive_unavailable"
                    if any(archives.glob(f"{archive.name}.part-*"))
                    else "archive_missing"
                )
                attempts.append({**book, "status": status})
                continue
            try:
                scans = candidate_scans(archive, book_hash, excluded_ids, used_images)
            except (OSError, EOFError, tarfile.TarError):
                attempts.append({**book, "status": "archive_unreadable"})
                continue
            if len(scans) < PROBLEMS_PER_BOOK:
                attempts.append({**book, "status": "too_few_unique_scans", "pool_size": len(scans)})
                continue

            scan_seed = f"{seed}:{topic}:{book_hash}:scans"
            chosen = random.Random(scan_seed).sample(sorted(scans), PROBLEMS_PER_BOOK)  # noqa: S311
            selection = {
                **book,
                "archive": archive.name,
                "archive_sha256": None,
                "scan_seed": scan_seed,
                "pool_size": len(scans),
                "problems": [],
            }
            selected.append(selection)
            attempts.append({**book, "status": "selected"})
            used_hashes.add(book_hash)
            used_titles.update(aliases[book_hash])
            try:
                selection["archive_sha256"] = file_sha256(archive)
                blobs = load_selected(archive, {scans[stem][0] for stem in chosen})
            except (OSError, EOFError, tarfile.TarError):
                blobs = {}
            for stem in chosen:
                member, digest = scans[stem]
                problem_id = f"{SOURCE}:{book_hash}/{stem}"
                used_images.add(digest)
                data = blobs.get(member, b"")
                record = {
                    "id": problem_id,
                    "archive_member": member,
                    "image_sha256": digest,
                    "status": "frozen",
                    "citation": book["title"],
                }
                if not data.startswith(PNG_SIGNATURE) or hashlib.sha256(data).hexdigest() != digest:
                    record.update(status="unavailable", reason="archive_image_integrity_failure")
                    shortfalls.append({"stratum": topic, "book_hash": book_hash, **record})
                else:
                    meta = {
                        "book_hash": book_hash,
                        "book_title": book["title"],
                        "book_category": book["category"],
                        "citation": book["title"],
                        "image_sha256": digest,
                        "physics_topic": topic,
                        "archive": archive.name,
                        "archive_sha256": selection["archive_sha256"],
                        "archive_member": member,
                    }
                    frozen.append(Problem(problem_id, "physics", SOURCE, image=data, meta=meta))
                selection["problems"].append(record)
            break
        if not selected:
            shortfalls.append({"stratum": topic, "reason": "no_eligible_archive_book"})
    payload = "".join(
        json.dumps(problem.to_json(), sort_keys=True) + "\n" for problem in frozen
    ).encode()
    manifest = {
        "schema_version": 1,
        "source": SOURCE,
        "pool_version": None,
        "seed": seed,
        "books_per_stratum": 1,
        "problems_per_book": PROBLEMS_PER_BOOK,
        "expected_problem_count": len(TOPIC_PATTERNS) * PROBLEMS_PER_BOOK,
        "frozen_problem_count": len(frozen),
        "catalog_sha256": file_sha256(catalog),
        "excluded_ids_sha256": file_sha256(exclusions),
        "excluded_problems_sha256": [file_sha256(path) for path in old_files],
        "problems_sha256": hashlib.sha256(payload).hexdigest(),
        "strata": strata,
        "mixed_title_policy": "exclude_titles_matching_more_than_one_topic",
        "mixed_titles": mixed,
        "shortfalls": shortfalls,
    }
    publish(output, payload, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog", type=Path, required=True, help="Apollo parsed catalog in the books root"
    )
    parser.add_argument(
        "--problems-file",
        type=Path,
        action="append",
        required=True,
        help="Repeat for each earlier frozen file",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New private directory under qa-runs"
    )
    parser.add_argument("--seed", type=int, default=1210)
    args = parser.parse_args()
    try:
        manifest = freeze(args.catalog, args.problems_file, args.output, seed=args.seed)
    except (FreezeError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not freeze physics supplement: {exc}\n")
    print(
        f"Frozen {manifest['frozen_problem_count']}/{manifest['expected_problem_count']} archive problems."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
