#!/usr/bin/env python3
"""Freeze a deterministic, book-first Apollo draw for tutor_qa.py --problems-file."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import ipaddress
import json
import os
import random
import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from minerva_api.tutorqa.problems import Problem, Subject

BOOKS_PER_STRATUM = 3
PROBLEMS_PER_BOOK = 2
STRATA: tuple[Subject, ...] = (
    "physics",
    "mathematics",
    "probability",
    "statistics",
    "machine-learning",
)
STAT_TITLE = re.compile(r"\b(statistics|statistical|inference|biostatistics|econometrics)\b")
STAT_TOPIC = re.compile(
    r"\b(statistics|statistical|inference|estimat\w*|regression|anova|likelihood|bootstrap|"
    r"confidence interval\w*|hypothesis test\w*|sampling distribution\w*|sufficiency|"
    r"posterior\w*|experimental design|parameter fitting|point estimat\w*|order statistic\w*)\b"
)
PROB_TOPIC = re.compile(
    r"\b(probability|conditional probability|random variables?|bernoulli|binomial|poisson|"
    r"markov|martingale\w*|combinatorics|central limit theorem|law of large numbers)\b"
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class FreezeError(RuntimeError):
    """The pilot could not be frozen against a single trusted API pool."""


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def category_slug(value: str) -> str:
    return "-".join(normalize(value.replace("-", " ").replace("_", " ")).split())


def csv_rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def read_catalog(
    catalog: Path, eligibility_csv: Path | None
) -> tuple[list[dict[str, str]], dict[str, set[str]]]:
    books = []
    aliases: dict[str, set[str]] = {}
    local_eligible: set[str] | None = None
    if eligibility_csv is not None:
        local_eligible = set()
        for row in csv_rows(eligibility_csv):
            book_hash = row["Book_hash"].strip()
            aliases.setdefault(book_hash, set()).add(normalize(row["Book"]))
            if normalize(row["Extracted"]) == "true" and normalize(row["Quality Check"]) == "pass":
                local_eligible.add(book_hash)
    for row in csv_rows(catalog):
        book_hash = (row.get("hash_id") or row.get("Book_hash") or "").strip()
        title = (row.get("Book_name") or row.get("Book") or "").strip()
        category = (row.get("Book_category") or "").strip()
        if not (book_hash.isascii() and book_hash.isdecimal() and title and category):
            continue
        aliases.setdefault(book_hash, set()).add(normalize(title))
        if local_eligible is not None and book_hash not in local_eligible:
            continue
        if "Extracted" in row and normalize(row["Extracted"] or "") != "true":
            continue
        if "Quality Check" in row and normalize(row["Quality Check"] or "") != "pass":
            continue
        books.append({"hash": book_hash, "title": title, "category": category})
    return books, aliases


def old_exclusions(path: Path, aliases: dict[str, set[str]]) -> tuple[set[str], set[str], set[str]]:
    hashes: set[str] = set()
    titles: set[str] = set()
    image_hashes: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        problem = json.loads(line)
        meta = problem.get("meta") or {}
        book = meta.get("book") or problem.get("book") or {}
        problem_id = str(problem.get("id", ""))
        api_id = problem_id.removeprefix("problems-api:")
        hash_from_id, separator, _ = api_id.partition("/")
        hash_from_id = hash_from_id if separator and hash_from_id.isdecimal() else ""
        for book_hash in (hash_from_id, meta.get("book_hash"), book.get("hash")):
            if book_hash:
                key = str(book_hash).strip()
                hashes.add(key)
                titles.update(aliases.get(key, ()))
        for title in (meta.get("book_title"), book.get("title")):
            if title:
                titles.add(normalize(str(title)))
        if image_hash := meta.get("image_sha256"):
            image_hashes.add(normalize(str(image_hash)))
    return hashes, titles, image_hashes


def book_stratum(book: dict[str, str]) -> str:
    slug = category_slug(book["category"])
    if slug == "probability" and STAT_TITLE.search(normalize(book["title"])):
        return "statistics"
    return slug


def api_get(
    client: httpx.Client, url: str, *, params: dict[str, Any] | None = None, image: bool = False
) -> httpx.Response:
    try:
        response = client.get(url, params=params, follow_redirects=False)
    except httpx.RequestError as exc:
        raise FreezeError(f"Apollo request failed ({type(exc).__name__})") from None
    if response.status_code == 409:
        raise FreezeError("Apollo pool changed during sampling")
    if response.status_code != 200 and not (image and response.status_code in {404, 410}):
        raise FreezeError(f"Apollo request failed with HTTP {response.status_code}")
    return response


def safe_image_url(base: str, raw_url: str, problem_id: str) -> str:
    url = urljoin(f"{base}/", raw_url)
    root, image = urlsplit(base), urlsplit(url)
    root_origin = (root.scheme, root.hostname, root.port or (443 if root.scheme == "https" else 80))
    image_origin = (
        image.scheme,
        image.hostname,
        image.port or (443 if image.scheme == "https" else 80),
    )
    expected_path = f"{root.path}/api/problems/{problem_id}/image.png"
    if (
        image_origin != root_origin
        or image.username is not None
        or image.password is not None
        or image.path != expected_path
        or image.query
        or image.fragment
    ):
        raise FreezeError("Apollo supplied an unexpected image URL")
    return url


def topic_screening(item: dict[str, Any], stratum: Subject) -> dict[str, Any] | None:
    if stratum != "statistics":
        return None
    evidence = list(filter(None, [item.get("subtopic"), *(item.get("concepts") or [])]))
    labels = normalize(" ".join(evidence))
    if STAT_TOPIC.search(labels):
        status = "supported"
    elif PROB_TOPIC.search(labels):
        status = "mislabeled"
    else:
        status = "unclear"
    return {"status": status, "evidence": evidence}


def draw_book(
    client: httpx.Client,
    base: str,
    book: dict[str, str],
    stratum: Subject,
    seed: int,
    version: str,
) -> tuple[list[dict[str, Any]], int]:
    subject = "probability" if stratum == "statistics" else stratum
    params = {
        "subject": subject,
        "category": book["category"],
        "book": book["hash"],
        "count": PROBLEMS_PER_BOOK,
        "seed": seed,
        "pool_version": version,
    }
    doc = api_get(client, f"{base}/api/problems/random", params=params).json()
    if doc.get("pool_version") != version:
        raise FreezeError("Apollo draw returned a different pool version")
    items = doc["problems"]
    ids: set[str] = set()
    for item in items:
        source_book = item["book"]
        problem_id = item["id"]
        book_hash, separator, stem = problem_id.partition("/")
        if (
            category_slug(item["subject"]) != subject
            or source_book["hash"] != book["hash"]
            or normalize(source_book["category"]) != normalize(book["category"])
            or book_hash != book["hash"]
            or not separator
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", stem)
            or ".." in stem
            or problem_id in ids
        ):
            raise FreezeError("Apollo draw violated its subject, category or book filters")
        ids.add(problem_id)
    if len(items) > PROBLEMS_PER_BOOK:
        raise FreezeError("Apollo draw returned more rows than requested")
    return items, doc["pool_size"]


def freeze_problem(
    client: httpx.Client,
    base: str,
    version: str,
    item: dict[str, Any],
    book: dict[str, str],
    stratum: Subject,
    used_images: set[str],
) -> tuple[dict[str, Any], Problem | None]:
    problem_id = f"problems-api:{item['id']}"
    expected = normalize(item["image_sha256"])
    screen = topic_screening(item, stratum)
    record = {
        "id": problem_id,
        "image_sha256": expected,
        "status": "unavailable",
        "topic_screening": screen,
        "subtopic": item.get("subtopic"),
        "citation": item["book"].get("citation"),
    }
    if expected in used_images:
        return {**record, "reason": "duplicate_image_sha256"}, None
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        return {**record, "reason": "invalid_image_sha256"}, None
    image_url = safe_image_url(base, item["image_url"], item["id"])
    response = api_get(client, image_url, params={"pool_version": version}, image=True)
    data = response.content
    if response.status_code != 200:
        return {**record, "reason": f"image_http_{response.status_code}"}, None
    if hashlib.sha256(data).hexdigest() != expected or not data.startswith(PNG_SIGNATURE):
        return {**record, "reason": "image_integrity_failure"}, None
    used_images.add(expected)
    meta = {
        **{
            key: item.get(key)
            for key in ("difficulty", "subtopic", "type", "answer_form", "concepts")
        },
        "citation": item["book"].get("citation"),
        "book_hash": book["hash"],
        "book_title": book["title"],
        "book_category": book["category"],
        "book": item["book"],
        "image_sha256": expected,
        "pool_version": version,
        "apollo_subject": item["subject"],
        "topic_screening": screen,
    }
    return {**record, "status": "frozen"}, Problem(
        problem_id, stratum, "problems-api", image=data, meta=meta
    )


def output_path(output: Path) -> Path:
    private_root = (Path.cwd() / "qa-runs").resolve()
    resolved = output.parent.resolve() / output.name
    if (
        output.name in {"", ".."}
        or resolved == private_root
        or not resolved.is_relative_to(private_root)
    ):
        raise FreezeError("Pilot output must be a new directory under qa-runs")
    if resolved.exists(follow_symlinks=False):
        raise FreezeError("Pilot output directory already exists")
    return resolved


def publish(output: Path, payload: bytes, manifest: dict[str, Any]) -> None:
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pilot-staging-", dir=output.parent) as temp:
        staging = Path(temp)
        (staging / "problems.jsonl").write_bytes(payload)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # Serialise publication in the parent directory. The kernel releases this lock on interruption.
        parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if output.exists(follow_symlinks=False):
                raise FreezeError("Pilot output directory already exists")
            try:
                staging.rename(output)
            except OSError as exc:
                if output.exists(follow_symlinks=False):
                    raise FreezeError("Pilot output directory already exists") from exc
                raise
        finally:
            os.close(parent_fd)


def is_loopback(hostname: str) -> bool:
    if hostname.rstrip(".").casefold() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def freeze(
    client: httpx.Client,
    base: str,
    catalog: Path,
    old_file: Path,
    output: Path,
    *,
    seed: int = 1209,
    eligibility_csv: Path | None = None,
) -> dict[str, Any]:
    """Freeze the first eligible books in each stratum's fixed, seeded order."""
    output = output_path(output)
    base = base.rstrip("/")
    parts = urlsplit(base)
    if (
        parts.scheme not in {"https", "http"}
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise FreezeError("Use an Apollo base URL without credentials or URL parameters")
    has_service_token = any(
        name in client.headers for name in ("CF-Access-Client-Id", "CF-Access-Client-Secret")
    )
    if parts.scheme == "http" and has_service_token and not is_loopback(parts.hostname):
        raise FreezeError("Apollo service tokens require HTTPS except on loopback")
    catalog_books, aliases = read_catalog(catalog, eligibility_csv)
    used_hashes, used_titles, used_images = old_exclusions(old_file, aliases)
    discovery_url = f"{base}/api/problems"
    version = api_get(client, discovery_url).json().get("pool_version")
    if not isinstance(version, str) or not version.strip():
        raise FreezeError("Apollo discovery did not provide a pool version")
    strata: dict[str, Any] = {}
    shortfalls: list[dict[str, Any]] = []
    frozen: list[Problem] = []

    for stratum in STRATA:
        rng = random.Random(f"{seed}:{stratum}")  # noqa: S311 - reproducible sampling
        candidates = sorted(
            (book for book in catalog_books if book_stratum(book) == stratum),
            key=lambda book: (normalize(book["title"]), book["hash"], book["title"]),
        )
        rng.shuffle(candidates)
        selected: list[dict[str, Any]] = []
        attempts: list[dict[str, Any]] = []
        strata[stratum] = {"books": selected, "attempts": attempts}
        for book in candidates:
            if len(selected) == BOOKS_PER_STRATUM:
                break
            book_hash = book["hash"]
            titles = aliases[book_hash]
            if book_hash in used_hashes or titles & used_titles:
                attempts.append({**book, "status": "excluded_book"})
                continue

            draw_seed = rng.randrange(2**63) % 10**18
            items, pool_size = draw_book(client, base, book, stratum, draw_seed, version)
            attempt = {**book, "draw_seed": draw_seed, "pool_size": pool_size}
            if len(items) < PROBLEMS_PER_BOOK:
                attempts.append(
                    {
                        **attempt,
                        "status": "too_few_drawable_records",
                        "api_ids": [p["id"] for p in items],
                    }
                )
                continue
            api_titles = {normalize(item["book"]["title"]) for item in items}
            if api_titles & used_titles:
                attempts.append({**attempt, "status": "excluded_api_book_title"})
                continue

            used_hashes.add(book_hash)
            used_titles.update(titles | api_titles)
            selection = {**attempt, "api_titles": sorted(api_titles), "problems": []}
            selected.append(selection)
            attempts.append({**attempt, "status": "selected"})
            for item in items:
                record, problem = freeze_problem(
                    client, base, version, item, book, stratum, used_images
                )
                selection["problems"].append(record)
                if problem is None:
                    shortfalls.append({"stratum": stratum, "book_hash": book_hash, **record})
                else:
                    frozen.append(problem)
        if len(selected) < BOOKS_PER_STRATUM:
            shortfalls.append(
                {
                    "stratum": stratum,
                    "reason": "too_few_eligible_books",
                    "missing_books": BOOKS_PER_STRATUM - len(selected),
                }
            )

    # The current API pins list calls. Image integrity is pinned by each list row's SHA-256.
    if (
        api_get(client, discovery_url, params={"pool_version": version}).json().get("pool_version")
        != version
    ):
        raise FreezeError("Apollo pool changed during sampling")
    payload = "".join(
        json.dumps(problem.to_json(), sort_keys=True) + "\n" for problem in frozen
    ).encode()
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "pool_version": version,
        "books_per_stratum": BOOKS_PER_STRATUM,
        "problems_per_book": PROBLEMS_PER_BOOK,
        "expected_problem_count": len(STRATA) * BOOKS_PER_STRATUM * PROBLEMS_PER_BOOK,
        "frozen_problem_count": len(frozen),
        "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "old_problems_sha256": hashlib.sha256(old_file.read_bytes()).hexdigest(),
        "problems_sha256": hashlib.sha256(payload).hexdigest(),
        "strata": strata,
        "shortfalls": shortfalls,
    }
    if eligibility_csv is not None:
        manifest["eligibility_csv_sha256"] = hashlib.sha256(
            eligibility_csv.read_bytes()
        ).hexdigest()
    publish(output, payload, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Apollo category catalog CSV")
    parser.add_argument(
        "--eligibility-csv", type=Path, help="Optional Apollo parsed_problems.csv eligibility join"
    )
    parser.add_argument(
        "--problems-file", type=Path, required=True, help="Old tutor QA JSONL used for exclusions"
    )
    parser.add_argument("--problems-api", default=os.environ.get("APOLLO_PROBLEMS_API"))
    parser.add_argument(
        "--output", type=Path, required=True, help="New private directory under qa-runs"
    )
    parser.add_argument("--seed", type=int, default=1209)
    args = parser.parse_args()
    if not args.problems_api:
        parser.error("Set APOLLO_PROBLEMS_API or pass --problems-api")
    client_id = os.environ.get("CF_ACCESS_CLIENT_ID")
    client_secret = os.environ.get("CF_ACCESS_CLIENT_SECRET")
    headers = (
        {"CF-Access-Client-Id": client_id, "CF-Access-Client-Secret": client_secret}
        if client_id and client_secret
        else {}
    )
    try:
        with httpx.Client(headers=headers, timeout=60, follow_redirects=False) as client:
            manifest = freeze(
                client,
                args.problems_api,
                args.catalog,
                args.problems_file,
                args.output,
                seed=args.seed,
                eligibility_csv=args.eligibility_csv,
            )
    except (FreezeError, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Could not freeze pilot: {exc}\n")
    print(
        f"Frozen {manifest['frozen_problem_count']}/{manifest['expected_problem_count']} pilot problems."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
