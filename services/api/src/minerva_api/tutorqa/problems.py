"""Where the simulated students' problems come from.

Two sources, both outside this repository:

- **Apollo Lyceum's problems API** (`/api/problems/random`): book problems as images with metadata, for
  the subjects the API classifies (mathematics, physics, probability, machine learning). The base URL and
  the optional Cloudflare Access service token come from the environment, never from the repository.
- **Local text banks in an Apollo Lyceum checkout**: statistics questions (with sample answers) and
  coding problems, read from the paths below. The checkout path is given at run time.

A `Problem` is never written to the history file: only its id, subject and source are.
"""

from __future__ import annotations

import base64
import json
import os
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

import httpx

Subject = Literal[
    "physics",
    "mathematics",
    "computer-science",
    "machine-learning",
    "statistics",
    "probability",
    "data-science",
]
SUBJECTS: tuple[Subject, ...] = (
    "physics",
    "mathematics",
    "computer-science",
    "machine-learning",
    "statistics",
    "probability",
    "data-science",
)
# The problems API's own subject names (its `subjects` route); statistics and computer science are not among them.
API_SUBJECTS: dict[Subject, str] = {
    "physics": "physics",
    "mathematics": "mathematics",
    "probability": "probability",
    "machine-learning": "machine-learning",
}

# Paths inside an Apollo Lyceum checkout.
FOUNDATIONS = "services/practice/data/data_science_foundations.json"
STATS_EXPLANATION = "services/practice/data/data_science_statistics_explanation.json"
LIVE_CODING = "services/web/src/content/live-coding/problems"
EXPERIMENTATION = "services/practice/data/product_data_science_experimentation.json"
CONCEPTS = "services/practice/data/concept_bank.json"
# Topics of the foundations bank that are statistics or probability questions with a definite answer.
STAT_TOPICS = frozenset(
    {
        "quantitative_reasoning",
        "expectation_distributions",
        "sampling_inference",
        "hypothesis_testing",
        "correlation",
        "linear_regression",
    }
)
PROB_TOPICS = frozenset({"conditional_probability", "expectation_distributions"})
# Data science and applied machine learning: the foundations bank's modelling, evaluation and causal topics,
# the experimentation bank's questions that have a worked answer, and the concept bank's machine-learning and
# data-science concepts.
DS_TOPICS = frozenset(
    {
        "model_selection_regularization",
        "classification_evaluation",
        "causality",
        "data_preparation_eda",
        "metrics_communication",
    }
)
EXPERIMENT_FORMATS = frozenset({"calculation", "reasoning", "interpretation", "method_selection"})
CONCEPT_CATEGORIES = frozenset({"Machine-learning", "Data-science"})
# `quantitative`: only questions with something to compute or derive, the work Minerva's symbolic engine is
# for. Coding problems and verbal concept, design and interpretation questions are left out.
QUANTITATIVE_FORMATS = frozenset({"calculation", "counterexample"})
BANK_FORMATS = frozenset({"calculation", "reasoning", "interpretation", "counterexample"})


@dataclass(frozen=True)
class Problem:
    """One problem a simulated student will ask about."""

    id: str  # stable across runs: "<source>:<id in that source>"
    subject: Subject
    source: str  # "problems-api" | "bank:<name>" (foundations, stats-explanation, live-coding, experimentation, concepts) | "file"
    text: str | None = None
    image: bytes | None = field(default=None, repr=False)
    image_media_type: str = "image/png"
    # A sample answer when the source has one. Only the judge sees it, never the student or Minerva.
    reference: str | None = field(default=None, repr=False)
    meta: dict[str, Any] = field(default_factory=dict)  # difficulty, topic, book citation ...

    def __post_init__(self) -> None:
        if not self.text and not self.image:
            raise ValueError(f"problem {self.id} has neither text nor an image")

    def descriptor(self) -> dict[str, Any]:
        """What may be stored next to scores: no problem text, no image, no answer."""
        keep = {
            k: v for k, v in self.meta.items() if k in {"difficulty", "topic", "format", "subtopic"}
        }
        return {"id": self.id, "subject": self.subject, "source": self.source, **keep}

    def to_json(self) -> dict[str, Any]:
        """The full problem, for the run's local (git-ignored) problem file."""
        return {
            "id": self.id,
            "subject": self.subject,
            "source": self.source,
            "text": self.text,
            "image_b64": base64.b64encode(self.image).decode() if self.image else None,
            "image_media_type": self.image_media_type,
            "reference": self.reference,
            "meta": self.meta,
        }

    @classmethod
    def from_json(cls, doc: dict[str, Any]) -> Problem:
        image = doc.get("image_b64")
        return cls(
            id=str(doc["id"]),
            subject=doc["subject"],
            source=str(doc.get("source", "file")),
            text=doc.get("text"),
            image=base64.b64decode(image) if image else None,
            image_media_type=str(doc.get("image_media_type", "image/png")),
            reference=doc.get("reference"),
            meta=dict(doc.get("meta") or {}),
        )


class ProblemSource(Protocol):
    def subjects(self) -> frozenset[Subject]: ...

    def draw(self, subject: Subject, count: int, seed: int) -> list[Problem]: ...


class ProblemsApiSource:
    """Apollo Lyceum's read-only problems API (`docs/problems-api.md` there).

    `base` is the books service's base, e.g. `https://<host>/books-api` or `http://localhost:8000`. A service
    token, when the API sits behind Cloudflare Access, is read from `CF_ACCESS_CLIENT_ID` and
    `CF_ACCESS_CLIENT_SECRET` and only ever sent as headers.
    """

    def __init__(
        self,
        base: str,
        *,
        client: httpx.Client | None = None,
        difficulty: str | None = None,
        kind: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.base = base.rstrip("/")
        # The API's problem type (`proof`, `calculation`, `derivation`, `conceptual`, `computational`).
        self.kind = kind
        parts = urlsplit(self.base)
        self.origin = f"{parts.scheme}://{parts.netloc}"
        self.difficulty = difficulty
        self.pool_versions: dict[str, str] = {}
        auth = dict(headers or {})
        cid, secret = (
            os.environ.get("CF_ACCESS_CLIENT_ID"),
            os.environ.get("CF_ACCESS_CLIENT_SECRET"),
        )
        if cid and secret and not headers:
            auth = {"CF-Access-Client-Id": cid, "CF-Access-Client-Secret": secret}
        self.client = client or httpx.Client(timeout=60, headers=auth, follow_redirects=False)

    def subjects(self) -> frozenset[Subject]:
        return frozenset(API_SUBJECTS)

    def _image_url(self, url: str) -> str:
        if url.startswith("http"):
            return url
        # The API's image links already carry its prefix (`/books-api/...`) when it is reached through one.
        return f"{self.origin}{url}" if url.startswith("/") else f"{self.base}/{url}"

    def draw(self, subject: Subject, count: int, seed: int) -> list[Problem]:
        params: dict[str, Any] = {"subject": API_SUBJECTS[subject], "count": count, "seed": seed}
        if self.difficulty:
            params["difficulty"] = self.difficulty
        if self.kind:
            params["type"] = self.kind
        response = self.client.get(f"{self.base}/api/problems/random", params=params)
        if response.status_code in (301, 302, 303, 307, 308):
            raise ProblemSourceError(
                "the problems API redirected (Cloudflare Access login?): set CF_ACCESS_CLIENT_ID and "
                "CF_ACCESS_CLIENT_SECRET, or point --problems-api at a books service on your own network"
            )
        response.raise_for_status()
        doc = response.json()
        if version := doc.get("pool_version"):
            self.pool_versions[subject] = str(version)
        problems = []
        for item in doc.get("problems", []):
            image = self.client.get(self._image_url(str(item["image_url"])))
            image.raise_for_status()
            book = item.get("book") or {}
            problems.append(
                Problem(
                    id=f"problems-api:{item['id']}",
                    subject=subject,
                    source="problems-api",
                    image=image.content,
                    image_media_type=image.headers.get("content-type", "image/png").split(";")[0],
                    meta={
                        "difficulty": item.get("difficulty"),
                        "subtopic": item.get("subtopic"),
                        "type": item.get("type"),
                        "answer_form": item.get("answer_form"),
                        "concepts": item.get("concepts"),
                        "citation": book.get("citation"),
                        "image_sha256": item.get("image_sha256"),
                        "pool_version": doc.get("pool_version"),
                    },
                )
            )
        return problems


class ProblemSourceError(RuntimeError):
    """A source cannot give problems (unreachable, login wall, missing checkout)."""


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


class LocalBankSource:
    """Text problems from an Apollo Lyceum checkout: statistics, probability and computer science."""

    def __init__(self, repo: str | Path, *, quantitative: bool = False) -> None:
        self.repo = Path(repo)
        self.quantitative = quantitative
        if not (self.repo / FOUNDATIONS).exists():
            raise ProblemSourceError(f"{self.repo} does not look like an Apollo Lyceum checkout")
        self._pool: dict[Subject, list[Problem]] | None = None

    def subjects(self) -> frozenset[Subject]:
        return frozenset(s for s, items in self.pool().items() if items)

    def pool(self) -> dict[Subject, list[Problem]]:
        if self._pool is None:
            self._pool = {
                "statistics": [],
                "probability": [],
                "computer-science": [],
                "data-science": [],
            }
            formats = QUANTITATIVE_FORMATS if self.quantitative else BANK_FORMATS
            for item in _load_json(self.repo / FOUNDATIONS):
                if item.get("format") not in formats:
                    continue
                topic = str(item.get("topic", ""))
                subject: Subject | None = (
                    "probability"
                    if topic == "conditional_probability"
                    else "statistics"
                    if topic in STAT_TOPICS
                    else "data-science"
                    if topic in DS_TOPICS
                    else None
                )
                if subject is None:
                    continue
                self._pool[subject].append(
                    Problem(
                        id=f"bank:foundations:{item['id']}",
                        subject=subject,
                        source="bank:foundations",
                        text=str(item["question"]),
                        reference=item.get("sample_answer"),
                        meta={
                            "topic": topic,
                            "format": item.get("format"),
                            "difficulty": item.get("difficulty"),
                        },
                    )
                )
            stats_path = self.repo / STATS_EXPLANATION
            if stats_path.exists():
                for item in _load_json(stats_path):
                    if self.quantitative and item.get("format") not in QUANTITATIVE_FORMATS:
                        continue
                    self._pool["statistics"].append(
                        Problem(
                            id=f"bank:stats-explanation:{item['id']}",
                            subject="statistics",
                            source="bank:stats-explanation",
                            text=str(item["text"]),
                            reference=item.get("answer"),
                            meta={
                                "topic": item.get("topic"),
                                "format": item.get("format"),
                                "difficulty": item.get("difficulty"),
                            },
                        )
                    )
            self._pool["data-science"] += self._data_science()
            coding = self.repo / LIVE_CODING
            if self.quantitative:  # code is not what the symbolic engine checks
                return self._pool
            for path in sorted(coding.glob("*.json")) if coding.exists() else []:
                item = _load_json(path)
                if item.get("category") == "data engineering":
                    continue
                self._pool["computer-science"].append(
                    Problem(
                        id=f"bank:live-coding:{item['id']}",
                        subject="computer-science",
                        source="bank:live-coding",
                        text=coding_statement(item),
                        meta={"topic": item.get("category"), "difficulty": item.get("difficulty")},
                    )
                )
        return self._pool

    def _data_science(self) -> list[Problem]:
        """The experimentation bank (questions with a worked answer) and the concept bank's ML and DS concepts."""
        found: list[Problem] = []
        experiments = self.repo / EXPERIMENTATION
        wanted = {"calculation"} if self.quantitative else EXPERIMENT_FORMATS
        for item in _load_json(experiments) if experiments.exists() else []:
            if item.get("format") not in wanted:
                continue
            found.append(
                Problem(
                    id=f"bank:experimentation:{item['id']}",
                    subject="data-science",
                    source="bank:experimentation",
                    text=str(item["text"]),
                    reference=item.get("answer"),
                    meta={
                        "topic": item.get("topic"),
                        "format": item.get("format"),
                        "difficulty": item.get("difficulty"),
                    },
                )
            )
        concepts = self.repo / CONCEPTS
        if self.quantitative:  # concept questions are verbal
            return found
        for item in _load_json(concepts) if concepts.exists() else []:
            if item.get("category") not in CONCEPT_CATEGORIES:
                continue
            found.append(
                Problem(
                    id=f"bank:concepts:{item['id']}",
                    subject="data-science",
                    source="bank:concepts",
                    text=str(item["text"]),
                    reference=item.get("answer"),
                    meta={"topic": item.get("topic"), "difficulty": item.get("difficulty")},
                )
            )
        return found

    def draw(self, subject: Subject, count: int, seed: int) -> list[Problem]:
        items = self.pool().get(subject, [])
        rng = random.Random(f"{seed}:{subject}")  # noqa: S311 - sampling, not security
        return rng.sample(items, min(count, len(items)))


def coding_statement(item: dict[str, Any]) -> str:
    """A live-coding problem as a student would paste it: statement, signature and examples. The private
    interviewer notes and the tests are left out."""
    lines = [f"{item.get('title', '')}".strip(), "", str(item.get("statement", ""))]
    if signature := item.get("signature"):
        lines += ["", f"Signature: {signature}"]
    for example in item.get("examples") or []:
        lines += ["", f"Example: {example.get('input')} -> {example.get('output')}"]
    return "\n".join(lines).strip()


class FileSource:
    """A fixed problem set saved by an earlier run (`problems.jsonl`), to replay exactly the same problems."""

    def __init__(self, path: str | Path) -> None:
        self.problems = [
            Problem.from_json(json.loads(line))
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def subjects(self) -> frozenset[Subject]:
        return frozenset(p.subject for p in self.problems)

    def draw(self, subject: Subject, count: int, seed: int) -> list[Problem]:
        return [p for p in self.problems if p.subject == subject][:count]


def sample(
    sources: Sequence[ProblemSource],
    subjects: Iterable[Subject],
    per_subject: int,
    seed: int,
) -> tuple[list[Problem], dict[str, str]]:
    """`per_subject` problems for each subject, from the first source that serves it.

    Returns the problems and, for each subject that no source could serve, the reason.
    """
    problems: list[Problem] = []
    missing: dict[str, str] = {}
    for subject in subjects:
        errors: list[str] = []
        for source in sources:
            if subject not in source.subjects():
                continue
            try:
                drawn = source.draw(subject, per_subject, seed)
            except (ProblemSourceError, httpx.HTTPError) as exc:
                errors.append(f"{type(source).__name__}: {exc}")
                continue
            if drawn:
                problems.extend(drawn)
                break
        else:
            missing[subject] = "; ".join(errors) or "no configured source serves this subject"
    return problems, missing
