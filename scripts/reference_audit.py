"""Report reference completeness independently of mathematical verification and source review."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from minerva_knowledge import KnowledgeBase

REVIEWS = Path(__file__).resolve().parents[1] / "docs/reliability/reference-reviews.json"


def fingerprint(entry):
    return hashlib.sha256(entry.model_dump_json().encode()).hexdigest()


def audit(kb, reviews):
    counts = Counter()
    problems = []
    for entry in kb.entries:
        ref = entry.reference
        if not ref or not ref.source.strip() or not ((ref.locator or "").strip() or ref.url):
            problems.append(f"{entry.id}: missing source or locator")
        else:
            counts["located"] += 1
        counts["verification." + entry.verification] += 1
        review = reviews.get(entry.id)
        if not review:
            counts["unreviewed"] += 1
        elif (
            review["sha256"] != fingerprint(entry)
            or not review["scope"].strip()
            or not review["url"].startswith("https://")
        ):
            problems.append(f"{entry.id}: stale or incomplete review")
        else:
            counts["independent_cross_check"] += 1
    problems.extend(f"{key}: unknown entry" for key in reviews if kb.get(key) is None)
    return dict(counts), problems


if __name__ == "__main__":
    counts, problems = audit(KnowledgeBase.load(), json.loads(REVIEWS.read_text()))
    print(json.dumps({"counts": counts, "problems": problems}, indent=2, sort_keys=True))
    raise SystemExit(int(bool(problems)))
