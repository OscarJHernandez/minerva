"""Draw Minerva's progress on the hidden problem set from docs/benchmarks/progress.json.

One dot per run (a version of Minerva), a step line for the best score so far, and a label on each run that raised
it. A score is the share of turns judged right; partial counts as 0. The data file holds scores, commit ids, dates
and short labels only: never a problem, an answer or a host name. `runs` belong to the current set (`suite`); a set that
is no longer hidden moves to `earlier` with its runs, and scores on different sets are never compared or joined.

Usage:
  python scripts/progress_chart.py add --from result.json --label "short name" [--change "what changed"]
      appends one run and redraws the files below
  python scripts/progress_chart.py            # write docs/progress.md and docs/media/progress-{light,dark}.svg
  python scripts/progress_chart.py --check    # fail if those files differ from the data (CI runs this)

`result.json` is one run without its label: {"commit", "date" (YYYY-MM-DD), "turns": {subject: {"right",
"partial", "wrong"}}, "seconds_per_turn" (median), "change" (or give --change)}. With no runs there is no chart.
Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("docs/benchmarks/progress.json")
PAGE = Path("docs/progress.md")
CHARTS = {
    "light": Path("docs/media/progress-light.svg"),
    "dark": Path("docs/media/progress-dark.svg"),
}
MARKS = ("right", "partial", "wrong")
MAX_LABEL, MAX_CHANGE = 24, 120
Z = 1.959964  # two-sided 95%

# GitHub's page colours, so the painted background does not show in a README.
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#1f2328", "muted": "#59636e", "grid": "#e4e7ea",
        "axis": "#b7bec6", "accent": "#257de0", "other": "#8c959f",
    },
    "dark": {
        "surface": "#0d1117", "ink": "#e6edf3", "muted": "#9198a1", "grid": "#252c35",
        "axis": "#454d58", "accent": "#338ced", "other": "#6e7681",
    },
}  # fmt: skip
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"


class DataError(ValueError):
    """The data file or a result does not have the expected shape."""


def _keys(value: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        found = sorted(value) if isinstance(value, dict) else type(value).__name__
        raise DataError(f"{where}: needs exactly the keys {sorted(keys)}, found {found}")
    return value


def _text(value: Any, where: str, limit: int) -> None:
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise DataError(f"{where}: needs one line of text")
    if len(value) > limit:
        raise DataError(f"{where}: longer than {limit} characters")


def _count(value: Any, where: str, least: int = 0) -> int:
    if type(value) is not int or value < least:
        raise DataError(f"{where}: needs a whole number, at least {least}")
    return value


def validate(data: Any) -> dict[str, Any]:
    _keys(data, {"suite", "scoring", "runs", "earlier"}, "progress.json")
    _text(data["scoring"], "scoring", 600)
    if not isinstance(data["earlier"], list):
        raise DataError("earlier: needs a list")
    for number, part in enumerate(data["earlier"], 1):
        where = f"earlier set {number}: "
        _keys(part, {"suite", "runs"}, where.rstrip(": "))
        _validate_set(part, where)
        if not part["runs"]:
            raise DataError(f"{where}needs at least one run")
    _validate_set(data, "")
    names = [part["suite"]["name"] for part in sets(data)]
    if len(set(names)) != len(names):
        raise DataError("two sets have the same name")
    return dict(data)


def sets(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The earlier sets and then the current one, each with its `suite` and `runs`."""
    return [*data["earlier"], {"suite": data["suite"], "runs": data["runs"]}]


def _validate_set(data: dict[str, Any], prefix: str) -> None:
    suite = _keys(
        data["suite"],
        {"name", "problems", "turns", "subjects", "model", "digest"},
        f"{prefix}suite",
    )
    for key in ("name", "model", "digest"):
        _text(suite[key], f"{prefix}suite.{key}", 60)
    _count(suite["problems"], "suite.problems", 1)
    subjects = suite["subjects"]
    if not isinstance(subjects, dict) or not subjects:
        raise DataError("suite.subjects: needs at least one subject")
    for name, turns in subjects.items():
        _text(name, "suite.subjects", 16)
        _count(turns, f"suite.subjects.{name}", 1)
    if sum(subjects.values()) != _count(suite["turns"], "suite.turns", 1):
        raise DataError("suite.subjects do not add up to suite.turns")
    if not isinstance(data["runs"], list):
        raise DataError("runs: needs a list")
    commits: list[str] = []
    last = dt.date.min
    for number, run in enumerate(data["runs"], 1):
        where = f"{prefix}run {number}"
        _keys(run, {"commit", "date", "label", "change", "turns", "seconds_per_turn"}, where)
        commit = run["commit"]
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{7,40}", commit):
            raise DataError(f"{where}: commit needs 7 to 40 hex characters")
        if any(commit.startswith(c) or c.startswith(commit) for c in commits):
            raise DataError(f"{where}: commit {commit} is already recorded")
        commits.append(commit)
        if not isinstance(run["date"], str) or not re.fullmatch(r"\d{4}-\d\d-\d\d", run["date"]):
            raise DataError(f"{where}: date needs YYYY-MM-DD")
        try:
            date = dt.date.fromisoformat(run["date"])
        except ValueError as error:
            raise DataError(f"{where}: {error}") from error
        if date < last:
            raise DataError(f"{where}: dates must be in order")
        last = date
        _text(run["label"], f"{where}: label", MAX_LABEL)
        _text(run["change"], f"{where}: change", MAX_CHANGE)
        marked = _keys(run["turns"], set(subjects), f"{where}: turns")
        for name, turns in subjects.items():
            marks = _keys(marked[name], set(MARKS), f"{where}: {name}")
            if sum(_count(marks[m], f"{where}: {name}.{m}") for m in MARKS) != turns:
                raise DataError(f"{where}: {name} does not add up to {turns} turns")
        seconds = run["seconds_per_turn"]
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            raise DataError(f"{where}: seconds_per_turn needs a positive number")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len({key for key, _ in pairs}) != len(pairs):
        raise DataError("a key is written twice")
    return dict(pairs)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except (OSError, json.JSONDecodeError) as error:
        raise DataError(f"{path.name}: {error}") from error


def total(run: dict[str, Any], mark: str) -> int:
    return sum(marks[mark] for marks in run["turns"].values())


def wilson(right: int, turns: int) -> tuple[float, float]:
    """Wilson 95% interval for a share, in percent."""
    p = right / turns
    scale = 1 + Z * Z / turns
    centre = (p + Z * Z / (2 * turns)) / scale
    half = Z * math.sqrt(p * (1 - p) / turns + Z * Z / (4 * turns * turns)) / scale
    return 100 * max(0.0, centre - half), 100 * min(1.0, centre + half)


def noise_points(turns: int) -> int:
    """95% half-width of the difference of two independent shares of `turns` at 50%, the widest case."""
    return round(100 * Z * math.sqrt(2 * 0.25 / turns))


def run_share(run: dict[str, Any], subject: str, turns: int) -> float:
    return float(run["turns"][subject]["right"]) / turns


def improvements(runs: Sequence[dict[str, Any]]) -> list[int]:
    best, found = -1, []
    for index, run in enumerate(runs):
        if total(run, "right") > best:
            best = total(run, "right")
            found.append(index)
    return found


def percent(share: float) -> str:
    return f"{math.floor(share + 0.5)}%"


# --- chart -----------------------------------------------------------------------------------------------------

# 440 wide: about 0.8x in a phone's README column, so the smallest text (13) stays near 11 px there.
WIDTH, LEFT, RIGHT = 440, 40, 428
TOP, BOTTOM = 100, 330  # y of 100% and 0% in the main plot; labels may rise to LABEL_TOP
LABEL_TOP, LABEL_SIZE = 66, 13
MAX_LABELS = 6  # more would hide the dots; the table has every run
Box = tuple[float, float, float, float]


def _n(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _words(
    x: float, y: float, text: str, fill: str, size: int = 13, anchor: str = "start", more: str = ""
) -> str:
    return (
        f'<text x="{_n(x)}" y="{_n(y)}" fill="{fill}" font-size="{size}" '
        f'text-anchor="{anchor}"{more}>{escape(text)}</text>'
    )


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1) -> str:
    return (
        f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" '
        f'stroke="{stroke}" stroke-width="{_n(width)}"/>'
    )


def _dot(x: float, y: float, radius: float, fill: str, ring: str) -> str:
    return (
        f'<circle cx="{_n(x)}" cy="{_n(y)}" r="{_n(radius)}" fill="{fill}" '
        f'stroke="{ring}" stroke-width="1.5"/>'
    )


def _width(text: str, size: int) -> float:
    return len(text) * size * 0.57  # a little wide for the sans fonts above


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place(
    x: float, y: float, text: str, radius: float, taken: Sequence[Box], words: Sequence[Box]
) -> tuple[float, float, Box, Box | None] | None:
    """The nearest free spot for a label by the dot at (x, y): left end, baseline, its box and its leader's box.

    `taken` is everything a label must not cover, `words` the labels a leader line must not cross.
    """
    width = _width(text, LABEL_SIZE)
    choices = []
    for step in range(0, 17):
        for baseline, below in ((y - 9 - 8 * step, False), (y + 19 + 8 * step, True)):
            for rank, left in enumerate((x - width + 5, x - 5, x - width / 2)):
                # Right of the y axis, so that a label never runs into the percentages.
                left = min(max(left, LEFT + 2.0), WIDTH - 4.0 - width)
                choices.append((abs(baseline - y) + 14 * below + 2 * rank, rank, left, baseline))
    for _, _, left, baseline in sorted(choices):
        box = (left, baseline - 11, left + width, baseline + 3)
        if box[1] < LABEL_TOP or box[3] > BOTTOM - 3:
            continue
        if any(_overlap(box, other) for other in taken):
            continue
        leader = None
        edge = box[3] if box[3] < y else box[1]
        if abs(edge - y) > radius + 9:
            leader = (x - 1, min(edge, y), x + 1, max(edge, y))
            if any(_overlap(leader, other) for other in words):
                continue
        return left, baseline, box, leader
    return None


def chart(data: dict[str, Any], theme: str) -> str:
    """The chart as SVG text. Needs at least one run."""
    parts = [part for part in sets(data) if part["runs"]]
    if not parts:
        raise DataError("no runs yet: there is nothing to draw")
    c = THEMES[theme]
    runs = [run for part in parts for run in part["runs"]]
    # (first, end) of each set's runs in `runs`; half a slot is left free between two sets.
    spans: list[tuple[int, int]] = []
    for part in parts:
        first_run = spans[-1][1] if spans else 0
        spans.append((first_run, first_run + len(part["runs"])))
    count = len(runs)
    slot = (RIGHT - LEFT) / (count + 0.5 * (len(parts) - 1))
    xs = [
        LEFT + slot * (i + 0.5 + 0.5 * gap)
        for gap, (start, end) in enumerate(spans)
        for i in range(start, end)
    ]
    radius = max(2.5, min(5.0, slot * 0.4))

    def y_of(share: float) -> float:
        return BOTTOM - (BOTTOM - TOP) * share

    shares_right = [
        total(run, "right") / part["suite"]["turns"] for part in parts for run in part["runs"]
    ]
    ys = [y_of(share) for share in shares_right]
    # Runs that raised the best score of their own set.
    raised_by_set = [
        [start + i for i in improvements(part["runs"])]
        for part, (start, _) in zip(parts, spans, strict=True)
    ]
    raised = [i for found in raised_by_set for i in found]
    suite = parts[-1]["suite"]
    names = suite["name"] if len(parts) == 1 else f"{len(parts)} hidden sets"
    out = [
        _words(8, 20, "Turns judged right", c["ink"], 16, more=' font-weight="600"'),
        _words(8, 39, f"{names} · {suite['turns']} turns · {suite['model']}", c["muted"]),
        _dot(13, 53, 4.5, c["accent"], c["surface"]),
        _words(22, 57.5, "new best", c["muted"]),
        _dot(95, 53, 4.5, c["other"], c["surface"]),
        _words(104, 57.5, "other run", c["muted"]),
        _line(180, 53, 196, 53, c["accent"], 2),
        _words(202, 57.5, "best so far", c["muted"]),
    ]
    for tick in (0, 25, 50, 75, 100):
        y = y_of(tick / 100)
        out.append(_line(LEFT, y, RIGHT, y, c["axis" if tick == 0 else "grid"]))
        out.append(_words(LEFT - 5, y + 4.5, f"{tick}%", c["muted"], anchor="end"))

    taken: list[Box] = [(x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1)
                        for x, y in zip(xs, ys, strict=True)]  # fmt: skip
    gain: dict[int, float] = {}
    path = ""
    for found, (_, end) in zip(raised_by_set, spans, strict=True):
        best_y = ys[found[0]]
        path += f"M{_n(xs[found[0]])} {_n(best_y)}"
        for previous, i in itertools.pairwise(found):
            path += f"H{_n(xs[i])}V{_n(ys[i])}"
            taken.append((xs[found[0]], best_y - 2, xs[i], best_y + 2))
            taken.append((xs[i] - 2, ys[i], xs[i] + 2, best_y))
            gain[i] = ys[previous] - ys[i]
            best_y = ys[i]
        taken.append((xs[found[-1]], best_y - 2, xs[end - 1], best_y + 2))
        path += f"H{_n(xs[end - 1])}"
    out.append(f'<path d="{path}" fill="none" stroke="{c["accent"]}" stroke-width="2"/>')
    dividers = [(xs[start - 1] + xs[start]) / 2 for start, _ in spans[1:]]
    for x in dividers:
        out.append(_line(x, LABEL_TOP + 8, x, BOTTOM + 40, c["axis"]))
        taken.append((x - 2, LABEL_TOP, x + 2, BOTTOM))

    # The current best and the first run of each set are labelled first, then the largest gains.
    ends = [i for found in reversed(raised_by_set) for i in (found[-1], found[0])]
    order = list(dict.fromkeys([*ends, *sorted(gain, key=lambda i: -gain[i])]))
    labels: list[str] = []
    words: list[Box] = []
    halo = f' paint-order="stroke" stroke="{c["surface"]}" stroke-width="3"'
    for i in order:
        if len(words) == MAX_LABELS:
            break
        text = f"{runs[i]['label']} {percent(100 * shares_right[i])}"
        spot = _place(xs[i], ys[i], text, radius, taken, words)
        if spot is None:
            continue  # the table in docs/progress.md has every run
        left, baseline, box, leader = spot
        taken.append(box)
        words.append(box)
        if leader is not None:
            taken.append(leader)
            up = box[3] < ys[i]
            start = ys[i] - radius if up else ys[i] + radius
            labels.insert(0, _line(xs[i], start, xs[i], box[3] if up else box[1], c["axis"]))
        labels.append(_words(left, baseline, text, c["ink"], LABEL_SIZE, more=halo))
    out.extend(labels)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        out.append(_dot(x, y, radius, c["accent" if i in raised else "other"], c["surface"]))

    # Version ids, from the latest backwards, as many as fit side by side.
    mono = f' font-family="{MONO}"'
    named = math.inf
    for i in range(count - 1, -1, -1):
        x = min(max(xs[i], 28.0), WIDTH - 28.0)
        if named - x < 60:
            continue
        named = x
        out.append(_line(xs[i], BOTTOM, xs[i], BOTTOM + 4, c["axis"]))
        out.append(_words(x, BOTTOM + 18, runs[i]["commit"][:7], c["muted"], 12, "middle", mono))
    if len(parts) == 1:
        order_note = "versions, oldest to newest →"
        out.append(_words(RIGHT, BOTTOM + 35, order_note, c["muted"], anchor="end"))
    else:
        for part, (start, end) in zip(parts, spans, strict=True):
            middle = (xs[start] + xs[end - 1]) / 2
            out.append(_words(middle, BOTTOM + 35, part["suite"]["name"], c["muted"], 13, "middle"))

    top = BOTTOM + 66
    out.append(_words(8, top, "By subject", c["ink"], 15, more=' font-weight="600"'))
    out.append(_words(RIGHT, top, "each band is 0 to 100%", c["muted"], anchor="end"))
    for name, size in suite["subjects"].items():
        shares = [
            run["turns"][name]["right"] / part["suite"]["subjects"][name]
            if name in run["turns"]
            else None
            for part in parts
            for run in part["runs"]
        ]
        head, low, high = top + 26, top + 62, top + 36
        heading = f"{name} · {size} turns" if len(parts) == 1 else name
        out.append(_words(8, head, heading, c["ink"]))
        now = f"now {percent(100 * run_share(runs[-1], name, size))}"
        out.append(_words(RIGHT, head, now, c["ink"], anchor="end"))
        out.append(_line(LEFT, high, RIGHT, high, c["grid"]))
        out.append(_line(LEFT, low, RIGHT, low, c["grid"]))
        for start, end in spans:
            points = [
                (xs[i], low - (low - high) * share)
                for i in range(start, end)
                if (share := shares[i]) is not None
            ]
            if len(points) > 1:
                joined = " ".join(f"{_n(x)},{_n(y)}" for x, y in points)
                out.append(
                    f'<polyline points="{joined}" fill="none" stroke="{c["other"]}" '
                    'stroke-width="2" stroke-linejoin="round"/>'
                )
            small = points[-1:] if count > 12 else points
            out.extend(_dot(x, y, 3.5, c["other"], c["surface"]) for x, y in small)
        for x in dividers:
            out.append(_line(x, high, x, low, c["axis"]))
        top += 52
    height = top + 26

    title = f"Share of turns judged right on {names}, by version of Minerva"
    told = []
    for part, (start, end) in zip(parts, spans, strict=True):
        told.append(
            f"{part['suite']['name']}: {end - start} run{'s' if end - start > 1 else ''}, "
            f"first {percent(100 * shares_right[start])}, latest {percent(100 * shares_right[end - 1])}."
        )
    desc = f"{' '.join(told)} The tables in docs/progress.md have every run."
    opening = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{_n(height)}" '
        f'viewBox="0 0 {WIDTH} {_n(height)}" role="img" font-family="{FONT}">\n'
        f"<title>{escape(title)}</title>\n<desc>{escape(desc)}</desc>\n"
        f'<rect width="100%" height="100%" fill="{c["surface"]}"/>\n'
    )
    return opening + "\n".join(out) + "\n</svg>\n"


# --- page ------------------------------------------------------------------------------------------------------


def _cell(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|")


def _table(suite: dict[str, Any], runs: Sequence[dict[str, Any]]) -> list[str]:
    if not runs:
        return ["No runs recorded yet."]
    turns, subjects = suite["turns"], suite["subjects"]
    names = list(subjects)
    head = ["Version", "Date", "Change", "Right (95% interval)", "Partial", *map(_cell, names)]
    head.append("Seconds per turn")
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for run in runs:
        right = total(run, "right")
        low, high = wilson(right, turns)
        row = [
            f"{_cell(run['label'])} (`{run['commit'][:7]}`)",
            run["date"],
            _cell(run["change"]),
            f"{percent(100 * right / turns)} ({percent(low)} to {percent(high)})",
            f"{total(run, 'partial')}/{turns}",
            *(f"{run['turns'][n]['right']}/{subjects[n]}" for n in names),
            f"{run['seconds_per_turn']:.0f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return [*lines, "", "Subject columns are turns judged right out of the subject's turns."]


def page(data: dict[str, Any]) -> str:
    runs, suite = data["runs"], data["suite"]
    turns, subjects = suite["turns"], suite["subjects"]
    noise = noise_points(turns)
    lines = [
        "# Is it getting better?",
        "",
        "<!-- Generated by scripts/progress_chart.py from docs/benchmarks/progress.json. Do not edit. -->",
        "",
        f"{_cell(suite['name'][0].upper() + suite['name'][1:])}: {suite['problems']} problems, {turns} turns "
        f"({', '.join(f'{_cell(n)} {s}' for n, s in subjects.items())}), "
        f"run with `{suite['model']}` (digest `{suite['digest']}`).",
        "",
        _cell(data["scoring"]),
        "",
    ]
    if data["earlier"]:
        lines += [
            "Problem sets differ in difficulty, so scores are compared only within one set. A set is retired once its "
            "answers have been studied to plan fixes; its runs stay in the chart and in the tables below.",
            "",
        ]
    if runs or data["earlier"]:
        lines += [
            "<picture>",
            '  <source media="(prefers-color-scheme: dark)" srcset="media/progress-dark.svg">',
            '  <img src="media/progress-light.svg" width="560" alt="Share of turns judged right by version; '
            'the tables below have every value.">',
            "</picture>",
            "",
        ]
    lines += [
        "## How to read it",
        "",
        f"- **{turns} turns is a small sample. Differences below about {noise} points are noise.** That is the "
        f"95% range of the difference between two scores near 50% on {turns} independent turns. The two turns "
        "of a problem are not independent, so the real uncertainty can be larger. The interval beside each "
        "score is a Wilson 95% interval, under the same assumption.",
        "- A higher score on the chart is not by itself evidence that a change helped.",
        "- Each set was hidden from whoever changed Minerva until its runs were done, and never used for tuning. Its "
        "problems and answers are not in this repository.",
        "- Seconds per turn is the median. It depends on the machine and its load as well as on Minerva.",
        "",
        f"## Runs on {_cell(suite['name'])}",
        "",
    ]
    lines += _table(suite, runs)
    for part in reversed(data["earlier"]):
        old = part["suite"]
        made_of = ", ".join(f"{_cell(n)} {s}" for n, s in old["subjects"].items())
        lines += [
            "",
            f"## Runs on {_cell(old['name'])} (retired)",
            "",
            f"{old['problems']} problems, {old['turns']} turns ({made_of}), run with `{old['model']}` "
            f"(digest `{old['digest']}`).",
            "",
            *_table(old, part["runs"]),
        ]
    lines += [
        "",
        "## Adding a run",
        "",
        "Write the result of one run to a file outside the repository, with scores only:",
        "",
        "```json",
        json.dumps(
            {
                "commit": "<commit id>",
                "date": "<YYYY-MM-DD>",
                "change": "<what changed>",
                "turns": {n: {m: f"<{m}>" for m in MARKS} for n in list(subjects)[:1]},
                "seconds_per_turn": "<median>",
            }
        ),
        "```",
        "",
        f"`turns` needs every subject, and `seconds_per_turn` and the counts are numbers. Then run "
        f'`python scripts/progress_chart.py add --from result.json --label "<up to {MAX_LABEL} characters>"`, '
        "which also redraws this page and the two charts, and commit all four files. `python "
        "scripts/progress_chart.py` alone redraws them; `--check` (run by CI) fails if they disagree.",
        "",
    ]
    return "\n".join(lines)


def outputs(data: dict[str, Any]) -> dict[Path, str | None]:
    """Every generated file and its text; None for a file that must not exist."""
    files: dict[Path, str | None] = {PAGE: page(data)}
    for theme, path in CHARTS.items():
        files[path] = chart(data, theme) if data["runs"] or data["earlier"] else None
    return files


def add(root: Path, source: Path, label: str, change: str | None) -> None:
    data = validate(read_json(root / DATA))
    run = read_json(source)
    if not isinstance(run, dict) or "label" in run:
        raise DataError("the result is one run object without a label (give --label)")
    if change is not None:
        run = {**run, "change": change}
    data["runs"].append({**run, "label": label})
    validate(data)
    (root / DATA).write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minerva's progress on the hidden problem set.")
    parser.add_argument("command", nargs="?", choices=["add"])
    parser.add_argument("--from", dest="source", type=Path, help="result.json of one run (add)")
    parser.add_argument("--label", help="short name of the version (add)")
    parser.add_argument("--change", help="what changed (add)")
    parser.add_argument("--check", action="store_true", help="fail if a generated file is stale")
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args(argv)
    try:
        if args.command == "add":
            if args.source is None or args.label is None or args.check:
                parser.error("add needs --from and --label, and takes no --check")
            add(args.root, args.source, args.label, args.change)
        elif args.source or args.label or args.change:
            parser.error("--from, --label and --change belong to add")
        data = validate(read_json(args.root / DATA))
        files = outputs(data)
    except DataError as error:
        print(f"progress: {error}", file=sys.stderr)
        return 1
    if args.check:
        stale = []
        for path, text in files.items():
            file = args.root / path
            found = file.read_text(encoding="utf-8") if file.exists() else None
            if found != text:
                stale.append(path.as_posix())
        if stale:
            print(
                f"progress: stale: {', '.join(stale)}; run scripts/progress_chart.py",
                file=sys.stderr,
            )
        return 1 if stale else 0
    for path, text in files.items():
        file = args.root / path
        if text is None:
            file.unlink(missing_ok=True)
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text, encoding="utf-8")
    if not data["runs"] and not data["earlier"]:
        print("progress: no runs yet, so no chart was drawn (docs/progress.md written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
