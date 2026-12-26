"""The progress record: the committed files are current, bad data is refused, the chart draws what the data says.

Every run here is made up and lives in a temporary directory.
"""

import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from scripts import progress_chart as progress

SVG = "{http://www.w3.org/2000/svg}"


def suite() -> dict[str, Any]:
    data = progress.read_json(progress.ROOT / progress.DATA)
    return {**data, "runs": [], "earlier": []}


def run(number: int, share: float, **changes: Any) -> dict[str, Any]:
    turns = {}
    for name, size in suite()["suite"]["subjects"].items():
        right = round(share * size)
        turns[name] = {"right": right, "partial": size - right, "wrong": 0}
    return {
        "commit": f"abc{number:04x}",
        "date": "2000-01-01",
        "label": f"made up {number}",
        "change": "made up",
        "turns": turns,
        "seconds_per_turn": 12.5,
        **changes,
    }


def tree(tmp_path: Path, runs: list[dict[str, Any]]) -> list[str]:
    path = tmp_path / progress.DATA
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**suite(), "runs": runs}), encoding="utf-8")
    return ["--root", str(tmp_path)]


def test_committed_files_are_current() -> None:
    assert progress.main(["--check"]) == 0


def test_no_runs_draws_no_chart_and_removes_a_stale_one(tmp_path: Path) -> None:
    root = tree(tmp_path, [])
    stale = tmp_path / progress.CHARTS["light"]
    stale.parent.mkdir(parents=True)
    stale.write_text("old", encoding="utf-8")
    assert progress.main([*root, "--check"]) == 1
    assert progress.main(root) == 0
    assert not stale.exists()
    page = (tmp_path / progress.PAGE).read_text(encoding="utf-8")
    assert "No runs recorded yet." in page and "<img" not in page
    with pytest.raises(progress.DataError):
        progress.chart(suite(), "light")


def test_add_writes_the_files_and_check_sees_an_edit(tmp_path: Path) -> None:
    root = tree(tmp_path, [run(1, 0.5)])
    result = tmp_path / "result.json"
    one = run(2, 0.75, date="2000-01-02")
    del one["label"]
    result.write_text(json.dumps(one), encoding="utf-8")
    assert progress.main(["add", "--from", str(result), "--label", "better | <b>", *root]) == 0
    assert progress.main([*root, "--check"]) == 0
    page = (tmp_path / progress.PAGE).read_text(encoding="utf-8")
    assert "better \\| &lt;b&gt;" in page
    for path in progress.CHARTS.values():
        ET.fromstring((tmp_path / path).read_text(encoding="utf-8"))  # noqa: S314
    (tmp_path / progress.PAGE).write_text(page + "edited", encoding="utf-8")
    assert progress.main([*root, "--check"]) == 1
    # The same commit a second time is refused and the data is left as it was.
    before = (tmp_path / progress.DATA).read_text(encoding="utf-8")
    assert progress.main(["add", "--from", str(result), "--label", "again", *root]) == 1
    assert (tmp_path / progress.DATA).read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "changes",
    [
        {"host": "somewhere"},
        {"commit": "not-hex"},
        {"commit": "abc00010"},  # the first run's commit, written longer
        {"date": "1999-12-31"},
        {"date": "20000102"},
        {"label": "x" * 25},
        {"change": "two\nlines"},
        {"turns": {}},
        {"seconds_per_turn": 0},
        {"seconds_per_turn": True},
    ],
)
def test_bad_runs_are_refused(changes: dict[str, Any]) -> None:
    good = {**suite(), "runs": [run(1, 0.5), run(2, 0.5)]}
    progress.validate(copy.deepcopy(good))
    good["runs"][1].update(changes)
    with pytest.raises(progress.DataError):
        progress.validate(good)


def test_turns_must_add_up() -> None:
    data = {**suite(), "runs": [run(1, 0.5)]}
    data["runs"][0]["turns"]["maths"]["wrong"] += 1
    with pytest.raises(progress.DataError, match="does not add up"):
        progress.validate(data)
    data = suite()
    data["suite"]["turns"] += 1
    with pytest.raises(progress.DataError, match="do not add up"):
        progress.validate(data)


def test_only_a_strictly_higher_score_is_an_improvement() -> None:
    runs = [run(1, 0.5), run(2, 0.25), run(3, 0.5), run(4, 0.75)]
    assert progress.improvements(runs) == [0, 3]


def test_sets_are_drawn_apart_and_never_joined() -> None:
    old = {**suite()["suite"], "name": "made up set"}
    data = {**suite(), "runs": [run(3, 0.25), run(4, 0.5)]}
    data["earlier"] = [{"suite": old, "runs": [run(1, 0.75), run(2, 0.5)]}]
    progress.validate(copy.deepcopy(data))
    text = progress.chart(data, "light")
    ET.fromstring(text)  # noqa: S314
    best = next(line for line in text.splitlines() if line.startswith("<path"))
    assert best.count("M") == 2  # one best-so-far line per set
    assert "made up set: 2 runs, first 75%, latest 50%." in text
    page = progress.page(data)
    assert "## Runs on made up set (retired)" in page
    data["earlier"][0]["suite"]["name"] = data["suite"]["name"]
    with pytest.raises(progress.DataError, match="same name"):
        progress.validate(data)
    data["earlier"] = [{"suite": old | {"name": "empty"}, "runs": []}]
    with pytest.raises(progress.DataError, match="at least one run"):
        progress.validate(data)


def test_interval_and_noise() -> None:
    low, high = progress.wilson(30, 60)
    assert (round(low, 1), round(high, 1)) == (37.7, 62.3)
    assert progress.wilson(0, 60)[0] == 0 and progress.wilson(60, 60)[1] == 100
    assert progress.noise_points(60) == 18


@pytest.mark.parametrize("count", [1, 2, 5, 40])
def test_labels_stay_inside_and_apart(count: int) -> None:
    runs = [run(i, 0.2 + 0.7 * i / max(1, count - 1)) for i in range(count)]
    root = ET.fromstring(progress.chart({**suite(), "runs": runs}, "dark"))  # noqa: S314
    width = float(root.attrib["width"])
    boxes = []
    for node in root.iter(f"{SVG}text"):
        if not (node.text or "").startswith("made up"):
            continue
        x, y = float(node.attrib["x"]), float(node.attrib["y"])
        boxes.append((x, y - 11, x + progress._width(node.text or "", 13), y + 3))
    assert 1 <= len(boxes) <= progress.MAX_LABELS
    assert all(b[0] >= progress.LEFT and b[2] <= width for b in boxes)
    assert not any(progress._overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1 :])
