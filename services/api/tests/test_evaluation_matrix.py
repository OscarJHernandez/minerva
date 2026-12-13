"""The model comparison applies a rule fixed in advance: it never ranks what it was not allowed to compare."""

from typing import Any

from minerva_api.agent.evaluation.matrix import (
    decide,
    matrix_report,
    rows_of,
    screen,
)


def entry(
    passes: list[int],
    *,
    median: float = 6.0,
    p95: float = 20.0,
    gpu: float = 1.0,
    false_verified: int = 0,
    digest: str = "aaaaaaaaaaaa",
    cut: int = 0,
) -> dict[str, Any]:
    runs = 100 * len(passes)
    results = [
        {
            "informational": False,
            "calls": 0 if i < 3 else 1,
            "expected_tool": "simplify",
            "stop_reason": "output_limit" if i < cut else "completed",
        }
        for i in range(10)
    ]
    mean = sum(passes) / len(passes)
    std = (sum((p - mean) ** 2 for p in passes) / len(passes)) ** 0.5
    return {
        "identity": {
            "hosted": False,
            "digest": digest,
            "base_model": "base",
            "parameter_size": "25B",
            "quantization": "Q4_K_M",
            "loaded_bytes": 1000,
            "loaded_gpu_bytes": int(1000 * gpu),
            "host_defaults": {"num_predict": 1200},
        },
        "results": results,
        "summary": {
            "runs": runs,
            "passed": sum(passes),
            "pass_counts_per_repeat": passes,
            "pass_count_stdev": std,
            "tool_selection_accuracy": 0.9,
            "valid_arguments_rate": 0.95,
            "completion_rate": 0.95,
            "false_verified": false_verified,
            "latency_seconds": {"median": median, "p95": p95, "max": p95},
            "tokens_out": 10,
        },
    }


def doc(
    models: dict[str, dict[str, Any]], *, think: bool = False, cases: str = "c1"
) -> dict[str, Any]:
    return {
        "schema": 1,
        "meta": {"think": think, "params": {"think": think}, "cases_digest": cases, "seed": 7},
        "models": models,
    }


def test_every_row_names_model_digest_thinking_and_budget() -> None:
    text = matrix_report([doc({"minerva": entry([70, 71, 69])}, think=True)])
    row = next(
        line for line in text.splitlines() if line.startswith("| 1 | base (served as minerva)")
    )
    assert "aaaaaaaaaaaa" in row and "| on |" in row and "host default 1200" in row


def test_a_false_verified_result_is_never_eligible_however_well_it_scores() -> None:
    rows = rows_of([doc({"a": entry([90, 90, 90], false_verified=1), "b": entry([60, 61, 59])})])
    best, _ = decide(rows)
    assert best is not None and best.model == "b"
    assert "false verified" in " ".join(rows[0].reasons)


def test_off_the_gpu_is_never_eligible_but_a_slow_model_is() -> None:
    rows = rows_of(
        [
            doc(
                {
                    "slow": entry([90, 90, 90], p95=60.0),
                    "spill": entry([95, 95, 95], gpu=0.6),
                    "ok": entry([70, 70, 70]),
                }
            )
        ]
    )
    # at any speed the most accurate eligible model wins, however slow: a chat may be slow when it is accurate
    best, _ = decide(rows)
    assert best is not None and best.model == "slow"
    assert [r.eligible for r in rows] == [
        True,
        False,
        True,
    ]  # a spill measures the spill, not the model
    assert [r.quick for r in rows] == [False, False, True]


def test_the_quick_result_only_considers_models_within_the_chat_ceiling() -> None:
    rows = rows_of([doc({"slow": entry([90, 90, 90], median=30.0), "ok": entry([70, 70, 70])})])
    best, _ = decide(rows, quick=True)
    assert best is not None and best.model == "ok"
    text = matrix_report(
        [doc({"slow": entry([90, 90, 90], median=30.0), "ok": entry([70, 70, 70])})]
    )
    assert "**At any speed**: base (served as slow)" in text
    assert "**Within the chat ceiling**: base (served as ok)" in text
    assert "over the 15 s ceiling" in text


def test_a_gap_inside_the_noise_is_a_tie_and_the_lower_p95_wins() -> None:
    rows = rows_of([doc({"a": entry([70, 72, 68], p95=30.0), "b": entry([69, 71, 67], p95=18.0)})])
    best, tied = decide(rows)
    assert best is not None and best.model == "b" and [t.model for t in tied] == ["a"]


def test_a_gap_beyond_the_noise_is_not_a_tie() -> None:
    rows = rows_of([doc({"a": entry([80, 80, 80], p95=30.0), "b": entry([60, 60, 60], p95=10.0)})])
    best, tied = decide(rows)
    assert best is not None and best.model == "a" and tied == []


def test_the_screen_keeps_everything_within_noise_of_third_place() -> None:
    models = {
        "a": entry([90, 90, 90]),
        "b": entry([80, 80, 80]),
        "c": entry([70, 71, 69]),
        "d": entry([69, 70, 68]),  # within noise of third
        "e": entry([40, 40, 40]),
        "f": entry([95, 95, 95], false_verified=2),  # best score, dropped first
    }
    kept = {r.model for r in screen(rows_of([doc(models)]))}
    assert kept == {"a", "b", "c", "d"}


def test_different_case_sets_are_not_ranked() -> None:
    text = matrix_report(
        [doc({"a": entry([70, 70, 70])}, cases="c1"), doc({"b": entry([60, 60, 60])}, cases="c2")]
    )
    assert "Not decided" in text and "At any speed" not in text


def test_an_unrecorded_gpu_share_is_said_not_assumed() -> None:
    e = entry([70, 70, 70])
    e["identity"].pop("loaded_bytes")
    rows = rows_of([doc({"a": e})])
    assert not rows[0].eligible and "GPU share not recorded" in rows[0].reasons[0]


def test_cut_off_and_no_tool_runs_are_counted() -> None:
    rows = rows_of([doc({"a": entry([70, 70, 70], cut=2)})])
    assert rows[0].cut_off == 2 and rows[0].no_tool_runs == 3


def test_a_model_is_named_by_what_it_is_not_by_the_alias_it_is_served_under() -> None:
    rows = rows_of([doc({"minerva": entry([70, 70, 70])})])
    assert rows[0].display == "base (served as minerva)"
    assert rows[0].name == "base (served as minerva) (thinking off)"
    text = matrix_report([doc({"minerva": entry([70, 70, 70])})])
    assert (
        "| 1 | base (served as minerva) |" in text and "**At any speed**: base (served as" in text
    )


def test_a_model_that_is_not_a_derived_build_keeps_its_own_name() -> None:
    plain = entry([70, 70, 70])
    plain["identity"]["base_model"] = None  # the host reports no parent: the name is the model
    assert rows_of([doc({"gemma4:26b": plain})])[0].display == "gemma4:26b"


def test_a_model_tag_is_the_name_even_when_the_host_reports_an_internal_parent() -> None:
    """`qwen3.5:35b` was shown as `qwen35-validation-20261004:35b-a3b-q4 (served as qwen3.5:35b)`: the host's
    parent field is an internal name, and the tag the user knows is the model."""
    e = entry([70, 70, 70])
    e["identity"]["base_model"] = "qwen35-validation-20261004:35b-a3b-q4"
    assert rows_of([doc({"qwen3.5:35b": e})])[0].display == "qwen3.5:35b"
    # an operator's alias is still described by what it is built on
    assert rows_of([doc({"minerva": entry([70, 70, 70])})])[0].display == "base (served as minerva)"


def test_the_default_latest_tag_is_not_an_alias() -> None:
    e = entry([70, 70, 70])
    e["identity"]["base_model"] = "glm-4.7-flash:latest"
    assert rows_of([doc({"glm-4.7-flash": e})])[0].display == "glm-4.7-flash"


def test_pass_interval_needs_repeats_and_is_seeded() -> None:
    from minerva_api.agent.evaluation.matrix import Row, pass_interval

    base = dict(
        source=0, model="m", weights="w", digest=None, thinking=None, reply_budget="",
        gpu_share=None, runs=30, passed=24, std=1.0, tool_selection=None, valid_arguments=None,
        completion=None, false_verified=0, no_tool_runs=0, cut_off=0, median_s=None, p95_s=None,
        tokens_out=None,
    )  # fmt: skip
    assert pass_interval(Row(repeats=[24], **base)) is None  # type: ignore[arg-type]
    row = Row(repeats=[7, 8, 9], **base)  # type: ignore[arg-type]
    lo, hi = pass_interval(row) or (0, 0)
    assert 0.65 <= lo <= 0.8 <= hi <= 0.9 and pass_interval(row) == (lo, hi)
