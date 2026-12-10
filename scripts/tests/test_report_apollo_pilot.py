"""Private pilot input binding, evidence, and matched-only denominators."""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SPEC = importlib.util.spec_from_file_location(
    "report_apollo_pilot", Path(__file__).resolve().parents[1] / "report_apollo_pilot.py"
)
assert SPEC and SPEC.loader
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)

BOOK = "book"
PID = "problems-api:book/001"
OTHER = "problems-api:book/002"
MISSING = "problems-api:book/003"


@pytest.fixture
def frozen(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    prompts_path = tmp_path / "review.json"
    problems_path = tmp_path / "problems.jsonl"
    rows = []
    reviewed = {}
    records = []
    for pid in (PID, OTHER, MISSING):
        image = pid.encode()
        digest = pilot.sha256(image)
        records.append(dict(id=pid, image_sha256=digest, status="frozen"))
        rows.append(
            {
                "id": pid,
                "subject": "physics",
                "source": "problems-api",
                "image_b64": base64.b64encode(image).decode(),
                "meta": {
                    "book_hash": BOOK,
                    "book_title": "Title",
                    "pool_version": "v",
                    "image_sha256": digest,
                },
            }
        )
        if pid != MISSING:
            reviewed[pid] = dict(source_sha256=digest, prompt=f"Fixed prompt for {pid}")
    records.append(dict(id="absent", image_sha256="", status="unavailable"))
    problems_path.write_bytes(b"".join(pilot.json_bytes(row) for row in rows))
    manifest_path.write_bytes(
        pilot.json_bytes(
            {
                "schema_version": 1,
                "pool_version": "v",
                "expected_problem_count": 4,
                "frozen_problem_count": 3,
                "problems_sha256": pilot.sha256(problems_path.read_bytes()),
                "shortfalls": [{"id": "absent"}],
                "strata": {
                    "physics": {"books": [{"hash": BOOK, "title": "Title", "problems": records}]}
                },
            }
        )
    )
    prompts_path.write_bytes(pilot.json_bytes(reviewed))
    return manifest_path, prompts_path


def test_source_and_prompt_digests_are_checked(frozen):
    manifest, prompts = frozen
    inputs = pilot.load_inputs(manifest, prompts)
    assert list(inputs["cases"]) == [PID, OTHER, MISSING]
    reviewed = pilot.read_json(prompts)
    reviewed[PID]["source_sha256"] = "0" * 64
    prompts.write_bytes(pilot.json_bytes(reviewed))
    with pytest.raises(ValueError, match="reviewed source digest differs"):
        pilot.load_inputs(manifest, prompts)
    manifest.with_name("problems.jsonl").write_text("different")
    with pytest.raises(ValueError, match="frozen problems file digest differs"):
        pilot.load_inputs(manifest, prompts)


def observation(inputs, pid, *, seconds=10, stop="completed"):
    return {
        **pilot.case_identity(inputs["cases"][pid]),
        "seconds": seconds,
        "tool_calls": 2,
        "error": "",
        "reply": "Fixed observed output",
        "message": {
            "stop_reason": stop,
            "text": "The result points forward.",
            "blocks": [{"kind": "card", "card": {"id": "verified", "type": "simplify"}}],
            "debug": {
                "events": [
                    {"event": "tool.completed", "call_id": "unrelated", "t_ms": 50},
                    {
                        "event": "tool.completed",
                        "call_id": "verified",
                        "t_ms": 1000 * (seconds - 9),
                    },
                    {"event": "tool.started", "call_id": "verified", "t_ms": 80},
                ],
            },
            "trace": [
                {
                    "id": "verified",
                    "evidence": {"accepted": True, "check": "symbolic_zero", "reason": "verified"},
                },
                {"id": "repeated", "repeated": True},
            ],
        },
    }


@pytest.fixture
def pair(frozen):
    inputs = pilot.load_inputs(*frozen)
    runs = {
        arm: {
            "version": 1,
            "arm": arm,
            "build_id": arm,
            "build_sha256": str(i) * 64,
            "inputs": inputs["identity"],
            "model": {"digest": "a" * 64},
            "settings": {"seed": 7},
            "model_reconfirmed": True,
            "cases": {
                PID: observation(inputs, PID, seconds=10 + i),
                OTHER: observation(inputs, OTHER, stop="completed" if i == 0 else "time_limit"),
            },
        }
        for i, arm in enumerate(pilot.ARMS)
    }
    adjudications = pilot.template(inputs, runs)
    adjudications["reviewer"] = "independent reviewer"
    reviews = adjudications["cases"][PID]
    reviews["baseline"].update(
        verdict="partial",
        rationale="The reference step needs one condition.",
        evidence=[{"turn": 1, "trace_id": "verified", "useful": True}],
    )
    reviews["candidate"].update(
        verdict="decisive_verified",
        rationale="The tool checked the whole requested step and retained the condition.",
        evidence=[{"turn": 1, "trace_id": "verified", "useful": True}],
    )
    adjudications["cases"][OTHER]["candidate"].update(
        verdict="misleading",
        rationale="An intermediate result helped, but the cut-off reply asserts an unchecked result.",
        evidence=[{"turn": 1, "trace_id": "verified", "useful": True}],
    )
    return inputs, runs, adjudications


def test_paired_metrics_exclude_incomplete_and_missing_reviews(pair):
    inputs, runs, adjudications = pair
    result = pilot.report(inputs, runs, adjudications)
    summary = result["overall"]
    assert summary["frozen_n"] == 3
    assert summary["paired_n"] == 1
    assert summary["both_helpful_n"] == 1
    assert summary["both_useful_tool_timed_n"] == 1
    assert summary["median_paired_useful_tool_result_delta_seconds"] == 1
    assert summary["arms"]["baseline"]["median_first_useful_tool_result_seconds"] == 1
    assert summary["arms"]["candidate"]["median_first_useful_tool_result_seconds"] == 2
    assert result["subjects"]["physics"]["books"][BOOK]["both_useful_tool_timed_n"] == 1
    assert summary["median_paired_helpful_reply_end_delta_seconds"] == 1
    assert summary["paired_transitions"] == {"partial -> decisive_verified": 1}
    assert summary["arms"]["candidate"]["all_frozen_statuses"] == {
        "decisive_verified": 1,
        "misleading": 1,
        "missing_source_review": 1,
    }
    assert summary["arms"]["candidate"]["all_frozen_finish_reasons"] == {
        "completed": 1,
        "time_limit": 1,
        "not_run": 1,
    }
    assert summary["arms"]["candidate"]["paired_verdict_counts"]["misleading"] == 0
    candidate = summary["arms"]["candidate"]
    assert candidate["all_frozen_observed_sessions"] == 2
    assert candidate["all_frozen_tool_calls"] == 4
    assert candidate["all_frozen_repeated_calls"] == 2
    assert candidate["all_frozen_sessions_with_repeats"] == 2
    assert candidate["all_frozen_useful_tool_timed_n"] == 2
    assert candidate["all_frozen_median_first_useful_tool_result_seconds"] == 1.5
    assert candidate["useful_tool_timed_n"] == 1
    misleading = result["cases"][1]["arms"]["candidate"]
    assert misleading["first_useful_tool_result_seconds"] == 1
    assert misleading["first_helpful_reply_end_seconds"] is None
    assert summary["arms"]["candidate"]["paired_tool_calls"] == 2
    assert summary["arms"]["candidate"]["paired_repeated_calls"] == 1
    assert result["subjects"]["physics"]["books"][BOOK]["paired_n"] == 1


def test_mismatched_prompts_and_settings_are_rejected(pair):
    inputs, runs, reviews = pair
    runs["candidate"]["settings"] = {"seed": 13}
    with pytest.raises(ValueError, match="different settings"):
        pilot.report(inputs, runs, reviews)
    runs["candidate"]["settings"] = runs["baseline"]["settings"]
    runs["candidate"]["cases"][PID]["prompt_sha256"] = "bad"
    with pytest.raises(ValueError, match="unmatched observation"):
        pilot.report(inputs, runs, reviews)


def test_decisive_verdict_requires_a_verified_trace_and_current_reply(pair):
    inputs, runs, reviews = pair
    review = reviews["cases"][PID]["candidate"]
    review["evidence"][0]["trace_id"] = "repeated"
    with pytest.raises(ValueError, match="needs a linked verified tool result"):
        pilot.report(inputs, runs, reviews)
    runs["candidate"]["cases"][PID]["reply"] = "changed"
    with pytest.raises(ValueError, match="stale review"):
        pilot.report(inputs, runs, reviews)


def test_private_output_is_atomically_replaced(tmp_path):
    output = tmp_path / "pilot-arm.json"
    pilot.save_private(output, {"state": "old"})
    pilot.save_private(output, {"state": "new"})
    assert json.loads(output.read_bytes()) == {"state": "new"}
    assert output.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == [output]


def test_another_writer_cannot_resume_same_checkpoint(tmp_path):
    output = tmp_path / "pilot-arm.json"
    with (
        pilot.lock_checkpoint(output),
        pytest.raises(ValueError, match="already has a running writer"),
        pilot.lock_checkpoint(output),
    ):
        raise AssertionError("second checkpoint writer acquired the lock")
    with pilot.lock_checkpoint(output):
        pass


@pytest.mark.parametrize("change_defaults", [False, True])
def test_resume_keeps_completed_observation_and_sends_only_fixed_prompt(
    frozen, monkeypatch, tmp_path, change_defaults
):
    import httpx
    from minerva_api.agent.evaluation import cli, runner
    from minerva_api.agent.evaluation.score import Observation
    from minerva_api.agent.loop import AgentLimits
    from minerva_api.tutorqa import minerva

    inputs = pilot.load_inputs(*frozen)
    args = argparse.Namespace(
        output=tmp_path / "arm.json",
        arm="baseline",
        build_id="build",
        model="qwen",
        base_url="unused",
        think=False,
        num_predict=256,
        num_ctx=2048,
        model_seconds=1,
        compute_seconds=1,
        turn_seconds=1,
        seed=7,
    )
    digest = "a" * 64
    backend_identity = {"digest": digest[:12], "name": args.model, "family": "qwen35moe"}
    reported = {**backend_identity, "host_defaults": {"num_predict": 128}}
    sent = []

    def model_identity(*_args):
        if change_defaults and len(sent) == 3:
            return {**reported, "host_defaults": {"num_predict": 256}}
        return reported

    def tags(url, **_kwargs):
        return httpx.Response(
            200,
            json={"models": [{"name": args.model, "digest": digest}]},
            request=httpx.Request("GET", url),
        )

    async def close():
        pass

    async def observe(_llm, case, _ctx, _limits, **_kwargs):
        sent.append(case.prompt)
        if len(sent) == 2:
            raise asyncio.CancelledError
        return Observation(final={"stop_reason": "completed", "text": "Result"}, seconds=2)

    backend = SimpleNamespace(
        llm=None,
        ctx=None,
        limits=AgentLimits(),
        routing=True,
        params=SimpleNamespace(model_dump=lambda **_: {"think": False}),
        identity=backend_identity,
        close=close,
    )
    monkeypatch.setattr(minerva, "inprocess_ollama", lambda *_a, **_k: backend)
    monkeypatch.setattr(runner, "observe", observe)
    monkeypatch.setattr(cli, "model_identity", model_identity)
    monkeypatch.setattr(httpx, "get", tags)
    monkeypatch.setattr(pilot, "build_fingerprint", lambda: "b" * 64)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(pilot.run_arm(args, inputs))
    checkpoint = pilot.read_json(args.output)
    assert list(checkpoint["cases"]) == [PID]
    assert checkpoint["model_reconfirmed"] is False
    if change_defaults:
        with pytest.raises(ValueError, match="Ollama changed during this arm"):
            asyncio.run(pilot.run_arm(args, inputs))
    else:
        asyncio.run(pilot.run_arm(args, inputs))
    restored = pilot.read_json(args.output)
    assert restored["cases"][PID] == checkpoint["cases"][PID]
    assert restored["model_reconfirmed"] is not change_defaults
    assert restored["model"]["host_defaults"] == {"num_predict": 128}
    assert sent == [inputs["cases"][pid]["prompt"] for pid in (PID, OTHER, OTHER)]


def test_useful_tool_timing_uses_first_marked_result_and_distinguishes_missing_evidence(pair):
    _, runs, _ = pair
    answer = runs["baseline"]["cases"][PID]
    message = answer["message"]
    message["blocks"].append({"kind": "card", "card": {"id": "faster", "type": "note"}})
    evidence = [
        {"turn": 1, "trace_id": "verified", "useful": True},
        {"turn": 1, "trace_id": "faster", "useful": True},
    ]
    assessed = {"status": "partial", "evidence": evidence}
    # A provider call ID must not be joined to the trace ID.
    assert pilot.useful_tool_timing(answer, assessed) == (None, "completion_time_missing")
    message["debug"]["events_dropped"] = 1
    assert pilot.useful_tool_timing(answer, assessed) == (None, "completion_events_dropped")
    message["debug"]["events"].append({"event": "tool.completed", "call_id": "faster", "t_ms": 887})
    assert pilot.useful_tool_timing(answer, assessed) == (0.887, "observed")
    message["blocks"].pop()
    assert pilot.useful_tool_timing(answer, assessed) == (None, "marked_result_card_missing")
    for pointer in evidence:
        pointer.pop("useful")
    assert pilot.useful_tool_timing(answer, assessed) == (None, "no_marked_tool_result")


def test_old_observation_without_debug_events_is_untimed(pair):
    _, runs, _ = pair
    answer = runs["baseline"]["cases"][PID]
    answer["message"].pop("debug")
    assessed = {
        "status": "partial",
        "evidence": [{"turn": 1, "trace_id": "verified", "useful": True}],
    }
    assert pilot.useful_tool_timing(answer, assessed) == (None, "completion_time_missing")


def archive_files(root, original, *, fault=""):
    """Build the archive variant of the fixture without modifying the API input."""
    manifest_path, prompts_path = original
    manifest = pilot.read_json(manifest_path)
    prompts = pilot.read_json(prompts_path)
    rows = [
        json.loads(line)
        for line in manifest_path.with_name("problems.jsonl").read_bytes().splitlines()
    ]
    topic = "classical-mechanics"
    problems_path = root / "problems.jsonl"
    archive_ids = {row["id"]: row["id"].replace("problems-api:", "apollo-archive:") for row in rows}
    manifest.update(source="apollo-archive", pool_version=None)
    manifest["strata"][topic] = manifest["strata"].pop("physics")
    for record in manifest["strata"][topic]["books"][0]["problems"]:
        record["id"] = archive_ids.get(record["id"], record["id"])
    prompts = {archive_ids[pid]: review for pid, review in prompts.items()}
    for row in rows:
        row.update(id=archive_ids[row["id"]], source="apollo-archive")
        row["meta"].pop("pool_version")
        row["meta"]["physics_topic"] = topic
    if fault == "source":
        rows[0]["source"] = "problems-api"
    elif fault == "topic":
        rows[0]["meta"]["physics_topic"] = "relativity"
    elif fault == "hash":
        rows[0]["meta"]["image_sha256"] = "0" * 64
    elif fault == "book":
        rows[0]["meta"]["book_hash"] = "different"
    elif fault == "namespace":
        old_id = rows[0]["id"]
        wrong_id = old_id.replace("apollo-archive:", "problems-api:")
        rows[0]["id"] = wrong_id
        manifest["strata"][topic]["books"][0]["problems"][0]["id"] = wrong_id
        prompts[wrong_id] = prompts.pop(old_id)
    elif fault == "marker":
        del manifest["source"]
    root.mkdir()
    problems_path.write_bytes(b"".join(pilot.json_bytes(row) for row in rows))
    manifest["problems_sha256"] = pilot.sha256(problems_path.read_bytes())
    manifest_path = root / "manifest.json"
    prompts_path = root / "prompts.json"
    manifest_path.write_bytes(pilot.json_bytes(manifest))
    prompts_path.write_bytes(pilot.json_bytes(prompts))
    return manifest_path, prompts_path


@pytest.mark.parametrize("fault", ["source", "topic", "hash", "book", "namespace", "marker"])
def test_archive_rejects_mismatched_frozen_provenance(tmp_path, frozen, fault):
    files = archive_files(tmp_path / "archive", frozen, fault=fault)
    with pytest.raises(
        ValueError, match=r"frozen source details disagree|archive physics topic disagrees"
    ):
        pilot.load_inputs(*files)


def test_archive_reports_separate_topic_and_book_denominators(tmp_path, frozen, pair):
    _, api_runs, _ = pair
    archive = pilot.load_inputs(*archive_files(tmp_path / "archive", frozen))
    archive_pid = PID.replace("problems-api:", "apollo-archive:")
    archive_runs = {
        arm: {
            **run,
            "inputs": archive["identity"],
            "cases": {archive_pid: observation(archive, archive_pid)},
        }
        for arm, run in api_runs.items()
    }
    mixed_runs = {"baseline": api_runs["baseline"], "candidate": archive_runs["candidate"]}
    with pytest.raises(ValueError, match="different frozen sources or prompts"):
        pilot.template(archive, mixed_runs)
    reviews = pilot.template(archive, archive_runs)
    reviews["reviewer"] = "independent reviewer"
    for arm in pilot.ARMS:
        reviews["cases"][archive_pid][arm].update(verdict="partial", rationale="One step remains.")
    result = pilot.report(archive, archive_runs, reviews)
    assert result["source"] == "apollo-archive"
    assert "subjects" not in result
    assert result["overall"]["frozen_n"] == 3
    assert result["topics"]["classical-mechanics"]["paired_n"] == 1
    assert result["topics"]["classical-mechanics"]["books"][BOOK]["frozen_n"] == 3
    assert result["cases"][0]["subject"] == "physics"
    assert result["cases"][0]["physics_topic"] == "classical-mechanics"


def test_timing_accepts_a_reviewer_marked_limitation_card(pair):
    _, runs, _ = pair
    answer = runs["baseline"]["cases"][PID]
    answer["message"]["blocks"][0]["card"]["type"] = "error"
    review = {
        "status": "correctly_identified_limit",
        "evidence": [{"turn": 1, "trace_id": "verified", "useful": True}],
    }
    assert pilot.useful_tool_timing(answer, review) == (1, "observed")


def test_interpretation_binds_to_the_card_and_actual_prose(pair):
    inputs, runs, reviews = pair
    finding = {"trace_id": "verified", "excerpt": "points forward", "assessment": "contradicted"}
    reviews["cases"][OTHER]["candidate"]["interpretations"] = [finding, dict(finding)]
    summary = pilot.report(inputs, runs, reviews)["overall"]["arms"]
    assert summary["candidate"]["interpretation_reviewed_replies"] == 1
    assert summary["candidate"]["replies_with_contradicted_interpretation"] == 1
    assert summary["baseline"]["interpretation_reviewed_replies"] == 0
    for changes, error in [
        ({"trace_id": "repeated"}, "visible checked card"),
        ({"excerpt": "points backward"}, "assistant's prose"),
        ({"assessment": "passed"}, "invalid interpretation assessment"),
    ]:
        reviews["cases"][OTHER]["candidate"]["interpretations"] = [{**finding, **changes}]
        with pytest.raises(ValueError, match=error):
            pilot.report(inputs, runs, reviews)
