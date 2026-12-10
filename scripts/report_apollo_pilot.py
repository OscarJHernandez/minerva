"""Run and report a private, fixed-input, paired Apollo research pilot."""

from __future__ import annotations

import argparse
import asyncio
import base64
import fcntl
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

ARMS = ("baseline", "candidate")
VERDICTS = ("decisive_verified", "partial", "correctly_identified_limit", "misleading")
HELPFUL = frozenset(VERDICTS[:3])
EVIDENCE_CHECKS = {
    "symbolic_zero",
    "numeric",
    "quadrature",
    "series_checks",
    "certified_enclosure",
    "structural",
    "dimensional",
}


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(doc: Any) -> bytes:
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def fingerprint(doc: Any) -> str:
    return sha256(json_bytes(doc))


def read_json(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_bytes())
    require(isinstance(doc, dict), f"{path.name} must contain a JSON object")
    return doc


def save_private(path: Path, doc: Any) -> None:
    """Replace a private checkpoint atomically, retaining its owner-only mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".apollo-pilot-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(json_bytes(doc))
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def lock_checkpoint(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    fd = os.open(lock, os.O_CREAT | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{path.name} already has a running writer") from exc
        yield


def load_inputs(manifest_path: Path, prompts_path: Path) -> dict[str, Any]:
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    require(manifest.get("schema_version") == 1, "unknown frozen manifest format")
    source_name = manifest.get("source", "problems-api")
    require(source_name in ("problems-api", "apollo-archive"), "unknown frozen source")
    archive = source_name == "apollo-archive"
    if archive:
        require(
            "pool_version" in manifest and manifest["pool_version"] is None,
            "archive manifest must have a null API pool version",
        )
    raw_problems = manifest_path.with_name("problems.jsonl").read_bytes()
    require(
        sha256(raw_problems) == manifest["problems_sha256"], "frozen problems file digest differs"
    )
    declared: dict[str, dict[str, str]] = {}
    groups: dict[str, list[dict[str, str]]] = {}
    for subject, stratum in manifest["strata"].items():
        groups[subject] = []
        for book in stratum["books"]:
            group = {"hash": book["hash"], "title": book["title"]}
            groups[subject].append(group)
            for problem in book["problems"]:
                if problem["status"] == "unavailable":
                    continue
                require(problem["status"] == "frozen", "unknown frozen problem status")
                pid = problem["id"]
                require(pid not in declared, f"duplicate frozen problem {pid}")
                declared[pid] = {
                    "subject": subject,
                    "book_hash": book["hash"],
                    "book_title": book["title"],
                    "source_sha256": problem["image_sha256"],
                }
    cases = {}
    for line in raw_problems.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row["id"]
        require(pid in declared and pid not in cases, f"unexpected or duplicate problem {pid}")
        source = declared[pid]
        meta = row["meta"]
        image = base64.b64decode(row["image_b64"], validate=True)
        require(
            row["source"] == source_name
            and pid.partition("/")[0] == f"{source_name}:{source['book_hash']}"
            and bool(pid.partition("/")[2])
            and meta["book_hash"] == source["book_hash"]
            and meta["book_title"] == source["book_title"]
            and (meta.get("pool_version") if archive else meta["pool_version"])
            == manifest["pool_version"]
            and meta["image_sha256"] == source["source_sha256"] == sha256(image),
            f"frozen source details disagree for {pid}",
        )
        if archive:
            require(
                row["subject"] == "physics" and meta.get("physics_topic") == source["subject"],
                f"archive physics topic disagrees for {pid}",
            )
        else:
            require(row["subject"] == source["subject"], f"frozen subject disagrees for {pid}")
        cases[pid] = source
    require(cases.keys() == declared.keys(), "manifest and frozen problem IDs differ")
    require(len(cases) == manifest["frozen_problem_count"], "manifest frozen problem count differs")

    prompts = read_json(prompts_path)
    require(prompts.keys() <= cases.keys(), "reviewed prompts contain unfrozen problem IDs")
    for pid, case in cases.items():
        review = prompts.get(pid)
        if review is None:
            continue
        require(
            review["source_sha256"] == case["source_sha256"],
            f"reviewed source digest differs for {pid}",
        )
        prompt, issue = review.get("prompt"), review.get("source_issue")
        require(
            bool(prompt) != bool(issue), f"provide exactly one prompt or source issue for {pid}"
        )
        if prompt:
            require(
                isinstance(prompt, str) and prompt.strip() and len(prompt) <= 4000,
                f"unclear or oversized fixed prompt for {pid}",
            )
            case["prompt"] = prompt
        else:
            require(isinstance(issue, str) and issue.strip(), f"empty source issue for {pid}")
            case["source_issue"] = issue

    return {
        "identity": {
            "manifest_sha256": sha256(raw_manifest),
            "problems_sha256": sha256(raw_problems),
            "reviewed_inputs_sha256": fingerprint(cases),
        },
        "cases": cases,
        "source": source_name,
        "groups": groups,
        "expected": manifest["expected_problem_count"],
        "shortfalls": manifest["shortfalls"],
    }


def case_identity(case: dict[str, str]) -> dict[str, str]:
    return {
        "source_sha256": case["source_sha256"],
        "book_hash": case["book_hash"],
        "prompt_sha256": sha256(case["prompt"].encode()),
    }


def build_fingerprint() -> str:
    """Hash the imported source trees, including the handbook data, in either checkout."""
    import minerva_api
    import minerva_engine
    import minerva_knowledge

    files = {}
    for package in (minerva_api, minerva_engine, minerva_knowledge):
        root = Path(package.__file__).resolve().parent
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yml", ".yaml", ".json", ".jsonl"}:
                files[f"{package.__name__}/{path.relative_to(root)}"] = sha256(path.read_bytes())
    return fingerprint(files)


def model_profile(base: str, model: str, identity: dict[str, Any]) -> dict[str, Any]:
    import httpx

    # The shared harness identity uses a 12-character display digest. The paired run needs all bits.
    response = httpx.get(base.rstrip("/") + "/api/tags", timeout=15)
    response.raise_for_status()
    digests = {
        row.get("digest")
        for row in response.json()["models"]
        if row.get("name") in {model, f"{model}:latest"}
    }
    require(len(digests) == 1, "Ollama must report one exact model digest")
    digest = next(iter(digests))
    require(
        isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest),
        "Ollama must report a full SHA-256 model digest",
    )
    require(
        digest.startswith(identity.get("digest") or "invalid"),
        "Ollama model changed during identification",
    )
    require(
        "qwen" in (identity.get("family") or "").lower(),
        "the model host did not report a Qwen family",
    )
    return {
        "digest": digest,
        **{
            key: identity.get(key)
            for key in ("name", "family", "parameter_size", "quantization", "host_defaults")
        },
    }


async def run_arm(args: argparse.Namespace, inputs: dict[str, Any]) -> None:
    from minerva_api.agent.evaluation.cases import NO_TOOL, EvalCase
    from minerva_api.agent.evaluation.cli import model_identity
    from minerva_api.agent.evaluation.runner import observe
    from minerva_api.tutorqa.minerva import inprocess_ollama, render_reply

    require(
        any("prompt" in case for case in inputs["cases"].values()), "no reviewed prompts to run"
    )
    require(bool(args.build_id.strip()), "build ID is empty")
    require(2048 <= args.num_ctx <= 262144, "num-ctx must be between 2048 and 262144")
    require(0 < args.num_predict <= 65536, "num-predict must be between 1 and 65536")
    for value in (args.model_seconds, args.compute_seconds, args.turn_seconds):
        require(math.isfinite(value) and value > 0, "time limits must be finite and positive")
    backend = inprocess_ollama(
        args.base_url,
        args.model,
        think=args.think,
        num_predict=args.num_predict,
        num_ctx=args.num_ctx,
        timeout=args.model_seconds,
        compute_timeout=args.compute_seconds,
        max_seconds=args.turn_seconds,
        seed=args.seed,
    )
    reported = model_identity("ollama", args.model, args.base_url) or {}
    model = model_profile(args.base_url, args.model, reported)
    require(
        model["digest"].startswith(backend.identity.get("digest") or "invalid"),
        "Ollama model changed while the Minerva backend was initialized",
    )
    header = {
        "version": 1,
        "arm": args.arm,
        "build_id": args.build_id,
        "build_sha256": build_fingerprint(),
        "inputs": inputs["identity"],
        "model": model,
        "settings": {
            "params": backend.params.model_dump(mode="json"),
            "limits": asdict(backend.limits),
            "compute_seconds": args.compute_seconds,
            "model_seconds": args.model_seconds,
            "seed": args.seed,
            "routing": backend.routing,
        },
    }
    run = {**header, "model_reconfirmed": False, "cases": {}}
    if args.output.exists():
        saved = read_json(args.output)
        require(all(saved.get(k) == v for k, v in header.items()), "resume metadata differs")
        validate_run(inputs, saved, args.arm, allow_checkpoint=True)
        run["cases"] = saved["cases"]
    save_private(args.output, run)
    try:
        for pid, case in inputs["cases"].items():
            if "prompt" not in case or pid in run["cases"]:
                continue
            check = EvalCase(
                id=pid,
                category="symbolic",
                prompt=case["prompt"],
                expected_tool=NO_TOOL,
                source="private fixed-input research pilot",
            )
            obs = await observe(
                backend.llm,
                check,
                backend.ctx,
                backend.limits,
                params=backend.params,
                routing=backend.routing,
            )
            run["cases"][pid] = {
                **case_identity(case),
                "seconds": obs.seconds,
                "error": obs.error or ("no_reply" if obs.final is None else ""),
                "reply": render_reply(obs.final),
                "message": obs.final,
                "partial_trace": obs.partial_trace,
                "tool_calls": len(obs.calls),
            }
            save_private(args.output, run)
    finally:
        await backend.close()
    after = model_identity("ollama", args.model, args.base_url) or {}
    require(
        model_profile(args.base_url, args.model, after) == model, "Ollama changed during this arm"
    )
    require(build_fingerprint() == header["build_sha256"], "Minerva source changed during this arm")
    run["model_reconfirmed"] = True
    save_private(args.output, run)


def validate_run(
    inputs: dict[str, Any], run: dict[str, Any], arm: str, *, allow_checkpoint: bool = False
) -> None:
    require(run.get("version") == 1 and run.get("arm") == arm, f"wrong {arm} run format or arm")
    require(
        run["inputs"] == inputs["identity"], f"{arm} run used different frozen sources or prompts"
    )
    require(
        allow_checkpoint or run.get("model_reconfirmed") is True,
        f"{arm} model identity was not reconfirmed",
    )
    require(
        isinstance(run.get("build_id"), str)
        and run["build_id"].strip()
        and re.fullmatch(r"[a-f0-9]{64}", run.get("build_sha256", "")),
        f"{arm} has no build identity",
    )
    require(
        re.fullmatch(r"[a-f0-9]{64}", run["model"].get("digest", "")),
        f"{arm} has no full model digest",
    )
    require(run.get("settings"), f"{arm} has no settings")
    for pid, observation in run["cases"].items():
        case = inputs["cases"].get(pid, {})
        require(
            "prompt" in case
            and all(observation.get(k) == v for k, v in case_identity(case).items()),
            f"{arm} has an unmatched observation for {pid}",
        )
        seconds = observation["seconds"]
        require(
            type(seconds) in (float, int) and math.isfinite(seconds) and seconds >= 0,
            f"{arm} has invalid time for {pid}",
        )
        calls = observation["tool_calls"]
        require(type(calls) is int and calls >= 0, f"{arm} has invalid tool-call count for {pid}")


def validate_pair(inputs: dict[str, Any], runs: dict[str, Any]) -> None:
    for arm in ARMS:
        validate_run(inputs, runs[arm], arm)
    left, right = (runs[arm] for arm in ARMS)
    require(
        left["build_id"] != right["build_id"] and left["build_sha256"] != right["build_sha256"],
        "paired arms must use distinct Minerva builds",
    )
    require(left["model"] == right["model"], "paired arms used different model profiles")
    require(left["settings"] == right["settings"], "paired arms used different settings")


def has_visible_reply(observation: dict[str, Any] | None) -> bool:
    return bool(observation and observation.get("message") and observation["reply"].strip())


def finish_reason(observation: dict[str, Any] | None) -> str:
    if observation is None:
        return "missing_run"
    stop = (observation.get("message") or {}).get("stop_reason")
    return stop or ("run_failure" if observation["error"] else "no_finish_recorded")


def template(inputs: dict[str, Any], runs: dict[str, Any]) -> dict[str, Any]:
    validate_pair(inputs, runs)
    return {
        "reviewer": "",
        "cases": {
            pid: {
                arm: {
                    "observation_sha256": fingerprint(runs[arm]["cases"][pid]),
                    "verdict": "not_assessed",
                    "rationale": "",
                    "evidence": [],
                    "interpretations": [],
                }
                for arm in ARMS
                if has_visible_reply(runs[arm]["cases"].get(pid))
            }
            for pid in inputs["cases"]
        },
    }


def trace(observation: dict[str, Any]) -> list[dict[str, Any]]:
    return (observation.get("message") or {}).get("trace") or observation.get("partial_trace") or []


def verified_step(step: dict[str, Any]) -> bool:
    evidence = step.get("evidence") or {}
    return (
        evidence.get("accepted") is True
        and evidence.get("check") in EVIDENCE_CHECKS
        and evidence.get("reason") == "verified"
    )


def read_review(
    pid: str,
    arm: str,
    observation: dict[str, Any],
    review: dict[str, Any],
) -> dict[str, Any]:
    label = f"{pid} ({arm})"
    require(
        review.get("observation_sha256") == fingerprint(observation), f"stale review for {label}"
    )
    verdict = review["verdict"]
    require(verdict in (*VERDICTS, "not_assessed", "source_issue"), f"unknown verdict for {label}")
    if verdict == "not_assessed":
        return {"status": verdict}
    rationale = review.get("rationale")
    require(
        isinstance(rationale, str) and rationale.strip(),
        f"independent rationale missing for {label}",
    )
    pointers = review.get("evidence", [])
    require(isinstance(pointers, list), f"evidence must be a list for {label}")
    steps = {step["id"]: step for step in trace(observation)}
    linked = []
    for pointer in pointers:
        require(
            pointer.get("turn") == 1 and pointer.get("trace_id") in steps,
            f"unknown tool evidence for {label}",
        )
        linked.append(steps[pointer["trace_id"]])
    if verdict == "decisive_verified":
        require(
            any(verified_step(step) for step in linked),
            f"decisive verdict needs a linked verified tool result for {label}",
        )
    # Independent review of what the model said about a result. A successful call cannot
    # establish that the reply preserved its sign, physical quantity or conditions.
    findings = review.get("interpretations", [])
    require(isinstance(findings, list), f"interpretations must be a list for {label}")
    message = observation.get("message") or {}
    card_ids = {
        block["card"]["id"]
        for block in message.get("blocks", [])
        if block.get("kind") == "card" and block.get("card")
    }
    for finding in findings:
        require(isinstance(finding, dict), f"invalid interpretation for {label}")
        trace_id = finding.get("trace_id")
        require(
            isinstance(trace_id, str)
            and trace_id in card_ids
            and verified_step(steps.get(trace_id, {})),
            f"interpretation needs a visible checked card for {label}",
        )
        excerpt = finding.get("excerpt")
        require(
            isinstance(excerpt, str) and excerpt.strip() and excerpt in (message.get("text") or ""),
            f"interpretation excerpt missing from the assistant's prose for {label}",
        )
        require(
            finding.get("assessment") in ("consistent", "contradicted", "outside_scope"),
            f"invalid interpretation assessment for {label}",
        )
    return {
        "status": verdict,
        "rationale": rationale,
        "evidence": pointers,
        "interpretations": findings,
    }


def useful_tool_timing(
    observation: dict[str, Any] | None,
    arm_row: dict[str, Any],
) -> tuple[float | None, str]:
    if not observation or arm_row["status"] not in VERDICTS:
        return None, "not_eligible"
    useful_ids = {
        pointer["trace_id"]
        for pointer in arm_row.get("evidence", [])
        if pointer.get("useful") is True
    }
    if not useful_ids:
        return None, "no_marked_tool_result"

    message = observation["message"]
    card_ids = {
        block["card"]["id"]
        for block in message.get("blocks") or []
        if block.get("kind") == "card" and block.get("card")
    }
    if not useful_ids <= card_ids:
        return None, "marked_result_card_missing"
    debug = message.get("debug") or {}
    completion_times: dict[str, set[int]] = {call_id: set() for call_id in useful_ids}
    for event in debug.get("events") or []:
        call_id = event.get("call_id")
        elapsed = event.get("t_ms")
        if (
            event.get("event") == "tool.completed"
            and call_id in completion_times
            and type(elapsed) is int
            and elapsed >= 0
        ):
            completion_times[call_id].add(elapsed)
    if any(len(times) != 1 for times in completion_times.values()):
        return None, "completion_events_dropped" if debug.get(
            "events_dropped"
        ) else "completion_time_missing"
    return min(next(iter(times)) for times in completion_times.values()) / 1000, "observed"


def assess(
    inputs: dict[str, Any], runs: dict[str, Any], reviews: dict[str, Any]
) -> list[dict[str, Any]]:
    review_cases = reviews["cases"]
    require(review_cases.keys() <= inputs["cases"].keys(), "reviews contain unfrozen problem IDs")
    rows = []
    for pid, case in inputs["cases"].items():
        row = {
            "id": pid,
            **{k: case[k] for k in ("subject", "book_hash", "book_title")},
            "arms": {},
        }
        if inputs["source"] == "apollo-archive":
            row.update(subject="physics", physics_topic=case["subject"])
        reviewed = review_cases.get(pid, {})
        require(reviewed.keys() <= set(ARMS), f"bad review arm for {pid}")
        for arm in ARMS:
            observation = runs[arm]["cases"].get(pid)
            review = reviewed.get(arm)
            if "source_issue" in case:
                arm_row = {"status": "source_issue", "rationale": case["source_issue"]}
            elif "prompt" not in case:
                arm_row = {"status": "missing_source_review"}
            elif has_visible_reply(observation):
                arm_row = {"status": "not_assessed"}
                if review is not None:
                    if review["verdict"] != "not_assessed":
                        require(
                            isinstance(reviews.get("reviewer"), str)
                            and reviews["reviewer"].strip(),
                            "reviewer identity is missing",
                        )
                    arm_row = read_review(pid, arm, observation, review)
            elif observation is None:
                arm_row = {"status": "missing_run"}
            else:
                arm_row = {"status": "run_failure" if observation["error"] else "no_visible_reply"}
            arm_row["finish_reason"] = finish_reason(observation) if "prompt" in case else "not_run"
            if observation is not None:
                if observation["error"]:
                    arm_row["run_error"] = observation["error"]
                arm_row.update(
                    tool_calls=observation["tool_calls"],
                    repeated_calls=sum(bool(step.get("repeated")) for step in trace(observation)),
                    first_helpful_reply_end_seconds=(
                        observation["seconds"] if arm_row["status"] in HELPFUL else None
                    ),
                )
            useful_seconds, timing_status = useful_tool_timing(observation, arm_row)
            arm_row.update(
                first_useful_tool_result_seconds=useful_seconds,
                useful_tool_timing_status=timing_status,
            )
            row["arms"][arm] = arm_row
        row["paired"] = all(
            row["arms"][arm]["status"] in VERDICTS
            and row["arms"][arm]["finish_reason"] == "completed"
            and not row["arms"][arm].get("run_error")
            for arm in ARMS
        )
        rows.append(row)
    return rows


def paired_timing_deltas(rows: list[dict[str, Any]], field: str) -> list[float]:
    deltas = []
    for row in rows:
        left, right = (row["arms"][arm][field] for arm in ARMS)
        if left is not None and right is not None:
            deltas.append(right - left)
    return deltas


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    paired = [row for row in rows if row["paired"]]
    result = {
        "frozen_n": len(rows),
        "paired_n": len(paired),
        "excluded_n": len(rows) - len(paired),
        "paired_transitions": dict(
            Counter(
                f"{row['arms']['baseline']['status']} -> {row['arms']['candidate']['status']}"
                for row in paired
            )
        ),
        "arms": {},
    }
    both_helpful = paired_timing_deltas(paired, "first_helpful_reply_end_seconds")
    both_useful = paired_timing_deltas(paired, "first_useful_tool_result_seconds")
    result["both_useful_tool_timed_n"] = len(both_useful)
    result["median_paired_useful_tool_result_delta_seconds"] = (
        statistics.median(both_useful) if both_useful else None
    )
    result["both_helpful_n"] = len(both_helpful)
    result["median_paired_helpful_reply_end_delta_seconds"] = (
        statistics.median(both_helpful) if both_helpful else None
    )
    for arm in ARMS:
        all_frozen = [row["arms"][arm] for row in rows]
        assessed = [row["arms"][arm] for row in paired]
        all_useful_times = [
            entry["first_useful_tool_result_seconds"]
            for entry in all_frozen
            if entry["first_useful_tool_result_seconds"] is not None
        ]
        times = [
            entry["first_helpful_reply_end_seconds"]
            for entry in assessed
            if entry["first_helpful_reply_end_seconds"] is not None
        ]
        useful_times = [
            entry["first_useful_tool_result_seconds"]
            for entry in assessed
            if entry["first_useful_tool_result_seconds"] is not None
        ]
        counts = Counter(entry["status"] for entry in assessed)
        interpretations = [
            {finding["assessment"] for finding in entry["interpretations"]}
            for entry in all_frozen
            if entry.get("interpretations")
        ]
        result["arms"][arm] = {
            "all_frozen_statuses": dict(Counter(entry["status"] for entry in all_frozen)),
            "interpretation_reviewed_replies": len(interpretations),
            "replies_with_contradicted_interpretation": sum(
                "contradicted" in s for s in interpretations
            ),
            "replies_with_out_of_scope_interpretation": sum(
                "outside_scope" in s for s in interpretations
            ),
            "all_frozen_observed_sessions": sum("tool_calls" in entry for entry in all_frozen),
            "all_frozen_tool_calls": sum(entry.get("tool_calls", 0) for entry in all_frozen),
            "all_frozen_repeated_calls": sum(
                entry.get("repeated_calls", 0) for entry in all_frozen
            ),
            "all_frozen_sessions_with_repeats": sum(
                entry.get("repeated_calls", 0) > 0 for entry in all_frozen
            ),
            "all_frozen_finish_reasons": dict(
                Counter(row["arms"][arm]["finish_reason"] for row in rows)
            ),
            "paired_verdict_counts": {verdict: counts[verdict] for verdict in VERDICTS},
            "paired_tool_calls": sum(entry["tool_calls"] for entry in assessed),
            "paired_repeated_calls": sum(entry["repeated_calls"] for entry in assessed),
            "paired_sessions_with_repeats": sum(entry["repeated_calls"] > 0 for entry in assessed),
            "all_frozen_useful_tool_timing_statuses": dict(
                Counter(row["arms"][arm]["useful_tool_timing_status"] for row in rows)
            ),
            "all_frozen_useful_tool_timed_n": len(all_useful_times),
            "all_frozen_median_first_useful_tool_result_seconds": (
                statistics.median(all_useful_times) if all_useful_times else None
            ),
            "useful_tool_timed_n": len(useful_times),
            "median_first_useful_tool_result_seconds": (
                statistics.median(useful_times) if useful_times else None
            ),
            "helpful_reply_end_n": len(times),
            "median_first_helpful_reply_end_seconds": statistics.median(times) if times else None,
        }
    return result


def report(inputs: dict[str, Any], runs: dict[str, Any], reviews: dict[str, Any]) -> dict[str, Any]:
    validate_pair(inputs, runs)
    rows = assess(inputs, runs, reviews)
    groups = {}
    archive = inputs["source"] == "apollo-archive"
    group_key = "physics_topic" if archive else "subject"
    for subject, books in inputs["groups"].items():
        subject_rows = [row for row in rows if row[group_key] == subject]
        groups[subject] = {
            **summarize(subject_rows),
            "books": {
                book["hash"]: {
                    "title": book["title"],
                    **summarize([row for row in subject_rows if row["book_hash"] == book["hash"]]),
                }
                for book in books
            },
        }
    return {
        "inputs": inputs["identity"],
        "source": inputs["source"],
        "reviewer": reviews.get("reviewer") or None,
        "builds": {arm: {k: runs[arm][k] for k in ("build_id", "build_sha256")} for arm in ARMS},
        "model": runs["baseline"]["model"],
        "settings": runs["baseline"]["settings"],
        "expected_frozen_n": inputs["expected"],
        "sampling_shortfalls": inputs["shortfalls"],
        "scope": (
            "Descriptive results for these frozen Apollo archive supplement cases. "
            if archive
            else "Descriptive results for these frozen Apollo API cases. "
        )
        + (
            "Per-arm counts use all frozen "
            "cases. Paired metrics require two completed, independently assessed replies. "
            "The sample does not estimate coverage across Apollo books or subject areas."
        ),
        "timing_definition": (
            "Elapsed wall time through the end of the first independently judged helpful reply. "
            "One fixed researcher message per session. This is a whole-reply proxy. "
            "The paired timing difference uses only completed pairs helpful in both arms."
        ),
        "useful_tool_timing_definition": (
            "Elapsed seconds from turn start to the earliest completed tool call marked useful "
            "by the reviewer in an assessed reply. A useful intermediate result can count when "
            "the reply identifies a limitation or misleads overall. Each marked result must "
            "have a saved result card and a matching completion event. Unobserved timestamps "
            "stay null. Paired differences use completed pairs timed in both arms."
        ),
        "call_count_definition": (
            "Tool calls are recorded tool-call events. Repeats are saved trace steps flagged "
            "repeated by Minerva. All-frozen totals sum recorded observations, including failed "
            "or incomplete replies, with the number of observed sessions reported separately."
        ),
        "repeated_call_definition": "Trace steps flagged repeated by Minerva within the fixed turn.",
        "overall": summarize(rows),
        ("topics" if archive else "subjects"): groups,
        "cases": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run or resume one arm in its Minerva checkout")
    review = commands.add_parser("review", help="write a blank, private adjudication template")
    aggregate = commands.add_parser("report", help="aggregate independently assessed matched pairs")
    for command in (run, review, aggregate):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--prompts", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for command in (review, aggregate):
        for arm in ARMS:
            command.add_argument(f"--{arm}", type=Path, required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--build-id", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--think", action=argparse.BooleanOptionalAction, default=False)
    run.add_argument("--num-predict", type=int, default=8192)
    run.add_argument("--num-ctx", type=int, default=32768)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--model-seconds", type=float, default=300.0)
    run.add_argument("--compute-seconds", type=float, default=10.0)
    run.add_argument("--turn-seconds", type=float, default=180.0)
    aggregate.add_argument(
        "--adjudications",
        type=Path,
        required=True,
        help='mark useful tool evidence pointers with "useful": true to measure result timing',
    )
    args = parser.parse_args()
    try:
        inputs = load_inputs(args.manifest, args.prompts)
        if args.command == "run":
            with lock_checkpoint(args.output):
                asyncio.run(run_arm(args, inputs))
            return
        runs = {arm: read_json(getattr(args, arm)) for arm in ARMS}
        if args.command == "review":
            require(not args.output.exists(), "review template output already exists")
            result = template(inputs, runs)
        else:
            result = report(inputs, runs, read_json(args.adjudications))
        save_private(args.output, result)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
