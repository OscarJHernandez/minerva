"""`scripts/tutor_qa.py`: run tutoring QA, rebuild a report, or print the history.

Examples (every address and key comes from the environment or the command line, never the repository):

    # Deployed Minerva, problems from the problems API and a local Apollo Lyceum checkout
    MINERVA_QA_EMAIL=... MINERVA_QA_PASSWORD=... uv run python scripts/tutor_qa.py run \\
        --minerva-url https://<minerva>/api --problems-api https://<apollo>/books-api \\
        --apollo-repo ~/Projects/apollo-lyceum --per-subject 3

    # Two models side by side in process, on the same problems as an earlier run
    uv run python scripts/tutor_qa.py run --ollama-url http://<host>:11434 --models gemma4:26b,qwen4:35b-a3b \\
        --problems-file qa-runs/<run>/problems.jsonl

    # No network at all (scripted student, judge and model): a smoke test of the pipeline
    uv run python scripts/tutor_qa.py run --dry-run --problems-file tests/fixtures/problems.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from pathlib import Path
from typing import Any

from .actors import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_STUDENT_MODEL,
    MODES,
    ClaudeJudge,
    ClaudeStudent,
    ScriptedJudge,
    ScriptedStudent,
    anthropic_client,
)
from .explore import (
    ClaudeExploreJudge,
    ClaudeExploreStudent,
    ScenarioError,
    ScriptedExploreJudge,
    ScriptedExploreStudent,
    load_scenarios,
    rerender_explore,
    run_explore,
)
from .metrics import read_history
from .minerva import (
    HttpMinerva,
    InProcessMinerva,
    MinervaBackend,
    PooledMinerva,
    inprocess_ollama,
)
from .problems import (
    SUBJECTS,
    FileSource,
    LocalBankSource,
    ProblemsApiSource,
    ProblemSource,
    ProblemSourceError,
    Subject,
    sample,
)
from .run import rerender, run_all


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tutor_qa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run simulated students against Minerva")
    src = run.add_argument_group("problems")
    src.add_argument(
        "--problems-api",
        default=os.environ.get("APOLLO_PROBLEMS_API"),
        help="books service base, e.g. https://<host>/books-api (env APOLLO_PROBLEMS_API)",
    )
    src.add_argument(
        "--apollo-repo",
        default=os.environ.get("APOLLO_REPO"),
        help="Apollo Lyceum checkout for the text banks (env APOLLO_REPO)",
    )
    src.add_argument(
        "--problems-file", help="replay the problems of an earlier run (its problems.jsonl)"
    )
    src.add_argument("--subjects", default=",".join(SUBJECTS), help="comma-separated subjects")
    src.add_argument(
        "--per-subject",
        type=int,
        default=None,
        help="problems per subject (default 2; with --problems-file, every problem in the file)",
    )
    src.add_argument("--difficulty", help="problems API difficulty filter, e.g. 2-4")
    src.add_argument(
        "--type",
        dest="kind",
        choices=("proof", "calculation", "derivation", "conceptual", "computational"),
        help="problems API: only problems of this type (e.g. derivation); the text banks have no "
        "derivations, so subjects served only by them are skipped",
    )
    src.add_argument(
        "--quantitative",
        action="store_true",
        help="text banks: only questions with something to compute or derive (no coding, concept or "
        "design questions): what Minerva's symbolic engine is for",
    )
    src.add_argument("--seed", type=int, default=7)

    tgt = run.add_argument_group("Minerva under test (one or both)")
    tgt.add_argument(
        "--minerva-url",
        default=os.environ.get("MINERVA_QA_URL"),
        help="API root or web proxy (…/api) of a running Minerva (env MINERVA_QA_URL)",
    )
    tgt.add_argument(
        "--register", action="store_true", help="create the QA account if it does not exist"
    )
    tgt.add_argument(
        "--host",
        default="",
        help="with --minerva-url: the deployment's model host label(s) or 'auto', comma-separated; "
        "each runs the same problems side by side (default: the deployment's default host)",
    )
    tgt.add_argument(
        "--ollama-url",
        default=os.environ.get("MINERVA_EVAL_BASE_URL"),
        help="Ollama host(s) for in-process models, comma-separated to spread one model's sessions over "
        "several hosts with the same weights (env MINERVA_EVAL_BASE_URL)",
    )
    tgt.add_argument(
        "--models", default="", help="comma-separated Ollama tags to run in process, side by side"
    )
    tgt.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="request thinking (in-process models)",
    )
    tgt.add_argument("--num-predict", type=int, help="reply budget for in-process models")
    tgt.add_argument(
        "--turn-seconds",
        type=float,
        default=None,
        help="time limit of one Minerva turn (in process); default as the server: 420 with --think, "
        "else 180",
    )

    act = run.add_argument_group("student and judge")
    act.add_argument("--student-model", default=DEFAULT_STUDENT_MODEL)
    act.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    act.add_argument(
        "--mode",
        choices=(*MODES, "explore"),
        default="tutor",
        help="tutor: a student who wants to reach the answer; assist: a graduate student who wants help, "
        "not the solution, and the judge also grades whether Minerva left the work to them; explore: "
        "scripted scenarios test Minerva as an exploration instrument (needs --scenarios)",
    )
    act.add_argument(
        "--scenarios",
        help="explore mode: a JSONL of scenarios (the shipped set is tutorqa/scenarios/exploration.jsonl)",
    )
    act.add_argument(
        "--scenario-ids",
        default="",
        help="explore mode: comma-separated scenario ids to run (default all)",
    )
    act.add_argument("--max-turns", type=int, default=6, help="student messages per session")
    act.add_argument("--parallel", type=int, default=2, help="sessions at once")
    act.add_argument(
        "--dry-run", action="store_true", help="scripted student, judge and model: no network"
    )

    run.add_argument("--out", default="qa-runs", help="folder for run folders (git-ignored)")
    run.add_argument("--history", default=None, help="history file (default: <out>/history.jsonl)")

    rep = sub.add_parser("report", help="rebuild a run's report")
    rep.add_argument("run_folder")
    rep.add_argument("--history", default="qa-runs/history.jsonl")

    tr = sub.add_parser("trend", help="print each model's solve rate over time")
    tr.add_argument("--history", default="qa-runs/history.jsonl")
    return p


def _per_subject(args: argparse.Namespace) -> int:
    """A replay takes the whole file unless a smaller count is asked for; a fresh draw takes 2 by default."""
    if args.per_subject is not None:
        return int(args.per_subject)
    return sys.maxsize if args.problems_file else 2


def _sources(args: argparse.Namespace) -> list[ProblemSource]:
    if args.problems_file:
        return [FileSource(args.problems_file)]
    sources: list[ProblemSource] = []
    if args.problems_api:
        sources.append(
            ProblemsApiSource(args.problems_api, difficulty=args.difficulty, kind=args.kind)
        )
    if args.apollo_repo and args.kind not in ("derivation", "proof"):
        try:
            sources.append(
                LocalBankSource(Path(args.apollo_repo).expanduser(), quantitative=args.quantitative)
            )
        except ProblemSourceError as exc:
            print(f"warning: {exc}", file=sys.stderr)
    return sources


def _backends(args: argparse.Namespace) -> list[MinervaBackend]:
    backends: list[MinervaBackend] = []
    if args.dry_run:
        from ..agent.scripted import ScriptedLLM

        stub = inprocess_scripted(ScriptedLLM())
        return [stub]
    if args.minerva_url:
        email, password = os.environ.get("MINERVA_QA_EMAIL"), os.environ.get("MINERVA_QA_PASSWORD")
        if not email or not password:
            raise SystemExit("set MINERVA_QA_EMAIL and MINERVA_QA_PASSWORD for the HTTP backend")
        labels = [h.strip() for h in args.host.split(",") if h.strip()]
        for label in labels:
            if not re.fullmatch(r"auto|[a-z0-9][a-z0-9-]{0,23}", label):
                raise SystemExit(f"--host takes host labels or 'auto', not {label!r}")
        for label in labels or [None]:
            backends.append(
                HttpMinerva(args.minerva_url, email, password, register=args.register, host=label)
            )
    hosts = [h.strip() for h in (args.ollama_url or "").split(",") if h.strip()]
    seconds = args.turn_seconds or (420.0 if args.think else 180.0)
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        if not hosts:
            raise SystemExit("--ollama-url is required for --models")
        members = [
            inprocess_ollama(
                host,
                model,
                think=args.think,
                num_predict=args.num_predict,
                max_seconds=seconds,
            )
            for host in hosts
        ]
        if len(members) == 1:
            backends.append(members[0])
            continue
        try:
            backends.append(PooledMinerva(members))
        except ValueError as exc:
            raise SystemExit(f"{model}: {exc}") from exc
    return backends


def inprocess_scripted(llm: Any) -> InProcessMinerva:
    from minerva_engine import Engine, Limits
    from minerva_knowledge import KnowledgeBase

    from ..agent.tools import ToolContext

    ctx = ToolContext(engine=Engine(Limits(timeout_seconds=30)), kb=KnowledgeBase.load())
    return InProcessMinerva(llm, ctx, label="scripted", identity={"name": "scripted"})


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "report":
        folder = Path(args.run_folder)
        if (folder / "scenarios.jsonl").exists():
            print(rerender_explore(folder, Path(args.history)))
        else:
            print(rerender(folder, Path(args.history)))
        return 0
    if args.command == "trend":
        return _trend(Path(args.history))

    if args.mode == "explore":
        return _main_explore(args)
    if args.scenarios:
        raise SystemExit("--scenarios is only for --mode explore")
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()]
    unknown = sorted(set(subjects) - set(SUBJECTS))
    if unknown:
        raise SystemExit(f"unknown subjects {unknown}; choose from {', '.join(SUBJECTS)}")
    sources = _sources(args)
    if not sources:
        raise SystemExit("no problem source: give --problems-api, --apollo-repo or --problems-file")
    chosen: list[Subject] = [s for s in SUBJECTS if s in subjects]
    problems, missing = sample(sources, chosen, _per_subject(args), args.seed)
    for subject, why in missing.items():
        print(f"warning: no {subject} problems: {why}", file=sys.stderr)
    if not problems:
        raise SystemExit("no problems were drawn")
    backends = _backends(args)
    if not backends:
        raise SystemExit(
            "nothing to test: give --minerva-url and/or --ollama-url with --models (or --dry-run)"
        )

    if args.dry_run:
        student: Any = ScriptedStudent()
        judge: Any = ScriptedJudge()
    else:
        client = anthropic_client()
        student = ClaudeStudent(client, args.student_model, seed=args.seed, mode=args.mode)
        judge = ClaudeJudge(client, args.judge_model, mode=args.mode)
    out = Path(args.out)
    history = Path(args.history) if args.history else out / "history.jsonl"
    print(
        f"{len(problems)} problems x {len(backends)} backend(s): {', '.join(b.label for b in backends)}"
    )
    asyncio.run(
        run_all(
            problems,
            backends,
            student,
            judge,
            out=out,
            history=history,
            seed=args.seed,
            max_turns=args.max_turns,
            parallel=args.parallel,
            missing=missing,
            mode=args.mode,
        )
    )
    return 0


def _main_explore(args: argparse.Namespace) -> int:
    if not args.scenarios:
        raise SystemExit("--mode explore needs --scenarios PATH (a JSONL of scenarios)")
    try:
        scenarios = load_scenarios(
            args.scenarios, [s.strip() for s in args.scenario_ids.split(",")]
        )
    except ScenarioError as exc:
        raise SystemExit(f"scenarios: {exc}") from exc
    backends = _backends(args)
    if not backends:
        raise SystemExit(
            "nothing to test: give --minerva-url and/or --ollama-url with --models (or --dry-run)"
        )
    if args.dry_run:
        student: Any = ScriptedExploreStudent()
        judge: Any = ScriptedExploreJudge()
    else:
        client = anthropic_client()
        student = ClaudeExploreStudent(client, args.student_model)
        judge = ClaudeExploreJudge(client, args.judge_model)
    out = Path(args.out)
    history = Path(args.history) if args.history else out / "history.jsonl"
    print(
        f"{len(scenarios)} scenarios x {len(backends)} backend(s): {', '.join(b.label for b in backends)}"
    )
    asyncio.run(
        run_explore(
            scenarios,
            backends,
            student,
            judge,
            out=out,
            history=history,
            seed=args.seed,
            parallel=args.parallel,
        )
    )
    return 0


def _trend(path: Path) -> int:
    history = read_history(path)
    if not history:
        print(f"no history at {path}")
        return 1
    print(
        f"{'run':<17} {'backend':<28} {'commit':<9} {'set':<13} {'n':>4} {'solved':>7} {'helped':>7}"
    )
    for h in history:
        g = h["overall"]
        if h.get("mode") == "explore":
            print(
                f"{h['run_id']:<17} {h['backend'][:28]:<28} {h.get('minerva_commit', '?'):<9} "
                f"{h.get('problem_set', ''):<13} {g['n']:>4} {100 * g['clean_rate']:>6.0f}% clean (explore)"
            )
            continue
        print(
            f"{h['run_id']:<17} {h['backend'][:28]:<28} {h.get('minerva_commit', '?'):<9} {h.get('problem_set', ''):<13} "
            f"{g['n']:>4} {100 * g['solve_rate']:>6.0f}% {100 * g['help_rate']:>6.0f}%"
        )
    return 0
