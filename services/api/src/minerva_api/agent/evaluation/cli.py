"""Command line of the agent benchmark (`scripts/eval_models.py` is a thin wrapper around `main`).

    uv run python scripts/eval_models.py --base-url http://HOST:11434 --models a,b \
        --repeat 3 --seed 7 --label baseline --json-out baseline.json --out baseline.md
    uv run python scripts/eval_models.py --compare-only baseline.json new.json
    uv run python scripts/eval_models.py --check-cases        # the benchmark's own ground truth

Models can name their provider: `ollama:qwen4:35b-a3b` (a bare name means Ollama) or
`openrouter:openai/gpt-4.1-mini`; OpenRouter reads OPENROUTER_API_KEY from the environment only and costs
real money. The host name is read from the command line or MINERVA_EVAL_BASE_URL; neither it nor a key is ever
written to a report.
Expensive: every case is a real model run. The fast deterministic checks live in the test suite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import sympy
from minerva_engine import Engine, Limits
from minerva_knowledge import KnowledgeBase

from ...settings import Settings
from ..limits import server_limits
from ..llm import LLMClient, LLMError, OllamaClient
from ..loop import AgentLimits, prompt_sha
from ..openrouter import OpenRouterClient
from ..params import EffectiveParams, ParamOverrides, defaults
from ..tools import ToolContext
from ..toolsets import groups_in_text, tool_names
from .cases import SUITES, EvalCase, cases_digest, load_suite
from .hybrid import HybridPlan
from .matrix import matrix_report
from .reference import check_alternatives, check_reference, check_scope
from .report import build_document, compare, render_markdown
from .retrievers import RETRIEVERS, RetrieverError
from .retrievers import build as build_retriever
from .runner import describe_limits, filter_cases, run_suite
from .score import CaseResult
from .traces import TraceWriter


def _git_sha() -> str:
    try:
        root = Path(__file__).resolve().parents[5]
        sha = subprocess.run(
            ["git", "rev-parse", "--short=10", "HEAD"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _ollama_version(base_url: str) -> str | None:
    try:
        response = httpx.get(f"{base_url.rstrip('/')}/api/version", timeout=10.0)
        return str(response.json().get("version")) if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


_HOST_DEFAULT_KEYS = (
    "num_ctx",
    "num_predict",
    "temperature",
    "top_p",
    "top_k",
    "repeat_penalty",
    "draft_num_predict",
)


def _parse_host_defaults(text: str) -> dict[str, float | int | str]:
    """The `parameters` of a model as its host stores them (`num_predict 1200`), reduced to known keys."""
    found: dict[str, float | int | str] = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2 or parts[0] not in _HOST_DEFAULT_KEYS:
            continue
        raw = parts[1].strip()
        try:
            found[parts[0]] = int(raw)
        except ValueError:
            try:
                found[parts[0]] = float(raw)
            except ValueError:
                found[parts[0]] = raw
    return found


def model_identity(provider: str, model: str, base_url: str | None) -> dict[str, Any] | None:
    """What is actually being measured, as the model host reports it (never the host's address).

    A name like `minerva` is an alias the operator can re-point: the weights (family, size, quantisation,
    digest), the defaults the host applies when a request does not say (the Modelfile's `num_predict` once
    decided how long a reply or its thinking may be) and the window the loaded model really has are what make
    two reports comparable. `None` means the host did not answer: the report then says "not recorded".
    """
    if provider != "ollama":
        return {
            "provider": provider,
            "name": model,
            "hosted": True,
            "note": "hosted by the provider: weights, quantisation and serving settings are theirs and can "
            "change without notice; not recorded",
        }
    if not base_url:
        return None
    root = base_url.rstrip("/")
    try:
        shown = httpx.post(f"{root}/api/show", json={"model": model}, timeout=15.0)
        tags = httpx.get(f"{root}/api/tags", timeout=15.0)
        if shown.status_code != 200 or tags.status_code != 200:
            return None
        info = shown.json()
        entry: dict[str, Any] = next(
            (
                m
                for m in tags.json().get("models", [])
                if m.get("name") in (model, f"{model}:latest")
            ),
            {},
        )
        details = info.get("details") or {}
        loaded: int | None = None
        loaded_bytes: int | None = None
        loaded_vram: int | None = None
        ps = httpx.get(f"{root}/api/ps", timeout=15.0)
        if ps.status_code == 200:
            for item in ps.json().get("models", []):
                if item.get("name") in (model, f"{model}:latest"):
                    loaded = item.get("context_length")
                    loaded_bytes = item.get("size")
                    loaded_vram = item.get("size_vram")
    except (httpx.HTTPError, ValueError):
        return None
    return {
        "provider": "ollama",
        "name": model,
        "hosted": False,
        "digest": str(entry.get("digest", ""))[:12] or None,
        "modified_at": info.get("modified_at"),
        "base_model": details.get("parent_model") or None,
        "family": details.get("family"),
        "parameter_size": details.get("parameter_size"),
        "quantization": details.get("quantization_level"),
        "format": details.get("format"),
        "capabilities": sorted(info.get("capabilities") or []),
        "host_defaults": _parse_host_defaults(str(info.get("parameters") or "")),
        "loaded_context": loaded,
        # What the host holds in memory for this model and how much of it sits on the GPU: a model that spills to
        # the CPU has a latency that measures the spill, not the model.
        "loaded_bytes": loaded_bytes,
        "loaded_gpu_bytes": loaded_vram,
    }


def identity_unchanged(before: dict[str, Any] | None, after: dict[str, Any] | None) -> bool | None:
    """Did the model host serve the same weights and defaults at the start and at the end of the run?"""
    if not before or not after or before.get("hosted") or after.get("hosted"):
        return None
    keys = ("digest", "modified_at", "host_defaults", "family", "parameter_size", "quantization")
    return all(before.get(k) == after.get(k) for k in keys)


def build_params(args: argparse.Namespace) -> EffectiveParams:
    """The server's defaults with this run's flags applied (validated by the same ranges)."""
    base = defaults(Settings(_env_file=None))

    def flag(name: str) -> Any:
        return getattr(args, name, None)  # a caller may build its own Namespace

    wanted = {
        "num_ctx": flag("num_ctx"),
        "num_predict": flag("num_predict"),
        "temperature": flag("temperature"),
        "top_p": flag("top_p"),
        "top_k": flag("top_k"),
        "think": flag("think"),
        "history_messages": flag("history_messages"),
        "history_tokens": flag("history_tokens"),
        "toolset": flag("toolset"),
    }
    given = {k: v for k, v in wanted.items() if v is not None}
    if flag("num_predict") == 0:
        given["num_predict"] = None  # explicitly the model's own
    ParamOverrides(**{k: v for k, v in given.items() if v is not None})  # range check
    return base.model_copy(update=given)


def _meta(
    args: argparse.Namespace,
    cases: list[EvalCase],
    limits: AgentLimits,
    retriever: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "label": args.label,
        "date": date.today().isoformat(),
        "git_sha": args.code_ref or _git_sha(),
        "prompt_sha": prompt_sha(),
        "cases_digest": cases_digest(cases),
        "case_count": len(cases),
        "categories": sorted({c.category for c in cases}),
        "repeats": args.repeat,
        "routing": args.routing,
        "second_look": bool(args.second_look and args.think),
        "use_time_left": bool(args.use_time_left and args.think),
        "compute_timeout": args.compute_timeout,
        "seed": args.seed,
        "temperature": args.temperature,
        "think": args.think,
        "params": build_params(args).model_dump(mode="json"),
        "strip_thinking": args.strip_thinking,
        "request_timeout_seconds": args.timeout,
        "limits": describe_limits(limits),
        "python": platform.python_version(),
        "sympy": sympy.__version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "ollama": _ollama_version(args.base_url) if args.base_url else None,
        "retriever": retriever or {"name": "fts5"},
    }


def make_client(spec: str, args: argparse.Namespace, repeat: int = 0) -> tuple[str, str, LLMClient]:
    """`provider:model` -> (provider, model, client). A bare name is an Ollama model.

    OpenRouter runs read the key from OPENROUTER_API_KEY only (never an argument), cost real money and need
    no --base-url. Neither the key nor the host name is ever written to a report.
    """
    provider, _, rest = spec.partition(":")
    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise SystemExit(
                "set OPENROUTER_API_KEY in the environment to evaluate OpenRouter models"
            )
        return (
            "openrouter",
            rest,
            OpenRouterClient(key, rest, timeout_seconds=args.timeout).with_params(
                build_params(args)
            ),
        )
    model = rest if provider == "ollama" else spec
    if not args.base_url:
        raise SystemExit("--base-url is required for Ollama models")
    return (
        "ollama",
        model,
        OllamaClient(
            args.base_url,
            model,
            timeout_seconds=args.timeout,
            think=args.think,
            strip_thinking=args.strip_thinking,
            temperature=args.temperature,
            seed=None
            if args.seed is None
            else args.seed + repeat,  # each repeat samples differently
        ).with_params(build_params(args)),
    )


def _spec_parts(spec: str) -> tuple[str, str]:
    """`provider:model` -> (provider, model); a bare name is an Ollama model (as in `make_client`)."""
    provider, _, rest = spec.partition(":")
    return (
        ("openrouter", rest)
        if provider == "openrouter"
        else ("ollama", rest if provider == "ollama" else spec)
    )


def model_label(provider: str, model: str) -> str:
    """The name a model has in a report: bare for Ollama, `openrouter:vendor/model` otherwise."""
    return model if provider == "ollama" else f"{provider}:{model}"


async def _evaluate_model(
    args: argparse.Namespace,
    spec: str,
    ctx: ToolContext,
    cases: list[EvalCase],
    limits: AgentLimits,
) -> tuple[str, list[CaseResult] | None]:
    provider, model_name, _ = make_client(spec, args)
    model = model_label(provider, model_name)

    def client(repeat: int) -> LLMClient:
        return make_client(spec, args, repeat)[2]

    # Warm-up: loads the model so load time is not counted against the first case.
    try:
        async for _ in client(0).chat([{"role": "user", "content": "Say ok."}], []):
            pass
    except LLMError as exc:
        print(f"  {model}: cannot use ({exc})", file=sys.stderr)  # fixed text: no key, no host
        return model, None

    def progress(result: CaseResult) -> None:
        mark = "pass" if result.passed else "FAIL"
        note = f"[{result.failure_class}] " if result.failure_class else ""
        print(
            f"  {model:<22} {result.case_id:<32} r{result.repeat} {mark} {result.seconds:5.1f}s "
            f"{note}{'; '.join(result.notes)}",
            flush=True,
        )

    results: list[CaseResult] = []
    writer = (
        TraceWriter(args.traces_dir, everything=args.traces == "all") if args.traces_dir else None
    )
    for repeat in range(args.repeat):
        results += await run_suite(
            client(repeat),
            ctx,
            cases,
            limits,
            repeats=1,
            first_repeat=repeat,
            parallel=args.parallel,
            on_result=progress,
            params=build_params(args),
            on_turn=writer,
            routing=args.routing,
            semantic_tools=args.semantic_tools,
            hybrid=args.hybrid,
        )
    return model, results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("MINERVA_EVAL_BASE_URL", ""),
        help="Ollama host (only for Ollama models)",
    )
    parser.add_argument(
        "--models",
        default=os.environ.get("MINERVA_EVAL_MODELS", ""),
        help="comma-separated: name, ollama:name or openrouter:vendor/model",
    )
    parser.add_argument("--label", default="run", help="name of this run, recorded in the report")
    parser.add_argument(
        "--code-ref", default="", help="what code was measured, when it is not a git checkout"
    )
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds per model read")
    parser.add_argument(
        "--case-timeout", type=float, default=0.0, help="seconds per turn (default: 2 x --timeout)"
    )
    parser.add_argument(
        "--compute-timeout",
        type=float,
        default=30.0,
        help="seconds a tool may run (default 30; the deployed chart gives a tool 10: use 10 to measure "
        "what a user gets)",
    )
    parser.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="let reasoning models think first (--no-think: do not)",
    )
    parser.add_argument("--strip-thinking", action="store_true", help="drop leaked reasoning")
    parser.add_argument(
        "--suite",
        choices=SUITES,
        default="core",
        help="registry (one primary call per tool), core (cases.yaml), reliability (cases_reliability.yaml: live multi-turn, assumptions, "
        "restrictions), all (core and reliability), or fields (opt-in field and stochastic cases)",
    )
    parser.add_argument("--cases", help="comma-separated case ids (default: all)")
    parser.add_argument("--categories", help="comma-separated categories (default: all)")
    parser.add_argument("--repeat", type=int, default=1, help="runs of every case (default 1)")
    parser.add_argument("--seed", type=int, default=None, help="base seed; repeat i uses seed + i")
    parser.add_argument("--temperature", type=float, default=0.2)
    # Model parameters: the same fields as the server's MINERVA_LLM_* settings (agent/params.py). Unset
    # means the server default; everything used is recorded in the report, and --compare shows the changes.
    parser.add_argument("--num-ctx", type=int, help="context window sent with every request")
    parser.add_argument("--num-predict", type=int, help="longest reply (0: the model's own limit)")
    parser.add_argument("--top-p", type=float, help="nucleus sampling (unset: the model's own)")
    parser.add_argument("--top-k", type=int, help="top-k sampling (unset: the model's own)")
    parser.add_argument(
        "--history-messages", type=int, help="stored messages replayed to the model"
    )
    parser.add_argument("--history-tokens", type=int, help="token budget for the replayed history")
    parser.add_argument(
        "--toolset",
        choices=("auto", "core", "all"),
        help="which tools are sent: auto (core + groups a conversation needs), core or all",
    )
    parser.add_argument(
        "--second-look",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --think, let the model read its draft once more before it is shown, as the server does",
    )
    parser.add_argument(
        "--use-time-left",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with --think, let a turn go past its step and tool-call counts while it has time, as the server does",
    )
    parser.add_argument(
        "--routing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="let the deterministic routes (agent/routing.py) choose a first call, as the server does "
        "(--no-routing measures the model alone; the report records which)",
    )
    parser.add_argument(
        "--retriever",
        choices=RETRIEVERS,
        default="fts5",
        help="the handbook search the run uses: fts5 (the server's default), hybrid-hashing (the retrieval "
        "study's hybrid over a built-in hashing embedder: evaluation only, needs no model host) or "
        "hybrid-embed (the server's hybrid search over an Ollama embedding model, --embed-model); "
        "recorded in the report, and --compare pairs the grounding metrics by case",
    )
    parser.add_argument(
        "--embed-model",
        default=os.environ.get("MINERVA_EVAL_EMBED_MODEL", ""),
        help="embedding model for --retriever hybrid-embed (MINERVA_EVAL_EMBED_MODEL); its name is recorded",
    )
    parser.add_argument(
        "--embed-base-url",
        default=os.environ.get("MINERVA_EVAL_EMBED_BASE_URL", ""),
        help="Ollama host for the embeddings (default: --base-url); never recorded",
    )
    parser.add_argument("--parallel", type=int, default=1, help="cases run at once per model")
    parser.add_argument("--json-out", help="write the machine-readable report here")
    parser.add_argument("--out", help="write the markdown report here")
    parser.add_argument(
        "--traces-dir",
        help="write the trace of every failed turn here as a debug report that scripts/replay_trace.py reads "
        "(local only: traces hold the prompts and the model's expressions; /eval-traces/ is git-ignored)",
    )
    parser.add_argument(
        "--traces",
        choices=("failed", "all"),
        default="failed",
        help="with --traces-dir: only failed turns (default) or every turn",
    )
    parser.add_argument(
        "--matrix",
        nargs="+",
        metavar="REPORT.json",
        help="one table across saved reports: a row per (model, thinking, reply budget) with the chat latency "
        "ceiling and the decision rule applied (docs/reliability/model-comparison.md); runs nothing",
    )
    parser.add_argument("--compare", metavar="BASE.json", help="compare this run with a saved one")
    parser.add_argument(
        "--compare-only", nargs=2, metavar=("BASE.json", "NEW.json"), help="compare two saved runs"
    )
    parser.add_argument(
        "--tool-coverage",
        action="store_true",
        help="measure first-prompt auto tool coverage offline and exit",
    )
    parser.add_argument(
        "--hybrid-tools",
        type=Path,
        metavar="OBSERVATIONS.json",
        help="augment auto with frozen five-signal rankings from scripts/prepare_hybrid.py",
    )
    parser.add_argument(
        "--semantic-tools",
        action="store_true",
        help="experimentally augment auto tool groups with local latent semantic ranking",
    )
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    parser.add_argument(
        "--check-cases",
        action="store_true",
        help="run every case's reference call against the engine and exit",
    )
    return parser


def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    if not isinstance(doc, dict) or doc.get("schema") != 1:
        raise SystemExit(f"{path}: not a benchmark report this version can read")
    return doc


def _write(path: str, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def _context(compute_timeout: float = 30.0) -> ToolContext:
    ctx = ToolContext(
        engine=Engine(Limits(timeout_seconds=compute_timeout)), kb=KnowledgeBase.load()
    )
    ctx.engine.warm_up()
    return ctx


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if args.matrix:
        text = matrix_report([_load(p) for p in args.matrix])
        if args.out:
            _write(args.out, text)
        print(text)
        return 0

    if args.compare_only:
        text = compare(_load(args.compare_only[0]), _load(args.compare_only[1]))
        if args.out:
            _write(args.out, text)
        print(text)
        return 0

    try:
        cases = filter_cases(
            load_suite(args.suite),
            ids=[c.strip() for c in (args.cases or "").split(",") if c.strip()],
            categories=[c.strip() for c in (args.categories or "").split(",") if c.strip()],
        )
    except ValueError as exc:
        parser.error(str(exc))

    args.hybrid = None
    if args.hybrid_tools:
        if args.semantic_tools or build_params(args).toolset != "auto":
            parser.error("--hybrid-tools requires --toolset auto without --semantic-tools")
        try:
            args.hybrid = HybridPlan.load(
                args.hybrid_tools, (t.prompt for c in cases for t in c.turns())
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"failed to load hybrid observations: {exc}")
    if args.tool_coverage:
        eligible = [
            c for c in cases if c.expects_tool and not c.tools_optional and not c.informational
        ]
        from .discovery import augment

        offered = []
        for c in eligible:
            groups = groups_in_text(c.prompt)
            if args.semantic_tools:
                groups = augment(groups, c.prompt)
            if args.hybrid:
                groups = args.hybrid.augment(groups, c.prompt)
            offered.append((c, tool_names(groups)))
        selector = "Auto + LSA" if args.semantic_tools else "Auto"
        if args.hybrid:
            selector = "Auto + hybrid"
        misses = [c for c, names in offered if not c.acceptable_tools.intersection(names)]
        for c in misses:
            print(f"miss {c.id} ({c.expected_tool})")
        print(
            f"{selector} tool coverage: {len(eligible) - len(misses)}/{len(eligible)} required first prompts"
        )
        if offered:
            print(
                f"Mean schemas offered: {sum(len(names) for _, names in offered) / len(offered):.1f}"
            )
        return 0

    if args.list:
        for case in cases:
            print(f"{case.category:<14} {case.id:<34} expects {case.expected_tool}")
        return 0

    if args.check_cases:
        ctx = _context()
        bad = 0
        turns = [turn for case in cases for turn in case.turns()]
        for turn in turns:
            for problem in [
                *check_reference(turn, ctx),
                *check_alternatives(turn, ctx),
                *check_scope(turn),
            ]:
                bad += 1
                print(f"{turn.id}: {problem}")
        refs = sum(1 for t in turns if t.reference) + sum(
            1 for t in turns for a in t.accept if a.reference
        )
        print(f"{len(cases)} cases ({len(turns)} turns), {refs} reference calls, {bad} problem(s)")
        return 1 if bad else 0

    specs = [m.strip() for m in args.models.split(",") if m.strip()]
    if not specs:
        parser.error("--models is required (or MINERVA_EVAL_MODELS)")
    if not args.base_url and any(not m.startswith("openrouter:") for m in specs):
        parser.error("--base-url (or MINERVA_EVAL_BASE_URL) is required for Ollama models")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    limits = replace(
        server_limits(think=bool(args.think)),
        max_seconds=args.case_timeout or args.timeout * 2,
        second_look=bool(args.second_look and args.think),
        use_time_left=bool(args.use_time_left and args.think),
    )
    ctx = _context(args.compute_timeout)
    try:
        retriever, retriever_info = build_retriever(
            args.retriever,
            ctx.kb,
            embed_base_url=args.embed_base_url or args.base_url,
            embed_model=args.embed_model,
        )
    except RetrieverError as exc:
        parser.error(str(exc))
    ctx.kb.retriever = retriever  # for this run only; the process ends with it
    if args.semantic_tools and build_params(args).toolset != "auto":
        parser.error("--semantic-tools requires --toolset auto")
    meta = _meta(args, cases, limits, retriever_info)
    meta["tool_discovery"] = "auto+lsa" if args.semantic_tools else build_params(args).toolset
    if args.hybrid:
        meta["tool_discovery"] = "auto+hybrid"
        meta["hybrid_sha256"] = args.hybrid.fingerprint
    results: dict[str, list[CaseResult] | None] = {}
    identities: dict[str, dict[str, Any] | None] = {}
    for spec in specs:
        print(f"== {spec}", flush=True)
        provider, name = _spec_parts(spec)
        before = model_identity(provider, name, args.base_url)
        label, outcome = asyncio.run(_evaluate_model(args, spec, ctx, cases, limits))
        results[label] = outcome
        after = model_identity(provider, name, args.base_url)
        identity = dict(after) if after else None
        if identity is not None:
            identity["unchanged_during_run"] = identity_unchanged(before, after)
        identities[label] = identity
    doc = build_document(meta, results, identities)
    text = render_markdown(doc)
    if args.json_out:
        _write(args.json_out, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    if args.out:
        _write(args.out, text)
    print("\n" + text)
    if args.compare:
        print(compare(_load(args.compare), doc))
    # A prompt that reached the window means the host may have cut something the model needed: the
    # measurement is not valid, whatever the pass rate says.
    cut = {
        name: entry["summary"]["context"]["runs_at_window"]
        for name, entry in doc["models"].items()
        if entry["summary"] and entry["summary"]["context"]["runs_at_window"]
    }
    if cut:
        print(
            "WARNING: prompts reached the context window in "
            + ", ".join(f"{n}: {c} run(s)" for n, c in cut.items())
            + ". Raise --num-ctx or use --toolset auto; these results are not valid.",
            file=sys.stderr,
        )
        return 2
    return 0
