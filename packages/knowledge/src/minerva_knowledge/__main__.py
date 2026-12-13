"""Command line: `python -m minerva_knowledge verify` checks every entry."""

from __future__ import annotations

import sys
from dataclasses import replace

from .checks import run_check
from .loader import load_entries


def _flag(args: list[str], name: str) -> str | None:
    if name in args:
        index = args.index(name)
        if index + 1 < len(args):
            return args[index + 1]
    return None


def _distribution_benchmark(args: list[str]) -> int:
    import json
    from pathlib import Path

    from minerva_engine import Engine, Limits

    from .distribution_benchmark import (
        compare,
        format_distribution_report,
        run_distribution_benchmark,
    )
    from .kb import KnowledgeBase

    report = run_distribution_benchmark(
        KnowledgeBase.load(), Engine(Limits(timeout_seconds=30, max_concurrency=2))
    )
    print(format_distribution_report(report))
    document = report.to_json(label=_flag(args, "--label") or "")
    out = _flag(args, "--json")
    if out:
        Path(out).write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {out}")
    regressed = False
    baseline = _flag(args, "--compare")
    if baseline:
        text, regressed = compare(json.loads(Path(baseline).read_text(encoding="utf-8")), document)
        print("\n== comparison with " + baseline + " ==\n" + text)
    return 1 if report.failures or regressed else 0


def _retrieval_benchmark(args: list[str]) -> int:
    import json
    from pathlib import Path

    from . import retrieval_benchmark as rb
    from .kb import KnowledgeBase
    from .retrieval_study import calibrate, make_embedder

    kb = KnowledgeBase.load()
    if "--calibrate" in args:  # searches the fusion settings on the dev split only
        for label, name, methods in (
            ("hashing", "hashing", ("rrf", "weighted")),
            ("lsa", "lsa", ("rrf", "weighted")),
            ("hashing-weighted", "hashing", ("weighted",)),
        ):
            found = calibrate(
                kb.entries, make_embedder(name, kb.entries), kb.retriever, methods=methods
            )
            print(label, json.dumps({k: found[k] for k in ("chosen", "chosen_dev", "lexical_dev")}))
        return 0
    url, model = _flag(args, "--embed-url"), _flag(args, "--embed-model")
    if (
        url and model
    ):  # a real embedding model on the operator's Ollama: calibrate on dev, report both splits
        from .dense import OllamaEmbedder

        study_doc = rb.embedder_study(kb.entries, kb.retriever, OllamaEmbedder(url, model))
        out = _flag(args, "--json")
        text = json.dumps(study_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if out:
            Path(out).write_text(text, encoding="utf-8")
            print(f"wrote {out}")
        else:
            print(text)
        return 0
    json_path = Path(_flag(args, "--json") or rb.JSON_PATH)
    md_path = Path(_flag(args, "--md") or rb.MD_PATH)
    ids = [e.id for e in kb.entries]
    check = "--check" in args
    document = rb.encode(rb.build_document(kb, latency=not check), ids)
    study = json_path.with_name("retrieval_study.json")
    if study.exists():
        document["studies"] = json.loads(study.read_text(encoding="utf-8"))
    if check:
        committed = json.loads(json_path.read_text(encoding="utf-8"))
        problems = rb.check_document(committed, document)
        if md_path.exists() and md_path.read_text(encoding="utf-8") != rb.format_markdown(
            committed
        ):
            problems.append("the Markdown report is not the one the committed JSON makes")
        for p in problems:
            print("differs:", p)
        print(
            "retrieval benchmark: "
            + ("OUT OF DATE" if problems else "matches the committed report")
        )
        return 1 if problems else 0
    text = rb.format_markdown(document)
    if "--write" in args:
        json_path.write_text(rb.dumps(document), encoding="utf-8")
        md_path.write_text(text, encoding="utf-8")
        print(f"wrote {json_path} and {md_path}")
    else:
        print(text)
    return 0


def _stat_benchmark(args: list[str]) -> int:
    import json
    from pathlib import Path

    from minerva_engine import Engine, Limits

    from .stat_benchmark import compare, format_report, run_stat_benchmark

    report = run_stat_benchmark(
        Engine(Limits(timeout_seconds=30, max_concurrency=2)), group=_flag(args, "--group")
    )
    print(format_report(report))
    document = report.to_json(label=_flag(args, "--label") or "")
    out = _flag(args, "--json")
    if out:
        Path(out).write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"wrote {out}")
    regressed = False
    baseline = _flag(args, "--compare")
    if baseline:
        text, regressed = compare(json.loads(Path(baseline).read_text(encoding="utf-8")), document)
        print("\n== comparison with " + baseline + " ==\n" + text)
    return 1 if report.failures or report.stale_pending or regressed else 0


def _benchmark(args: list[str] | None = None) -> int:
    from minerva_engine import Engine, Limits

    if args and _flag(args, "--only") == "distributions":
        return _distribution_benchmark(args)

    from .benchmark import (
        format_report,
        format_retrieval,
        format_search,
        format_transform_report,
        run_benchmark,
        run_retrieval,
        run_search_benchmark,
        run_transform_benchmark,
    )
    from .kb import KnowledgeBase

    kb = KnowledgeBase.load()
    engine = Engine(Limits(timeout_seconds=30, max_concurrency=2))
    report = run_benchmark(kb, engine)
    print(format_report(report))
    print("\n== retrieval quality ==")
    print(format_retrieval(run_retrieval(kb, engine)))
    print("\n== text search ==")
    search = run_search_benchmark(kb)
    print(format_search(search))
    print("\n== multi-step transformations ==")
    chains = run_transform_benchmark(kb, engine)
    print(format_transform_report(chains))
    print("\n== distribution calculus ==")
    distributions = _distribution_benchmark(args or [])
    search_failed = any(not r.passed for r in search)
    return 1 if report.failures or chains.failures or distributions or search_failed else 0


def _matrix_benchmark(args: list[str]) -> int:
    from pathlib import Path

    from minerva_engine import Engine, Limits

    from .matrix_benchmark import (
        convergence_line,
        format_markdown,
        format_report,
        run_matrix_benchmark,
        write_section,
    )

    def option(name: str, default: str) -> str:
        return args[args.index(name) + 1] if name in args else default

    repeat = int(option("--repeat", "1"))
    engine = Engine(Limits(timeout_seconds=20, max_concurrency=2))
    report = run_matrix_benchmark(engine, repeat=repeat)
    print(format_report(report, trace="--trace" in args))
    extra: list[str] = []
    if "--convergence" in args:
        extra = [convergence_line()]
        print(extra[0])
    if "--out" in args:
        label = option("--section", "current")
        write_section(
            Path(option("--out", "")), label, format_markdown(report, label, repeat, extra)
        )
        print(f"\nwrote section '{label}' to {option('--out', '')}")
    return 1 if report.failures or report.stale_pending else 0


def _step_benchmark(argv: list[str]) -> int:
    """Controlled-transformation cases. `--adapter existing|steps`, `--repeat N` and `--timing` for the
    local latency run, `--write-baseline` to record the existing functionality's pass/fail."""
    from minerva_engine import Engine, Limits

    from .kb import KnowledgeBase
    from .loader import DATA_DIR
    from .step_benchmark import (
        ADAPTERS,
        BASELINE_FILE,
        baseline_json,
        format_step_report,
        run_step_benchmark,
    )

    def option(name: str, default: str) -> str:
        return (
            argv[argv.index(name) + 1]
            if name in argv and argv.index(name) + 1 < len(argv)
            else default
        )

    adapter = option("--adapter", "steps" if "steps" in ADAPTERS else "existing")
    if adapter not in ADAPTERS:
        print(f"unknown adapter {adapter!r}; choose from {sorted(ADAPTERS)}", file=sys.stderr)
        return 2
    repeat = int(option("--repeat", "1"))
    timing = "--timing" in argv or repeat > 1
    kb = KnowledgeBase.load()
    engine = Engine(Limits(timeout_seconds=30, max_concurrency=2))
    report = run_step_benchmark(kb, engine, adapter, repeat=repeat)
    print(format_step_report(report, timing=timing))
    if "--write-baseline" in argv:
        if adapter != "existing":
            print(
                "the baseline records the existing functionality: use --adapter existing",
                file=sys.stderr,
            )
            return 2
        (DATA_DIR / BASELINE_FILE).write_text(baseline_json(report), encoding="utf-8")
        print(f"wrote {BASELINE_FILE}")
        return 0
    return 1 if report.failures and adapter == "steps" else 0


def _generate(check: bool) -> int:
    from minerva_engine import Engine, Limits

    from . import generate

    generated = generate.build(
        generate.SEEDS, Engine(Limits(timeout_seconds=30, max_concurrency=2))
    )
    for rejection in generated.rejected:
        print(f"REJECTED {rejection.seed_id}: {rejection.reason}", file=sys.stderr)
    if generated.rejected:
        print(f"{len(generated.rejected)} seed(s) rejected; nothing written.", file=sys.stderr)
        return 1
    if check:
        stale = generate.stale_files(generated)
        for name in stale:
            print(f"STALE {name}: run `python -m minerva_knowledge generate`", file=sys.stderr)
        print(f"{generated.count} generated entries, {len(stale)} stale file(s)")
        return 1 if stale else 0
    for path in generate.write(generated):
        print(f"wrote {path.name}")
    print(f"{generated.count} generated entries")
    return 0


def main(argv: list[str]) -> int:
    command = argv[0] if argv else "verify"
    if command == "benchmark":
        return _benchmark(argv[1:])
    if command == "retrieval-benchmark":
        return _retrieval_benchmark(argv[1:])
    if command == "stat-benchmark":
        return _stat_benchmark(argv[1:])
    if command == "matrix-benchmark":
        return _matrix_benchmark(argv[1:])
    if command == "step-benchmark":
        return _step_benchmark(argv[1:])
    if command == "generate":
        return _generate(check="--check" in argv[1:])
    if command != "verify":
        print(
            "usage: python -m minerva_knowledge verify | benchmark [--only distributions] "
            "[--json PATH] [--compare BASELINE.json] [--label NAME] | matrix-benchmark "
            "[--repeat N] [--trace] [--convergence] [--section LABEL] [--out FILE] | "
            "stat-benchmark [--group G] [--json PATH] [--compare BASELINE.json] [--label NAME] | "
            "step-benchmark [--adapter existing|steps] [--repeat N] [--timing] [--write-baseline] | "
            "generate [--check] | retrieval-benchmark [--write|--check|--calibrate] [--json PATH] [--md PATH]",
            file=sys.stderr,
        )
        return 2
    entries = load_entries()
    failures = 0
    stated = 0
    for entry in entries:
        report = run_check(entry)
        # `symbolic` means a symbolic zero was found, not only numeric agreement.
        if entry.verification == "symbolic" and report.passed and not report.symbolic_proof:
            report = replace(
                report,
                passed=False,
                detail="declared symbolic but no symbolic zero: " + report.detail,
            )
        mark = "ok  " if report.passed else "FAIL"
        if entry.verification == "stated":
            stated += 1
        print(f"{mark} {entry.id:<40} {entry.verification:<11} {report.detail}")
        failures += 0 if report.passed else 1
    print(f"\n{len(entries)} entries, {failures} failed, {stated} stated (unchecked)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
