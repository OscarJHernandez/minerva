# Licensing assessment

**Status: provisional.** The repository is Apache-2.0 (the `LICENSE` file from the initial commit).
This document records the compatibility analysis. It is an engineering assessment, not legal advice;
have a lawyer review it before relying on it for anything that matters (for example distributing
container images that contain GPL software).

## Decision

Keep **Apache-2.0** for now. Cadabra 2 and SageMath are **not** dependencies, are not vendored and are
not imported anywhere. The decision must be revisited **before** any of these happens:

1. Minerva code imports `cadabra2` / `sage.*` in the same process, or shares in-memory objects with them.
2. A Minerva artifact that is *distributed* (a public container image, a release tarball, a package)
   contains Cadabra or Sage.
3. Minerva copies Cadabra/Sage source into this repository.

## Why this matters: Apache-2.0 and GPL

- Apache-2.0 is **one-way compatible** with GPL-3.0: Apache-2.0 code can be included in a GPL-3.0 work,
  but GPL-3.0 code cannot be relicensed as Apache-2.0. A combined work that is distributed must satisfy
  the GPL for the whole combination.
- Apache-2.0 is **not** compatible with GPL-2.0-only. SageMath is GPL-2.0-or-later overall (verify the
  current statement and per-component licences at integration time), which permits use under GPL-3.0.

## SageMath `ore_algebra` (GPL) and creative telescoping

`ore_algebra` implements holonomic algorithms (Ore algebras, creative telescoping for general holonomic
integrands, recurrences, hypergeometric summation) and is the natural backend to investigate for the parts of
[creative-telescoping.md](creative-telescoping.md) that Minerva does not implement. It runs inside SageMath and is
GPL-licensed, so the rules above apply: it is **not** a dependency, is not imported, vendored or bundled, and the
default Apache-2.0 distribution and its images must not contain it. The extension point is the `Telescoper`
protocol in `creative_telescoping/search.py`; whatever a backend proposes still passes `certificate.verify`, so it
need not be trusted. If it is ever used it must be an optional backend in a separate process over a narrow text
protocol, with the maintainer's licence decision recorded here first.

## Cadabra 2 (GPL-3.0)

What we know from upstream: Cadabra 2 is licensed GPL-3.0 and exposes a Python module (`cadabra2`) and a
notebook interface.

A separate process or service does **not automatically** solve the problem:

| Scenario | Assessment |
| --- | --- |
| Importing `cadabra2` inside the API or engine process | The combination is a single program. If distributed, the whole must be offered under GPL-3.0. **Avoid.** |
| Separate process, narrow text/JSON protocol (expression strings in, strings out) | Generally treated as separate programs communicating at arm's length (FSF FAQ on pipes, sockets and command-line arguments), but this is a matter of degree: exchanging complex internal data structures makes it look like one program. Keep the protocol minimal and documented. |
| Running Cadabra on **our own server** for users, without distributing it | GPL-3.0 (unlike AGPL) has no network-use clause; hosting does not by itself trigger source obligations. |
| **Distributing** an image or bundle that contains Cadabra (including pushing a public image to a registry) | That is conveying Cadabra: its licence terms (source offer, notices, GPL-3.0 text) apply to the Cadabra part, and a combined distribution must not impose extra restrictions. |

Recommended integration approach when the time comes:

1. Cadabra stays an **optional, user-installed backend** behind the `SymbolicBackend` interface, discovered at
   runtime; Minerva's default images do not contain it.
2. Communicate over a narrow, documented protocol (text in, text out), never by sharing Python objects.
3. Publish no public images that contain Cadabra unless the GPL obligations for that image are met
   (source for Cadabra, notices, licence text) and reviewed.
4. If tighter coupling is ever required (in-process use, shared data structures), either relicense the
   combined work under GPL-3.0-or-later or do not couple.

## SageMath / SageManifolds

SageMath is GPL (v2 or later overall, per its documentation; individual components vary). The same
reasoning applies: optional backend, separate process, narrow protocol, no distribution of Sage inside
Minerva artifacts without a compliance review. Confirm the exact licence of the SageManifolds components
you intend to use.

Minerva's own differential geometry (`minerva_engine.geometry`: metrics, connections, curvature, geodesics in
explicit coordinates) is written on SymPy and mpmath (BSD-3-Clause) and uses neither Sage nor
SageManifolds, so it adds no copyleft obligation. `sympy.diffgeom` is used only by the benchmark as an
independent reference.

## Current dependencies

Collected from installed package metadata (Python) and `pnpm licenses` (production JavaScript).

**Python (runtime + dev tooling in the lockfile):** MIT, BSD-2/3-Clause, Apache-2.0, ISC, MIT-0,
Unlicense, PSF-2.0, plus:

| Package | Licence | Note |
| --- | --- | --- |
| `psycopg`, `psycopg-binary` | LGPL-3.0-only | Used unmodified as a library. Compatible with an Apache-2.0 project; anyone distributing a build must permit replacing the library (satisfied by shipping it as an ordinary installed package). `psycopg-binary` bundles `libpq` (PostgreSQL licence). Alternative if this becomes a concern: `asyncpg` (Apache-2.0) with an async API |
| `certifi`, `pathspec`, `hypothesis` | MPL-2.0 | File-level copyleft; used unmodified. `hypothesis` (property-based tests) is a development dependency only; it is not installed in the production images |
| `sympy`, `mpmath` | BSD-3-Clause | Core computation |
| `scipy`, `numpy` | BSD-3-Clause (numpy also lists 0BSD, MIT, Zlib, CC0-1.0 for parts) | Numerical ODE and boundary-value solvers (`minerva_engine.ode`). The scipy wheel bundles `libgfortran` and `libgcc` under GPL-3.0-or-later WITH the GCC Runtime Library Exception, which allows combining them with software under any licence; they are shared libraries inside the wheel, unmodified. Imported lazily, only inside the sandboxed ODE operations. Not used to check its own results: the independent checks are the hand-written integrator and mpmath |
| `python-flint` (with FLINT, Arb, GMP, MPFR) | wrapper MIT; FLINT LGPL-3.0-or-later (Arb is part of FLINT 3), GMP LGPL-3.0-or-later / GPL-2.0-or-later dual, MPFR LGPL-3.0-or-later | Certified point enclosures (`minerva_engine.certified`, evidence class `certified_enclosure`). Installed from the PyPI wheels: the libraries are shared objects inside the wheel, unmodified and dynamically linked, never vendored or statically linked, so a user can replace them (the LGPL condition). Any redistributed image carries their licence notices (the wheel ships them in its `.dist-info/licenses`; the API image keeps the wheel's directory, do not strip it). Installing it changes SymPy's integer backend unless `SYMPY_GROUND_TYPES=python` is set, so the engine package, the sandbox, the API, the tests, the API image and the Helm chart all pin it; a test asserts it in the process and in a sandbox child. If it cannot be imported every certified result is `unsupported` / `certified_backend_missing` (never a fallback to mpmath under that label). Narrow pin `>=0.9,<0.10` (0.x: minor releases may change the API) |
| `fastapi`, `pydantic`, `sqlalchemy`, `alembic`, `argon2-cffi`, `pyyaml`, `lark`, `uvicorn`, `structlog` | MIT / BSD / Apache-2.0 | |
| `anthropic` (with `httpx2`, `httpcore2`, `jiter`, `docstring-parser`, `truststore`) | Apache-2.0 / BSD-3-Clause / MIT | Not a workspace dependency: added per run with `uv run --with anthropic` for the tutoring QA harness (`scripts/tutor_qa.py`: the simulated student and the judge). Not installed in the production images and never imported by the API |

**JavaScript (production):** MIT (majority), Apache-2.0, ISC, BSD-3-Clause, 0BSD, plus:

| Package | Licence | Note |
| --- | --- | --- |
| `@fontsource-variable/inter`, `@fontsource-variable/newsreader` | OFL-1.1 | Fonts; OFL allows embedding and redistribution with the licence |
| `@img/sharp-libvips-*` | LGPL-3.0-or-later | Optional native dependency of Next.js image optimisation; the app does not use `next/image`. Prebuilt binary, unmodified. Can be excluded from images if a strictly permissive set is wanted |
| `caniuse-lite` | CC-BY-4.0 | Browser data used at build time |
| `mathlive`, `katex`, `next`, `react`, `tailwindcss` | MIT | |

**JavaScript (development only):** `@playwright/test` (Apache-2.0) runs the browser tests in `e2e/`; the Chromium build it downloads at test time is not shipped or bundled with any image.

**Infrastructure images:** PostgreSQL (PostgreSQL licence), nginx (BSD-2-Clause), Python (PSF), Node (MIT).

Re-run the collection when dependencies change:

```bash
uv run --no-sync python -c "import importlib.metadata as m; [print(d.metadata['Name'], d.metadata.get('License-Expression') or d.metadata.get('License')) for d in m.distributions()]"
pnpm --filter @minerva/web licenses list --prod
```

## Embedding models for dense search (issue #265)

Minerva ships **no model weights** and downloads none: dense and hybrid handbook search
(`MINERVA_EMBED_MODEL`, off by default) asks the operator's own Ollama host for vectors, so the licence of a
model is the operator's to accept. The candidates of the offline study, with the licence their publishers state
(from memory of the model cards, **not re-checked in this environment**, where the model hub could not be reached;
check the card before adopting one):

| Model | Licence | In Ollama's library (unverified) |
|---|---|---|
| BGE-small-en-v1.5 (BAAI) | MIT | not under that name (`bge-m3`, `bge-large` are) |
| nomic-embed-text (v1, v1.5) | Apache-2.0 | `nomic-embed-text` |
| GTE-small (thenlper) | MIT | not that I know of |
| all-MiniLM-L6-v2 (sentence-transformers) | Apache-2.0 | `all-minilm` |
| mxbai-embed-large | Apache-2.0 | `mxbai-embed-large` |
| snowflake-arctic-embed | Apache-2.0 | `snowflake-arctic-embed` |

The harness (`retrieval-benchmark --embed-url ... --embed-model ...`) uses only the Python standard library to call
the host; the offline study used a hashing embedder and a latent-semantic one written for the purpose
(no third-party model, no new dependency). Nothing here is a neural model's measurement.

## Handbook content

Entries are original statements of mathematical facts with locator-only citations (for example
`DLMF §4.21`). No text, tables or figures are copied from books or papers. Mathematical facts are not
copyrightable but a publisher's selection, arrangement and wording are, so contributors must not
transcribe tables. Physical constants cite the SI Brochure and CODATA by name only.
