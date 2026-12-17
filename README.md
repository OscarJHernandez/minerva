<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/minerva-dark.png">
  <img src="docs/media/minerva-light.png" width="270" alt="Minerva">
</picture>

**Minerva is an open-source research assistant for mathematics and physics.** Run it locally, inspect each derivation and reuse checked results in chat.

[![CI](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml)
[![Deploy](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml)
[![Latest production deployment](https://img.shields.io/github/deployments/OscarJHernandez/minerva/production?label=Prod)](https://github.com/OscarJHernandez/minerva/deployments/activity_log?environments_filter=production)

[**Demo (1:20)**](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4) · [Run locally](#run-locally) · [Architecture](#how-it-works) · [Docs](docs/README.md)

<a href="https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/media/minerva-mobile.webp">
    <img src="docs/media/minerva.webp" alt="Minerva chat finds four constants of motion, derives an integral’s differential equation, and checks spacetime curvature. Select to play the full video.">
  </picture>
</a>

*Recorded chat · [Kepler orbits](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=0) · [Parameter integrals](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=27) · [Spacetime curvature](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=48)*

<details>
<summary>About the recording</summary>

The physics examples replay [recorded model turns](apps/site/src/data/landing-sessions.json). The integral uses a scripted tool call. Minerva’s engine recomputes all three results in the chat interface. Pauses are shortened. [Download the MP4](https://raw.githubusercontent.com/OscarJHernandez/minerva/1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4)

</details>

## Three questions to try

### What stays constant in a Kepler orbit?

> Start with the Kepler Lagrangian in polar coordinates. Find the conserved quantities. Which are independent?

$$
L=\frac{m}{2}\left(\dot r^2+r^2\dot\theta^2\right)+\frac{k}{r}
$$

Minerva finds **four constants of motion**. Alongside angular momentum and energy, it recovers both components of the Laplace–Runge–Lenz vector, which points toward closest approach on an elliptical orbit. An exact relation and a Jacobian rank calculation show why [only three are independent](docs/capabilities.md#kepler-problem-from-the-lagrangian-alone).

### Can you derive an equation for an integral without evaluating it?

> Find the differential equation satisfied by $I(a)$ for $a>0$.

$$
I(a)=\int_{-1}^{1}\frac{e^{iax}}{\sqrt{1-x^2}}\,dx
$$

Minerva finds a total derivative, proves the identity and checks that the boundary terms vanish. The result is

$$
a I''(a)+I'(a)+a I(a)=0.
$$

The card says **Equation only**. The [certificate proves the equation](docs/capabilities.md#a-bessel-type-integral-the-equation-without-a-value), but the calculation leaves the integration constants undetermined.

### Can empty space still be curved?

> For the Schwarzschild metric, compute the Christoffel symbols. Now compare the Ricci tensor with the Kretschmann scalar.

In the exterior vacuum, every component of the Ricci tensor vanishes. Contracting the full Riemann tensor gives a different answer. In geometric units,

$$
K=R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}=\frac{48M^2}{r^6}.
$$

**Double the radius and the scalar falls by a factor of 64.** [Inspect both calculations](docs/capabilities.md#schwarzschild-spacetime-is-ricci-flat), including the coordinate restrictions and verification checks.

[Browse all worked examples →](docs/capabilities.md)

## How it works

The Next.js app offers two ways to work. In **chat**, the model asks for missing assumptions, calls tools and explains results. In the **workbench**, you choose the operation directly. Both use the same sandboxed engine.

```mermaid
flowchart TD
    Chat["Chat"] <-->|"Questions and replies"| API["FastAPI"]
    Work["Workbench"] <-->|"Operations and results"| API
    API <-->|"Chat only"| Model["Ollama or OpenRouter"]
    API <-->|"Find candidates"| Book["Handbook"]
    API <-->|"Compute and verify"| Engine["Sandboxed engine · SymPy"]
    API <-->|"Accounts and history"| DB["PostgreSQL"]
    Book --> Index["SQLite FTS5"]
    Book -.->|"Optional semantic search"| Embed["Ollama embeddings"]
```

**Tool selection.** Chat starts with core tools and adds specialist groups as the conversation develops. Asking about the Schwarzschild metric makes geometry tools available.

**Handbook search.** SQLite FTS5 ranks text matches. Optional [hybrid search](docs/architecture.md#handbook-search) combines those matches with Ollama embeddings. For mathematical identities, the engine extracts structural features from the expression and the handbook matches them in FTS5 without embeddings.

**Verification.** The engine checks a rule’s conditions before applying it. Result cards distinguish symbolic proof from numerical agreement. Chat marks unsupported formulas as *unchecked*.

[Architecture guide](docs/architecture.md) · [Retrieval benchmarks](docs/retrieval-benchmark.md)

## Run locally

**1. Start the workspace.** Install Docker with Compose v2, then get the project.

```sh
git clone https://github.com/OscarJHernandez/minerva.git
cd minerva
cp .env.example .env
```

In `.env`, set `POSTGRES_PASSWORD` and `MINERVA_SESSION_SECRET` to separate random values (run `openssl rand -hex 32` twice). Then start the stack.

```sh
docker compose up -d --build
```

Create an account in the [local workspace](http://localhost:3000). The workbench and handbook are ready to use.

**2. Enable local chat.** Start [Ollama](https://ollama.com/download) on the same computer. Use a tool-calling model from `ollama list`, or download one that fits your hardware (for example, `ollama pull qwen3.5:35b`). Set these values in `.env`, using your installed model’s exact name.

```dotenv
MINERVA_LLM_MODE=ollama
MINERVA_LLM_BASE_URL=http://host.docker.internal:11434
MINERVA_LLM_MODEL=qwen3.5:35b
```

On Linux, first [allow the API container to reach Ollama](docs/self-hosting.md#b-find-the-address-minerva-should-use). Run `docker compose up -d api`, open chat, and ask Minerva to simplify $\frac{x^2-1}{x-1}$. The result card should show $x+1$ with the restriction $x\ne 1$.

Local Ollama keeps conversations and tool results on your machine. If you enable hybrid search, use a local embedding host as well. Cloud chat is optional.

[Self-hosting and troubleshooting](docs/self-hosting.md) · [OpenRouter setup](docs/openrouter-setup.md)

---

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) ([provisional](docs/licensing.md))
