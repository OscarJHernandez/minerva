<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/minerva-dark.png">
  <img src="docs/media/minerva-light.png" width="270" alt="Minerva">
</picture>

**Minerva is an open-source research assistant for mathematics and physics.** Run it locally, inspect each derivation and reuse checked results in chat.

[![CI](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml)
[![Deploy](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml)
[![Latest production deployment](https://img.shields.io/github/deployments/OscarJHernandez/minerva/production?label=Prod)](https://github.com/OscarJHernandez/minerva/deployments/activity_log?environments_filter=production)

[**Demo (1:20)**](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4) · [Run locally](#run-locally) · [Architecture](#how-it-works)

<a href="https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/media/minerva-mobile.webp">
    <img src="docs/media/minerva.webp" alt="Minerva chat finds four constants of motion, derives an integral’s differential equation, and checks spacetime curvature. Select to play the full video.">
  </picture>
</a>

*Recorded chat · [Kepler orbits](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4#t=0) · [Parameter integrals](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4#t=27) · [Spacetime curvature](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4#t=48)*

<details>
<summary>About the recording</summary>

The recording uses **Hide sidebar** in desktop chat. Select **Show sidebar** to bring back your conversations, or press <kbd>Ctrl</kbd> / <kbd>⌘</kbd> + <kbd>K</kbd> to search them. Minerva remembers the sidebar setting in your browser.

The physics examples replay [recorded model turns](apps/site/src/data/landing-sessions.json). The integral uses a scripted tool call. Minerva’s engine recomputes all three results in the chat interface. Pauses are shortened. [Download the MP4](https://raw.githubusercontent.com/OscarJHernandez/minerva/f4cc5cbdbc18e73a6fef56a18d60a0a0b1dc2b1a/docs/media/minerva.mp4)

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

For a second example involving a singularity, [derive the divergence of a Gaussian radial field](docs/capabilities.md#divergence-of-a-gaussian-radial-field-with-a-point-source). Minerva checks the ordinary derivative for $r>0$ and uses the flux through a shrinking sphere to recover the point source at the origin.

You can also bring your own attempt. Give Minerva a path $x(t)$ and it puts it into your [Lagrangian or Hamiltonian](docs/trajectories.md), times a bead along [the curve you propose](docs/capabilities.md#motion-from-rest-along-a-proposed-curve), or tells you the first order at which your [perturbation series](docs/ode.md) stops solving the equation. It says what fails and leaves the correction to you.

[Browse all worked examples →](docs/capabilities.md)

## How it works

**Chat** can route a precise request directly to a tool or ask the model to plan the next step. In the **workbench**, you pick the operation yourself. Both use the same FastAPI backend and sandboxed math engine.

### Production request flow

The diagram follows one tool call. The dashed branch requires an embedding model. The [experimental tool ranker](docs/architecture.md#experimental-tool-ranking) runs separately.

```mermaid
flowchart TD
    Chat[Chat request] --> Route{Can a rule identify<br/>the call and inputs?}
    Route -->|Yes| Validate[Validate tool call]
    Route -->|No| Discover[Tool discovery<br/>Core and specialist groups]
    Discover --> Model[Model plans next step]
    Model -->|Tool call| Validate
    Model -->|Missing input| Ask[Ask for clarification]
    Work[Workbench operation] --> Validate
    Validate -->|Calculation| Engine[Compute and verify<br/>in the sandbox]
    Validate -->|Identity search| Rules[Match structural<br/>features in FTS5]
    Rules -->|Candidate rules| Engine
    Validate -->|Topic search| Text[Search handbook text<br/>FTS5 by default]
    Text -.->|Optional| Hybrid[Hybrid search<br/>FTS5 + Ollama embeddings]
    Hybrid --> Sources[Return cited entries]
    Text -->|Lexical only| Sources
    Engine --> Card[Result card with evidence]
    Sources --> Card
    Card -->|Chat| Reply[Explain result and<br/>check reply formulas]
```

**Routing and tool discovery.** A rule can propose a call only when it can identify the operation and its inputs. If no rule matches or the routed call is declined, the model takes over. Chat makes specialist tools available based on your wording, earlier calls and explicit `load_tools` requests. For example, asking about the Schwarzschild metric loads geometry tools. The model can ask for more information or call another tool before answering.

**Retrieval and verification.** A topic search can return a source without performing a calculation. An identity search returns candidate rules for the engine to check. For example, when you ask Minerva to simplify $\frac{x^2-1}{x-1}$, the engine detects a quotient and a square. The handbook proposes the difference of squares. The engine verifies the rewrite and preserves the original restriction.

$$
\frac{x^2-1}{x-1}=\frac{(x-1)(x+1)}{x-1}=x+1,\quad x\ne 1.
$$

The [worked example](docs/capabilities.md#cancelling-a-factor-keeps-its-restriction) records a symbolic proof and agreement at 20 sample points. The API sends the card to the user and a summary to the model. Formulas in the explanation without supporting evidence are marked *unchecked*. With a thinking model on your own Ollama host, the draft goes back to the model once with what the checks found before you see it. An optional setting [answers twice and keeps the better reply](docs/agent-reliability.md#answer-twice-and-keep-the-better-reply): slower, and off by default.

### Which search methods are enabled?

| Status | What Minerva searches | How it works |
| --- | --- | --- |
| **Default** | Tools | [Routing rules and automatic tool groups](docs/architecture.md#tool-selection) use the request and conversation history. |
| **Default** | Handbook | SQLite FTS5 ranks text by BM25 and matches mathematical features against indexed rules. |
| **Opt-in** | Handbook text | [Hybrid search](docs/architecture.md#handbook-search) combines text matches with Ollama embeddings when `MINERVA_EMBED_MODEL` is configured. FTS5 handles structural queries and takes over if embeddings are unavailable. |
| **Experimental** | Tools | The [offline selector](docs/architecture.md#experimental-tool-ranking) combines BM25, LSA, MiniLM, keyword matches and a Qwen vote. It suggests up to three tools and runs outside production chat. |

[Architecture guide](docs/architecture.md) · [Retrieval benchmarks](docs/retrieval-benchmark.md) · [Tool selection experiments](docs/reliability/hybrid-answers.md)

## Is it getting better?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/progress-dark.svg">
  <img src="docs/media/progress-light.svg" width="560" alt="Share of turns judged right on two hidden problem sets, by version of Minerva. The linked table has every value.">
</picture>

The share of turns judged right, version by version, on hidden sets of maths, physics, statistics, probability and machine-learning problems that are not used for tuning. Each point is a single run of 60 turns. Compare points only within one set, because the sets differ in difficulty. The differences on set 1 are within what chance alone can produce. On set 2 the gain is far larger than that; it comes from settings that are off by default because replies take about three times as long. See the [table, the noise level and how a run is added](docs/progress.md).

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

**2. Enable local chat.** Start [Ollama](https://ollama.com/download) on the same computer. Use a tool-calling model from `ollama list`, or download one that fits your hardware (for example, `ollama pull qwen4:35b-a3b`). Set these values in `.env`, using your installed model’s exact name.

```dotenv
MINERVA_LLM_MODE=ollama
MINERVA_LLM_BASE_URL=http://host.docker.internal:11434
MINERVA_LLM_MODEL=qwen4:35b-a3b
```

On Linux, first [allow the API container to reach Ollama](docs/self-hosting.md#b-find-the-address-minerva-should-use). Run `docker compose up -d api`, open chat, and ask Minerva to simplify $\frac{x^2-1}{x-1}$. The result card should show $x+1$ with the restriction $x\ne 1$.

You can close the page while Minerva is answering. The reply is in the conversation when you come back.

Local Ollama keeps conversations and tool results on your machine. If you enable hybrid search, use a local embedding host as well. Cloud chat is optional.

[Self-hosting and troubleshooting](docs/self-hosting.md) · [OpenRouter setup](docs/openrouter-setup.md)

---

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0](LICENSE) ([provisional](docs/licensing.md))
