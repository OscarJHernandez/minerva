# Minerva

[![CI](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/OscarJHernandez/minerva/actions/workflows/ci.yml)
[![Deploy](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/OscarJHernandez/minerva/actions/workflows/deploy.yml)
[![Latest production deployment](https://img.shields.io/github/deployments/OscarJHernandez/minerva/production?label=Prod)](https://github.com/OscarJHernandez/minerva/deployments/activity_log?environments_filter=production)

**Minerva is an open-source mathematical research assistant that runs with your own local model.** Ask a question in chat, inspect the symbolic proof or numerical checks, then build on the result.

**[Watch the demo (1:20)](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4)** · [Run locally](#run-locally) · [Worked examples](docs/capabilities.md) · [Documentation](docs/README.md)

<a href="https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/media/minerva-mobile.webp">
    <img src="docs/media/minerva.webp" alt="Minerva chat finds four constants of motion, derives an integral’s differential equation, and checks spacetime curvature. Select to play the full video.">
  </picture>
</a>

[Download the MP4](https://raw.githubusercontent.com/OscarJHernandez/minerva/1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4) · The demo replays [recorded model turns](apps/site/src/data/landing-sessions.json) for the physics problems and uses a scripted tool call for the integral. Minerva computes all three results in chat. Pauses are shortened.

## Three derivations in chat

### [0:00](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=0) · What stays constant in a Kepler orbit?

> What is the Lagrangian of the Kepler problem in polar coordinates?
>
> What are its symmetries?

Minerva marks the proposed Lagrangian as unverified. The follow-up asks the engine to find quantities whose time derivatives vanish along the equations of motion. Writing $k=GMm$, the starting point is

$$
L=\frac{m}{2}\left(\dot r^2+r^2\dot\theta^2\right)+\frac{k}{r}.
$$

The search recovers angular momentum and energy, then finds two components of the **Laplace–Runge–Lenz vector**. In an elliptical orbit, this vector points toward closest approach. The engine proves that only **three of the four** constants are independent by checking the Jacobian rank and finding an exact relation.

[Inspect the conserved quantities and their relation](docs/capabilities.md#kepler-problem-from-the-lagrangian-alone)

### [0:27](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=27) · Can an integral yield an equation before we know its value?

> For $a>0$, derive a differential equation for this integral.

$$
I(a)=\int_{-1}^{1}\frac{e^{iax}}{\sqrt{1-x^2}}\,dx
$$

Minerva finds a combination of derivatives of the integrand that equals a total derivative in $x$. It proves the identity, checks convergence at both endpoints, and shows that the boundary terms vanish. Integrating gives

$$
a I''(a)+I'(a)+a I(a)=0.
$$

The card says **Equation only**. The engine proved the differential equation but could not independently determine the integration constants.

[Inspect the certificate and convergence checks](docs/capabilities.md#a-bessel-type-integral-the-equation-without-a-value)

### [0:48](https://cdn.jsdelivr.net/gh/OscarJHernandez/minerva@1b5dea26ad95e5f1b2bcbc2d185968d96d112a87/docs/media/minerva.mp4#t=48) · Can empty space still be curved?

> What is the Schwarzschild metric?
>
> Compute the Christoffel symbols.
>
> Now compute the Kretschmann scalar.

Minerva reuses the metric in both follow-ups. Expand **Checks** under the scalar to see how the engine verified the contraction of the Riemann tensor. In geometric units,

$$
K=R_{\mu\nu\rho\sigma}R^{\mu\nu\rho\sigma}=\frac{48M^2}{r^6}.
$$

Now ask for the Ricci tensor. In the exterior vacuum, every component vanishes, yet $K>0$ for a positive mass at any finite radius. Even in vacuum, nearby freely falling particles can accelerate relative to each other.

[Compare the Ricci tensor and Kretschmann scalar](docs/capabilities.md#schwarzschild-spacetime-is-ricci-flat)

## How it works

The Next.js app gives **chat** and the **workbench** access to the same math engine. In chat, the model can ask for a missing assumption, request a calculation and explain the result. In the workbench, you choose the operation directly. The workbench and handbook both work without a chat model.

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

### From a question to a checked result

1. **Choose a tool.** By default, chat starts with core tools and adds specialist groups based on your questions and earlier calls. For example, asking about the Schwarzschild metric makes geometry tools available.
2. **Find relevant mathematics.** For handbook questions, SQLite FTS5 ranks text matches. Optional hybrid search combines those matches with semantic similarity from Ollama embeddings. For identity searches, the engine extracts mathematical features from the expression and the handbook matches them in FTS5 without embeddings.
3. **Check the calculation.** The engine checks a candidate rule’s conditions before applying it. For example, cancelling a factor in $\frac{x^2-1}{x-1}$ gives $x+1$ only where $x\ne 1$. The result card distinguishes symbolic proof from numerical agreement. The chat marks unsupported formulas as *unchecked*.

[Architecture and search configuration](docs/architecture.md#handbook-search) · [Retrieval benchmarks](docs/retrieval-benchmark.md)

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

With local Ollama, your conversations and tool results stay on your machine. If you enable [hybrid search](docs/architecture.md#handbook-search), use a local embedding host as well. Cloud chat is an explicit opt-in. [Self-hosting and troubleshooting](docs/self-hosting.md) · [OpenRouter setup](docs/openrouter-setup.md)

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache-2.0 licence](LICENSE) ([provisional](docs/licensing.md))
