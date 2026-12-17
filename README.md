# Minerva

**Minerva is an open-source mathematical research assistant that runs with your own local model.** Ask a question in chat, inspect the proof or numerical checks, then build on the result.

<a href="docs/media/minerva.mp4?raw=true">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/media/minerva-mobile.webp">
    <img src="docs/media/minerva.webp" alt="Watch Minerva chat find four constants of motion, derive a differential equation for an integral, and check spacetime curvature.">
  </picture>
</a>

**[Watch three derivations in Minerva chat · 1 min 20 sec · MP4](docs/media/minerva.mp4?raw=true)** · [Run locally](#run-locally) · [Browse worked examples](docs/capabilities.md)

The video shows the actual chat app with pauses shortened. It replays [recorded model turns](apps/site/src/data/landing-sessions.json) for the physics examples and uses a scripted tool call for the integral. Minerva’s engine computes the results in all three.

## Try the questions from the video

### 0:00 · What stays constant in a Kepler orbit?

> What is the Lagrangian of the Kepler problem in polar coordinates?
>
> What are its symmetries?

The first reply proposes a Lagrangian and marks it as unverified. The follow-up triggers a search for expressions whose time derivative vanishes along the equations of motion. Alongside angular momentum and energy, Minerva finds two more constants corresponding to the components of the **Laplace–Runge–Lenz vector**. For an elliptical orbit, that vector points toward closest approach.

Why only **three independent constants**? The result card shows the exact relation tying the four together and reports the rank of their Jacobian. [Inspect the search and exact relation](docs/capabilities.md#kepler-problem-from-the-lagrangian-alone).

### 0:27 · Can you derive an equation without evaluating the integral?

> For $a>0$, derive a differential equation for $I(a)=\int_{-1}^{1}\frac{e^{iax}}{\sqrt{1-x^2}}\,dx$.

Minerva finds a function $G$ that turns a combination of derivatives of the integrand into a single derivative with respect to $x$. It proves the identity, checks convergence at both endpoints, and shows that the boundary contribution vanishes. That leaves

$$
a I''(a) + I'(a) + a I(a) = 0.
$$

The card says **Equation only**. The engine couldn’t independently determine the integration constants. [See the certificate and checks](docs/capabilities.md#a-bessel-type-integral-the-equation-without-a-value).

### 0:48 · Can empty space still be curved?

> What is the Schwarzschild metric?
>
> Compute the Christoffel symbols.
>
> Now compute the Kretschmann scalar.

Minerva carries the metric forward through both follow-ups. Expand **Checks** under the scalar to inspect the symbolic and numerical evidence for $K=48M^2/r^6$.

[Compute the Ricci tensor for the same metric](docs/capabilities.md#schwarzschild-spacetime-is-ricci-flat). Every component vanishes in the exterior vacuum, yet $K$ stays positive for $M>0$ at finite radius. The two calculations show why Ricci-flat space can still have tidal curvature.

## How it works

```mermaid
flowchart TD
    Web["Chat and workbench · Next.js"] <-->|"Questions and result cards"| API["Python API · FastAPI"]
    API -.->|"Chat only"| Model["Your local model · Ollama"]
    API <-->|"Compute and verify"| Engine["Sandboxed math engine · SymPy"]
    API <-->|"Find identities and citations"| Book["Handbook · SQLite FTS5"]
    API <-->|"Save and reopen work"| DB["Accounts and history · PostgreSQL"]
```

In chat, the model chooses a tool or asks for a missing assumption. The engine computes the result and checks it. If the handbook suggests an identity, the engine checks its conditions before applying it. The result card shows the evidence, such as a symbolic proof or numerical agreement. The model explains the steps, and equations in its reply that lack supporting evidence are marked *unchecked*. [Architecture and dependencies](docs/architecture.md#dependencies)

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

On Linux, first [allow the API container to reach Ollama](docs/self-hosting.md#b-find-the-address-minerva-should-use). Run `docker compose up -d api`, open chat, and send `Simplify (x^2-1)/(x-1)`. Look for a result card showing `x + 1` with the restriction `x ≠ 1`.

With local Ollama, your conversations and tool results stay on your machine. Cloud chat is an explicit opt-in. [Self-hosting and troubleshooting](docs/self-hosting.md) · [OpenRouter setup](docs/openrouter-setup.md)

[Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache-2.0 licence](LICENSE) ([provisional](docs/licensing.md))
