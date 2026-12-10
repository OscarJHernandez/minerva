# Minerva

**Minerva is an open-source mathematical research assistant that runs with your own local model.** Give it an equation, ask what follows from it, and inspect the derivation. You can carry a checked result into your next question or look up the identity behind a step.

## What stays constant in an orbit?

> Given `L = m*(r_dot^2 + r^2*theta_dot^2)/2 + k/r` in coordinates `r` and `theta`, search for conserved quantities. Which are independent?

Starting from that Lagrangian, Minerva recovers energy and angular momentum. It then searches for other expressions whose time derivative vanishes and finds both components of the **Laplace–Runge–Lenz vector**, which points toward the closest approach on an elliptical orbit. It verifies conservation along the equations of motion and proves that only three of the four quantities are independent. [Inspect the search, checks, and exact relation](docs/capabilities.md#kepler-problem-from-the-lagrangian-alone).

You can also derive a differential equation for a parameter integral, compute spacetime curvature from a metric, or check whether an algebraic step loses solutions. [Browse worked examples and limits](docs/capabilities.md).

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
