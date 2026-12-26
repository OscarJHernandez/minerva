# A dedicated Ollama server for Minerva

Running Minerva with Docker and an Ollama on the same machine or network? Start with
[docs/self-hosting.md](../../docs/self-hosting.md). This page covers a dedicated instance on a shared GPU host.

Minerva's chat needs a language model behind an Ollama-compatible API. On a shared machine, loading Minerva's
model must not evict anyone else's, so Minerva gets **its own Ollama server** with its own model slot.

```bash
# 1. Link the models you want to try into a Minerva-only store and start a user service (no sudo):
scripts/setup-ollama-instance.sh --ssh user@host --models qwen4:35b-a3b,gemma4:26b --port 11440

# 2. Reach it from your machine (it listens on the host's loopback only):
ssh -N -f -L 11440:127.0.0.1:11440 user@host
export MINERVA_LLM_MODE=ollama MINERVA_LLM_BASE_URL=http://127.0.0.1:11440 MINERVA_LLM_MODEL=qwen4:35b-a3b

# 3. Compare models through the real agent loop:
uv run python scripts/eval_models.py --base-url http://127.0.0.1:11440 --models qwen4:35b-a3b,gemma4:26b

# 4. Once a base model is chosen, create the `minerva` model (fixed generation settings, shared weights):
OLLAMA_HOST=127.0.0.1:11440 ollama create minerva -f <(sed 's|__BASE__|qwen4:35b-a3b|' deploy/ollama/Modelfile.template)
```

How it is isolated:

- A **user-level systemd service** (`minerva-ollama`), loopback only, one model loaded at a time, kept for an hour.
- Its model store contains **symlinks** to the system Ollama's blobs plus copies of the small manifests: no extra disk
  and the system store is never modified. Models are added by re-running the setup script.
- The system Ollama and other users' services are untouched.

Remove it: `systemctl --user disable --now minerva-ollama && rm -r ~/.local/share/minerva/ollama-models`.

Reading formulas from pictures ("Add image" in chat) needs a vision-capable model on the same server. Link it
with `--models` like the others and set `MINERVA_LLM_VISION_MODEL=<name>` (it may equal `MINERVA_LLM_MODEL` if that
model accepts images). Leave it empty and the button is hidden. The model only transcribes; the user confirms.

Two or more machines with the same model: list them in `MINERVA_LLM_HOSTS` and, for a load light that sees the
whole machine, run `host_load.py` on each (`minerva-host-load.service.template`). See
[docs/model-hosts.md](../../docs/model-hosts.md).

Notes:

- A user service stops when the user has no session unless lingering is enabled (`loginctl enable-linger <user>`, which
  may need an administrator).
- Loading a model reserves its size in the machine's (shared) GPU memory for as long as it stays loaded.
- To let a cluster reach it, set `OLLAMA_HOST` in `~/.config/minerva/ollama.env`; the endpoint has no authentication,
  so expose it only on a trusted network.
