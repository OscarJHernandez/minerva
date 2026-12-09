# Several model hosts

Minerva can send chat turns to more than one Ollama host that serves the same model, for example when one machine
is already busy with other work. The user picks a host in the chat's model settings, or **Auto**, which takes the
least busy one. Code: `services/api/src/minerva_api/llm_hosts.py`.

## Configuration

Everything about the hosts lives in deployment config, never in this repository:

```bash
# The first host is the default (it replaces MINERVA_LLM_BASE_URL). Labels: lower case, digits and '-'.
MINERVA_LLM_HOSTS=host-a=http://<address-a>:11434,host-b=http://<address-b>:11434
# Optional: deploy/ollama/host_load.py on each host, for the machine-load part of the light.
MINERVA_LLM_HOST_LOAD=host-a=http://<address-a>:11500/load,host-b=http://<address-b>:11500/load
```

Helm: `api.llm.hosts` and `api.llm.hostLoad` (put them in your private values, for example the deploy workflow's
`HELM_EXTRA_VALUES` repository variable). With one host, `MINERVA_LLM_BASE_URL` works as before and no picker is shown.

Every host must have the model named by `MINERVA_LLM_MODEL`. Pull it under the same tag on each; the picker compares
the digests and says when a host's copy differs from the default host's.

## What the user sees

Signed-in users get the list from `GET /v1/chat/status` (`providers.ollama.hosts`): labels and what each host
reported, never an address. Each host has a light:

| Light | Means |
|---|---|
| green (`ok`) | Reachable, has the model, and none of the busy signals below |
| amber (`busy`) | This API is running replies there, it holds another model in memory, or its load endpoint reports CPU load above 50% of its CPUs, GPU above 50% busy or less than 10% of memory free |
| red (`down`) | Not reachable, or the model is not installed there |

Without a load endpoint the light only knows what Ollama reports, so work that does not go through that Ollama (a
second Ollama on the same machine, a training job) is invisible, and the host's text says the load is not reported.
The status is cached for 10 seconds.

Next to the light, each host shows what it reported, so the user can see which machine is better to use: CPU load (the
one-minute load average as a share of its CPUs), GPU busy, memory free in GB (`memory_available_gb` of
`memory_total_gb`), and how long Minerva's recent replies there took (`recent_reply_seconds`: the median of the last
10 replies this API ran on that host, `recent_replies` of them, whole turns as the user waited for them, kept in memory
only and reset when the API restarts). A reply's time depends on the question as much as on the machine (a reply with
many tool calls takes longer anywhere), so the median is a hint, not a benchmark, and with few replies it says little.
To compare the machines themselves, each host also shows the speed it measured on Minerva's last 20 model calls there
(`gen_tokens_per_s`, `prompt_tokens_per_s`: medians of Ollama's own `eval_count / eval_duration` and
`prompt_eval_count / prompt_eval_duration`, `speed_calls` of them; a prompt of fewer than 8 new tokens is skipped,
because a cached prompt says nothing about speed). The same speeds are stored per model call in the reply's debug
(`llm_calls[i].gen_tokens_per_s`). They are numbers only, kept in memory, and do not change the light or Auto.
The chip in the composer carries the same summary as its tooltip.

**Auto** picks, per reply, a host that is not down and whose model digest equals the default host's: green before
amber, then fewer running replies, fewer other models loaded, lower GPU and CPU load, the model already loaded, the
default host. If no host can serve, the default host is used and the reply fails like any failing host: there is no
fallback from one host to another during a turn. Within a conversation Auto stays on the host of the last reply (its
model already holds the conversation) while that host can serve and is not amber, or while no other host is green.

Each reply records the host that answered (`model_info.host`, a label), next to the model's identity, which is asked
of that host.

## The load endpoint

`deploy/ollama/host_load.py` is a standard-library HTTP server that answers `GET /load` with numbers only (CPU count,
one-minute load average, total and available memory, and the busiest GPU's percent where the kernel or `nvidia-smi`
reports it). It reads nothing else and logs nothing. Run it as a user service with
`deploy/ollama/minerva-host-load.service.template`. Like Ollama it has no authentication: bind it to a trusted network
only.
