# Deployment

This directory holds **generic** deployment material: Dockerfiles, a Helm chart and a bootstrap manifest.
Hostnames, node names, tunnel tokens and kubeconfigs are **not** stored here. Cluster runner scale sets
and Cloudflare routing live in separate infrastructure repositories.

```
docker/             api, web (Next.js standalone) and site (nginx static) Dockerfiles
helm/minerva/       chart: api, web, site, PostgreSQL, optional cloudflared, NetworkPolicies, helm test
bootstrap/          namespace + namespace-scoped deployer ServiceAccount/Role (applied by an admin)
```

## Go-live checklist (each live step needs the owner's approval)

1. **CI runners:** add a `minerva-runners` ARC scale set (runner + PostgreSQL sidecar + rootless BuildKit)
   in the cluster repository and install it; make sure the shared GitHub token can access this repository.
2. **Cloudflare:** add an app entry for Minerva in the Cloudflare repository: the site hostname routes to
   `http://<release>-site.<namespace>.svc.cluster.local:80`, the app hostname to
   `http://<release>-web.<namespace>.svc.cluster.local:80`. Merge and apply there; it creates the tunnel.
3. **Bootstrap:** `kubectl apply -f deploy/bootstrap/namespace-and-rbac.yaml` (as an admin).
4. **Secrets (by hand, never committed):**
   ```bash
   kubectl -n minerva create secret generic minerva-secrets \
     --from-literal=postgres-password="$(python3 -c 'import secrets; print(secrets.token_hex(24))')" \
     --from-literal=session-secret="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
   ```
   The tunnel token goes into `cloudflared-token` (key `token`) using the Cloudflare repository's tooling.
   Hex passwords avoid URL-encoding problems in the database URL.
5. **GitHub:** create the `production` environment with secret `KUBE_CONFIG_B64` (the deployer's
   namespace-scoped kubeconfig) and, optionally, secret `HELM_EXTRA_VALUES` (node placement, pull secrets,
   chat model; see "Private values"), and set repository variables `SITE_HOST`, `APP_HOST` (bare hostnames),
   `SITE_URL`, `APP_URL` (the same with `https://`; baked into the landing page link) and finally `DEPLOY_ENABLED=true`.
6. Push to `main`: CI runs, images are published by digest, `helm upgrade --install` runs with
   `--rollback-on-failure`, and `helm test` checks the release.

## Validate locally (safe, read-only)

```bash
D=sha256:$(printf 'a%.0s' {1..64})
helm lint deploy/helm/minerva -f deploy/helm/minerva/values-production.yaml \
  --set api.image.digest=$D --set web.image.digest=$D --set site.image.digest=$D
```

## Private values

`HELM_EXTRA_VALUES` holds what only your deployment knows: model host addresses, node placement, pull secrets.
It is a **secret of the `production` environment, never a repository variable**: the deploy log of a public
repository is public, and GitHub prints every variable a step uses. `scripts/deploy-private-values.sh` also masks
each address in it, so an error message cannot show one.

GitHub never shows a secret again, so keep the file itself somewhere private, edit it there, and store it whole:

```bash
gh secret set HELM_EXTRA_VALUES --repo <owner>/<repo> --env production < extra-values.yaml
```

Moving from the old variable (the deploy stops with an error until the secret exists):

```bash
gh variable get HELM_EXTRA_VALUES --repo <owner>/<repo> > extra-values.yaml   # keep this file private
test -s extra-values.yaml && gh secret set HELM_EXTRA_VALUES --repo <owner>/<repo> --env production < extra-values.yaml
gh variable delete HELM_EXTRA_VALUES --repo <owner>/<repo>                    # after the next successful deploy
```

## Chat model

Chat is off by default (`api.llm.mode: off`; the home page then says chat is not set up). To use your own
Ollama-compatible host, put its address in the `HELM_EXTRA_VALUES` secret ("Private values"), never in this repository:

```yaml
api:
  llm: { mode: ollama, baseUrl: "http://<host>:<port>", model: minerva }
```

`mode` is the default provider: `off`, `ollama` or `openrouter`; the chart refuses `ollama` without `baseUrl` and `model`, and refuses `scripted`
(development only). Optional: `timeoutSeconds`, `think`, `stripThinking`. See `deploy/ollama/README.md` for a
dedicated Ollama instance. The endpoint has no authentication: expose it only on a trusted network.

### OpenRouter

Optional cloud models next to Ollama. The API key is never a chart value: create a separate Secret and reference it.

```bash
kubectl -n minerva create secret generic minerva-openrouter --from-literal=api-key=...   # never commit
```

```yaml
api:
  llm:
    openrouter: { byok: true, existingSecret: minerva-openrouter, keyUsers: "you@example.org", model: openai/gpt-4.1-mini }
```

`byok` lets users paste their own key in the chat; `existingSecret` + `keyUsers` allow an operator key for the
listed accounts. The deploy workflow's pre-flight step checks that a referenced Secret exists before rolling out.
Step by step, with checks and rollback: [../docs/openrouter-setup.md](../docs/openrouter-setup.md).

## Notes

- The API is never exposed: a NetworkPolicy allows it to be reached only from the web pods (which proxy
  `/api/v1/*`) and from `helm test`. Rate limits are per process, so the API runs a single replica.
- An answer goes on when the page that asked for it is closed, and through a deployment: the new API pod starts first,
  and the old one finishes its answers for up to `api.shutdownGraceSeconds` (default 2400) before it stops. During that
  time both pods run, so the namespace needs room for a second API pod, and `kubectl get pods` shows the old one as
  `Terminating`. Set the value to `5` to have it stop at once; answers being written are then cut off and saved as far as they got.
- A rollback leaves the database as the newer release migrated it, and the older image starts on it. The images from
  before that rule (the first one with migration `0006` was the first to have it) stop with `Can't locate revision`:
  run `alembic -c services/api/alembic.ini downgrade 0005` in the newer image first.
- Registration is open by default (`api.allowRegistration`); set it to `false` for a private instance.
- Putting the app hostname behind Cloudflare Access instead of (or in addition to) Minerva's own accounts is a
  decision for the Cloudflare repository; the chart works either way.
