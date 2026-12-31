#!/usr/bin/env bash
# Write the deployment's private Helm values (HELM_EXTRA_VALUES) to a file without showing them. The logs of a
# public repository are public. GitHub masks a secret as a whole and line by line, but not a part of a line, so
# an address quoted by an error message would still appear: every URL, address and email in the values gets a
# mask of its own first.
#
#   HELM_EXTRA_VALUES=... [OLD_VARIABLE_SET=true] scripts/deploy-private-values.sh <file>
#
# Writes nothing when there are no values. OLD_VARIABLE_SET says that a repository VARIABLE of the same name
# still exists (its value is never passed here): without the secret that would silently deploy without the
# private settings, so the deploy stops.
set -euo pipefail
file="$1"
if [ -z "${HELM_EXTRA_VALUES:-}" ]; then
  if [ "${OLD_VARIABLE_SET:-false}" = true ]; then
    echo "::error::HELM_EXTRA_VALUES is still a repository variable. Move it to a secret of the 'production' environment (deploy/README.md, \"Private values\"). Nothing was deployed."
    exit 1
  fi
  echo "No private values are set."
  exit 0
fi
if [ "${OLD_VARIABLE_SET:-false}" = true ]; then
  echo "::warning::The repository variable HELM_EXTRA_VALUES is no longer read. Delete it (deploy/README.md, \"Private values\")."
fi
{
  printf '%s\n' "$HELM_EXTRA_VALUES" | grep -oE "https?://[^][:space:],\"'}]+" || true
  printf '%s\n' "$HELM_EXTRA_VALUES" | grep -oE "https?://[^][:space:],\"'}]+" | sed -E 's#^https?://##; s#/.*$##; s#:[0-9]+$##' || true
  printf '%s\n' "$HELM_EXTRA_VALUES" | grep -oE '([0-9]{1,3}\.){3}[0-9]{1,3}' || true
  printf '%s\n' "$HELM_EXTRA_VALUES" | grep -oE '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' || true
} | sort -u | while IFS= read -r value; do
  if [ -n "$value" ]; then echo "::add-mask::$value"; fi
done
umask 077
printf '%s\n' "$HELM_EXTRA_VALUES" > "$file"
echo "Private values are set."
