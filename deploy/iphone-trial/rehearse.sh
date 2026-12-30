#!/usr/bin/env bash
# Local build only. No target, routes, credentials, deploy or remote deletion.
set -euo pipefail
[[ $# == 0 ]] || exit 2
umask 077
cd "$(dirname "$0")"
trial=$(mktemp -d)
trap 'rm -rf -- "$trial"' EXIT
node --test trial.test.mjs
cp index.mjs gate.mjs wrangler.jsonc package.json "$trial/"
mkdir "$trial/node_modules"
cp -RL node_modules/jose "$trial/node_modules/"
python3 -IB ../../scripts/build_iphone_trial.py > "$trial/trial.html"
(
  cd "$trial"
  env -i PATH="$PATH" HOME="$trial" NODE_PATH="${NODE_PATH:-}" \
    WRANGLER_SEND_METRICS=false CI=true wrangler deploy --dry-run --outdir compiled
)
node verify-built.mjs "$trial/compiled"
