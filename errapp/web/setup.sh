#!/usr/bin/env bash
# Install the JS dependencies OUTSIDE the repo: /data is CIFS (no symlinks, slow), so a
# node_modules link in errapp/web is impossible. vite.config.mjs and tsconfig.json point at
# $ERRAPP_NODE_MODULES (default ~/.cache/errapp-node/node_modules).
set -euo pipefail
NM_ROOT="${ERRAPP_NODE_ROOT:-$HOME/.cache/errapp-node}"
mkdir -p "$NM_ROOT"
cp "$(dirname "$0")/package.json" "$NM_ROOT/package.json"
cd "$NM_ROOT"
export npm_config_cache="$NM_ROOT/npm-cache" TMPDIR="$NM_ROOT"
npm install --no-audit --no-fund
npm cache clean --force
du -sh node_modules
