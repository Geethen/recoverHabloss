#!/usr/bin/env bash
# Install the JS dependencies OUTSIDE the repo: /data is CIFS (no symlinks, slow), so a
# node_modules link in labeller/ is impossible. vite.config.mjs and tsconfig.json point at
# $LABELLER_NODE_MODULES (default ~/.cache/labeller-node/node_modules). npm, not pnpm.
# /home is nearly full: the npm cache is cleaned at the end.
set -euo pipefail
NM_ROOT="${LABELLER_NODE_ROOT:-$HOME/.cache/labeller-node}"
mkdir -p "$NM_ROOT"
cp "$(dirname "$0")/package.json" "$NM_ROOT/package.json"
[ -f "$(dirname "$0")/package-lock.json" ] && cp "$(dirname "$0")/package-lock.json" "$NM_ROOT/package-lock.json"
cd "$NM_ROOT"
export npm_config_cache="$NM_ROOT/npm-cache" TMPDIR="$NM_ROOT"
npm install --no-audit --no-fund
npm cache clean --force
rm -rf "$NM_ROOT/npm-cache"
du -sh node_modules
