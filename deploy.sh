#!/usr/bin/env bash
# Deploy HOA Advisor to Fly.io.
#
# Run `flyctl auth login` first — that step needs your account and a browser,
# and nothing here can do it for you. Everything after it is automated.
#
#   ./deploy.sh              # first deploy, or any later one
#   ./deploy.sh --app NAME   # pick a different app name
#
# Secrets are read from ~/.hoa-advisor-deploy.env and pushed to Fly with
# `flyctl secrets set`. They are never written into the image, the repo, or
# this script.

set -euo pipefail

# Default to the app named in fly.toml. Deriving it from $(whoami) instead
# silently creates a *second* app the first time the two disagree.
APP="$(sed -nE "s/^app *= *['\"]([^'\"]+)['\"].*/\1/p" fly.toml 2>/dev/null | head -1)"
APP="${APP:-hoa-advisor}"
SECRETS_FILE="${HOME}/.hoa-advisor-deploy.env"
REGION="den"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --app) APP="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

export PATH="${HOME}/.fly/bin:${PATH}"

command -v flyctl >/dev/null || {
  echo "flyctl not found. Install it with:"
  echo "  curl -fsSL https://fly.io/install.sh | sh"
  exit 1
}

flyctl auth whoami >/dev/null 2>&1 || {
  echo "Not logged in to Fly. Run this first, then re-run ./deploy.sh:"
  echo
  echo "    flyctl auth login"
  exit 1
}

[[ -f "$SECRETS_FILE" ]] || { echo "Missing $SECRETS_FILE"; exit 1; }

echo "==> Staging documents and index into ./deploy"
# Rebuilds the bundle every time, so a re-deploy always ships the current
# index rather than whatever was staged the first time.
if command -v hoa >/dev/null; then hoa bundle; else .venv/bin/hoa bundle; fi

if ! flyctl status --app "$APP" >/dev/null 2>&1; then
  echo "==> Creating app $APP"
  flyctl launch --no-deploy --copy-config --name "$APP" --region "$REGION" --yes
fi

echo "==> Pushing secrets"
# --stage so they are applied by the deploy below rather than triggering an
# extra restart of a machine that has no image yet.
# shellcheck disable=SC2046
flyctl secrets set --app "$APP" --stage $(grep -v '^#' "$SECRETS_FILE" | xargs)

echo "==> Deploying"
flyctl deploy --app "$APP" --ha=false

echo
echo "Live at: https://${APP}.fly.dev"
echo "Sign in with the password you set. Everything else requires it."
