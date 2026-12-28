#!/usr/bin/env bash
# HELGA — provisioning.
# Run as your normal user (NOT sudo):  bash setup.sh
# It uses sudo internally only for the apt install step.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> 1/3 apt: curl + git (prompts for sudo password)"
sudo apt-get update -y
sudo apt-get install -y curl git

echo "==> 2/3 uv (Python env manager)"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "==> 3/3 Python environment + helga command"
cd "$REPO_DIR"
uv sync
uv tool install . 2>&1 | tail -2

echo ""
echo "HELGA provisioned. Smoke test:"
helga --version
echo "Start Helga Lab with:  helga lab serve"
