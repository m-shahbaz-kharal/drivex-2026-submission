#!/bin/bash
# Install uv and create virtual environment with all dependencies.
set -e
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"

# Install uv if missing
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

uv sync
echo "Environment ready. Activate with: source .venv/bin/activate"
