#!/usr/bin/env bash
# NulKast-LLM 1-line installer for Linux / WSL2 / macOS.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm/main/scripts/install.sh | bash
set -euo pipefail

REPO_URL="${NULKAST_REPO_URL:-https://github.com/XAGV1YBGAdk34WDPVVLn/nulkast-llm.git}"
INSTALL_DIR="${NULKAST_HOME:-$HOME/.nulkast-llm}"
BIN_DIR="${HOME}/.local/bin"

echo "==> Installing NulKast-LLM into ${INSTALL_DIR}"

if ! command -v git >/dev/null 2>&1; then
  echo "Error: git is required." >&2
  exit 1
fi
if ! command -v docker >/dev/null 2>&1; then
  echo "Error: docker (with Docker Compose v2) is required." >&2
  exit 1
fi

if [ -d "${INSTALL_DIR}/.git" ]; then
  echo "==> Updating existing checkout..."
  git -C "${INSTALL_DIR}" pull --ff-only
else
  git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
fi

echo "==> Running NulKast-LLM setup (builds native Rust binary + starts :8205 server)..."
(cd "${INSTALL_DIR}" && ./setup.sh -y)

echo ""
echo "NulKast-LLM installed successfully!"
echo "  Ensure ${BIN_DIR} is on your PATH, then run:"
echo "    nk --help"
echo "    nk pull ollama:smollm2:135m"
echo "    nk"
