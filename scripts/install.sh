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

mkdir -p "${BIN_DIR}"
ln -sf "${INSTALL_DIR}/tools/nk" "${BIN_DIR}/nk"
chmod +x "${INSTALL_DIR}/tools/nk"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "==> NVIDIA GPU detected (CUDA sm_120/PTX ready)"
elif [ -e /dev/dri/renderD128 ]; then
  echo "==> Vulkan/DRI GPU detected (/dev/dri/renderD128)"
else
  echo "==> CPU SIMD mode (AVX2/FMA/AVX-VNNI)"
fi

echo "==> Building NulKast-LLM Docker runtime..."
(cd "${INSTALL_DIR}" && docker compose build)

echo ""
echo "NulKast-LLM installed successfully!"
echo "  Ensure ${BIN_DIR} is on your PATH, then run:"
echo "    nk --help"
echo "    nk pull ollama:smollm2:135m"
echo "    nk"
