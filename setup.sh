#!/usr/bin/env bash
# ForgeLLM One-Command Auto-Detecting Setup Script
# Detects CPU SIMD, NVIDIA CUDA (nvidia-container-toolkit), and Vulkan (/dev/dri),
# builds ForgeLLM inside Docker (zero host Rust/CUDA toolchain needed),
# starts the OpenAI/Ollama server + Web UI on :8205, and installs the `forge` CLI.
#
# Usage:
#   ./setup.sh            # Auto-detect best backend (CUDA -> Vulkan -> CPU)
#   ./setup.sh --check    # Dry-run hardware & Docker readiness report only
#   ./setup.sh --cuda     # Force NVIDIA CUDA passthrough (offers to install nvidia-container-toolkit)
#   ./setup.sh --cuda -y  # Same, auto-confirming nvidia-container-toolkit installation
#   ./setup.sh --vulkan   # Force Vulkan (/dev/dri) passthrough
#   ./setup.sh --cpu      # Force CPU-only SIMD mode

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODE="auto"
CHECK_ONLY=0
AUTO_YES=0
PORT="${FORGE_PORT:-8205}"
CONTAINER_NAME="forge-llm-ui"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --auto)   MODE="auto"; shift ;;
    --cuda)   MODE="cuda"; shift ;;
    --vulkan) MODE="vulkan"; shift ;;
    --cpu)    MODE="cpu"; shift ;;
    --check)  CHECK_ONLY=1; shift ;;
    -y|--yes) AUTO_YES=1; shift ;;
    -h|--help)
      sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

BOLD='\033[1m'
DIM='\033[2m'
GREEN='\033[32m'
YELLOW='\033[33m'
CYAN='\033[36m'
RED='\033[31m'
RESET='\033[0m'

info()  { printf "${CYAN}[forge-setup]${RESET} %s\n" "$*"; }
ok()    { printf "${GREEN}[  OK  ]${RESET} %s\n" "$*"; }
warn()  { printf "${YELLOW}[ WARN ]${RESET} %s\n" "$*"; }
err()   { printf "${RED}[ERROR ]${RESET} %s\n" "$*" >&2; }

printf "\n${BOLD}ForgeLLM Setup & Hardware Auto-Detection${RESET}\n"
printf "${DIM}Workspace: %s${RESET}\n\n" "$REPO_DIR"

# 1. Prerequisites
for cmd in docker python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    err "Required tool '$cmd' is not installed. Please install $cmd and re-run ./setup.sh."
    exit 1
  fi
done
if ! docker compose version >/dev/null 2>&1; then
  err "'docker compose' plugin not found. Please install Docker Compose v2."
  exit 1
fi
if ! docker info >/dev/null 2>&1; then
  err "Docker daemon is not reachable. Start Docker (or add your user to the 'docker' group) and retry."
  exit 1
fi
ok "Docker & Python 3 detected"

# 2. Hardware Detection
CPU_CORES="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
CPU_SIMD="scalar"
if [[ -r /proc/cpuinfo ]]; then
  if grep -qE '\bavx2\b' /proc/cpuinfo && grep -qE '\bfma\b' /proc/cpuinfo; then
    CPU_SIMD="AVX2+FMA"
    grep -qE '\bf16c\b' /proc/cpuinfo && CPU_SIMD="${CPU_SIMD}+F16C"
    grep -qE '\bavx_vnni\b' /proc/cpuinfo && CPU_SIMD="${CPU_SIMD}+VNNI"
  elif grep -qiE 'asimd|neon' /proc/cpuinfo; then
    CPU_SIMD="ARM64 NEON"
  fi
fi

HAS_NVIDIA_HOST=0
NVIDIA_GPU_NAME=""
if command -v nvidia-smi >/dev/null 2>&1; then
  if NVIDIA_GPU_NAME="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n1)" && [[ -n "$NVIDIA_GPU_NAME" ]]; then
    HAS_NVIDIA_HOST=1
  fi
fi

HAS_NVIDIA_DOCKER=0
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi 'nvidia'; then
  HAS_NVIDIA_DOCKER=1
fi

HAS_DRI_RENDER=0
if [[ -e /dev/dri/renderD128 ]]; then
  HAS_DRI_RENDER=1
fi

printf "  Host CPU        : %s cores (%s)\n" "$CPU_CORES" "$CPU_SIMD"
if [[ $HAS_NVIDIA_HOST -eq 1 ]]; then
  printf "  NVIDIA GPU      : ${GREEN}%s${RESET}\n" "$NVIDIA_GPU_NAME"
else
  printf "  NVIDIA GPU      : ${DIM}not detected${RESET}\n"
fi
if [[ $HAS_NVIDIA_DOCKER -eq 1 ]]; then
  printf "  Docker NVIDIA   : ${GREEN}configured (nvidia-container-toolkit ready)${RESET}\n"
else
  printf "  Docker NVIDIA   : ${YELLOW}not configured${RESET}\n"
fi
if [[ $HAS_DRI_RENDER -eq 1 ]]; then
  printf "  Vulkan / DRI    : ${GREEN}/dev/dri/renderD128 present${RESET}\n"
else
  printf "  Vulkan / DRI    : ${DIM}not detected${RESET}\n"
fi

install_nvidia_container_toolkit() {
  if ! command -v apt-get >/dev/null 2>&1; then
    warn "Automatic install currently supports Ubuntu/Debian/WSL2 (apt-get). Please install nvidia-container-toolkit for your distro."
    return 1
  fi
  info "Installing nvidia-container-toolkit via NVIDIA's official apt repository (sudo required)..."
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet docker 2>/dev/null; then
    sudo systemctl restart docker
  elif command -v service >/dev/null 2>&1; then
    sudo service docker restart
  else
    warn "Could not auto-restart Docker daemon. Please restart Docker manually and re-run ./setup.sh --cuda."
    return 1
  fi
  sleep 2
  if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -qi 'nvidia'; then
    HAS_NVIDIA_DOCKER=1
    ok "nvidia-container-toolkit installed and Docker NVIDIA runtime is active!"
    return 0
  fi
  warn "Docker restarted, but NVIDIA runtime was not reported yet. Try restarting Docker Desktop / daemon."
  return 1
}

# 3. Resolve Target Mode
SELECTED="$MODE"
if [[ "$MODE" == "auto" ]]; then
  if [[ $HAS_NVIDIA_HOST -eq 1 && $HAS_NVIDIA_DOCKER -eq 1 ]]; then
    SELECTED="cuda"
  elif [[ $HAS_DRI_RENDER -eq 1 ]]; then
    SELECTED="vulkan"
  else
    SELECTED="cpu"
  fi
fi

# Offer automatic nvidia-container-toolkit setup when NVIDIA GPU is present on host but Docker runtime isn't configured.
if [[ $CHECK_ONLY -eq 0 && $HAS_NVIDIA_HOST -eq 1 && $HAS_NVIDIA_DOCKER -eq 0 && ( "$MODE" == "cuda" || "$MODE" == "auto" ) ]]; then
  warn "NVIDIA GPU detected (${NVIDIA_GPU_NAME}), but nvidia-container-toolkit is not configured in Docker yet."
  DO_INSTALL=0
  if [[ $AUTO_YES -eq 1 ]]; then
    DO_INSTALL=1
  elif [[ -t 0 ]]; then
    printf "  Install & configure nvidia-container-toolkit for Docker now? [Y/n] "
    read -r ans
    if [[ -z "$ans" || "$ans" =~ ^[Yy]$ ]]; then
      DO_INSTALL=1
    fi
  fi

  if [[ $DO_INSTALL -eq 1 ]]; then
    if install_nvidia_container_toolkit; then
      SELECTED="cuda"
    elif [[ "$MODE" == "cuda" ]]; then
      err "Failed to configure nvidia-container-toolkit for forced --cuda mode."
      exit 1
    fi
  elif [[ "$MODE" == "cuda" ]]; then
    err "Cannot start forced --cuda mode until nvidia-container-toolkit is configured (re-run with './setup.sh --cuda -y' or answer 'y')."
    exit 1
  else
    warn "Skipping nvidia-container-toolkit for now (run './setup.sh --cuda' later to enable NVIDIA GPU passthrough)."
  fi
elif [[ "$SELECTED" == "cuda" && $HAS_NVIDIA_DOCKER -eq 0 ]]; then
  warn "NVIDIA GPU passthrough requires nvidia-container-toolkit (run './setup.sh --cuda' on a host with an NVIDIA GPU)."
  if [[ $CHECK_ONLY -eq 0 ]]; then
    err "Cannot start forced --cuda mode until nvidia-container-toolkit is configured."
    exit 1
  fi
elif [[ $CHECK_ONLY -eq 1 && $HAS_NVIDIA_HOST -eq 1 && $HAS_NVIDIA_DOCKER -eq 0 ]]; then
  warn "Tip: You have an NVIDIA GPU (${NVIDIA_GPU_NAME}), but nvidia-container-toolkit isn't configured in Docker yet."
  printf "  ${DIM}Run './setup.sh --cuda' to auto-install nvidia-container-toolkit and enable CUDA passthrough.${RESET}\n"
fi

printf "\n  Selected Mode   : ${BOLD}${CYAN}%s${RESET}\n\n" "$SELECTED"

if [[ $CHECK_ONLY -eq 1 ]]; then
  ok "Hardware check complete (--check mode, no changes made)."
  exit 0
fi

# 4. Build Docker dev image & native release binary
info "Building Docker toolchain image (forge-dev)..."
docker compose build forge-dev >/dev/null
ok "Docker toolchain image ready"

info "Compiling native-optimized ForgeLLM release binary inside Docker..."
docker compose run --rm -e RUSTFLAGS="-C target-cpu=native" forge-dev cargo build --release --bin forge
ok "Release binary compiled (target/release/forge)"

# 5. Start / Recreate ForgeLLM Server Container
DOCKER_GPU_ARGS=()
BACKEND_ENV="auto"
if [[ "$SELECTED" == "cuda" ]]; then
  DOCKER_GPU_ARGS+=(--gpus all)
  [[ $HAS_DRI_RENDER -eq 1 ]] && DOCKER_GPU_ARGS+=(--device /dev/dri:/dev/dri)
  BACKEND_ENV="auto"
elif [[ "$SELECTED" == "vulkan" ]]; then
  DOCKER_GPU_ARGS+=(--device /dev/dri:/dev/dri)
  BACKEND_ENV="auto"
else
  BACKEND_ENV="cpu"
fi

info "Starting ForgeLLM server container (${CONTAINER_NAME}) on http://localhost:${PORT}..."
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

# Ensure named volumes exist (match docker-compose.yml volume naming)
COMPOSE_PROJ="$(basename "$REPO_DIR" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_-]//g')"
MODELS_VOL="${COMPOSE_PROJ}_forge-models"
TARGET_VOL="${COMPOSE_PROJ}_forge-cargo-target"

docker run -d \
  --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  -p "${PORT}:8205" \
  -v "${REPO_DIR}:/workspace" \
  -v "${TARGET_VOL}:/workspace/target" \
  -v "${MODELS_VOL}:/data/models" \
  -e FORGE_HOST=0.0.0.0 \
  -e FORGE_PORT=8205 \
  -e FORGE_DATA_DIR=/data/models \
  -e FORGE_WEB_DIR=/workspace/web \
  -e FORGE_BACKEND="$BACKEND_ENV" \
  "${DOCKER_GPU_ARGS[@]}" \
  forge-llm-dev:cpu \
  /workspace/target/release/forge serve >/dev/null

# 6. Install `forge` CLI symlink into ~/.local/bin
mkdir -p "$HOME/.local/bin"
chmod +x "$REPO_DIR/tools/forge_shell.py"
ln -sfn "$REPO_DIR/tools/forge_shell.py" "$HOME/.local/bin/forge"
ok "Installed 'forge' CLI -> $HOME/.local/bin/forge"

if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
  warn "$HOME/.local/bin is not in your PATH. Add this line to ~/.bashrc or ~/.zshrc:"
  printf "  export PATH=\"\$HOME/.local/bin:\$PATH\"\n"
fi

# 7. Wait for server health
info "Waiting for http://127.0.0.1:${PORT}/api/health..."
READY=0
for _ in $(seq 1 30); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/api/health', timeout=1)" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done

if [[ $READY -ne 1 ]]; then
  err "Server did not respond on :${PORT}. Check logs: docker logs ${CONTAINER_NAME}"
  exit 1
fi
ok "ForgeLLM server is live at http://localhost:${PORT}"

printf "\n"
"$REPO_DIR/tools/forge_shell.py" diag || true
printf "\n"
"$REPO_DIR/tools/forge_shell.py" recommend || true
printf "\n${BOLD}Quickstart:${RESET}\n"
printf "  Web UI          : ${CYAN}http://localhost:%s${RESET}\n" "$PORT"
printf "  Interactive CLI : ${GREEN}forge${RESET}\n"
printf "  Diagnostics     : ${GREEN}forge diag${RESET}  |  Hardware Advisor: ${GREEN}forge recommend${RESET}  |  Bench: ${GREEN}forge bench${RESET}\n"
printf "  OpenCode Setup  : ${GREEN}forge opencode-config${RESET}\n\n"
