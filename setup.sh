#!/usr/bin/env bash
# NulKast-LLM One-Command Auto-Detecting Setup Script
# Detects CPU SIMD, NVIDIA CUDA (nvidia-container-toolkit), and Vulkan (/dev/dri),
# builds NulKast-LLM inside Docker (zero host Rust/CUDA toolchain needed),
# starts the OpenAI/Ollama server + Web UI on :8205, and installs the `nk` CLI.
#
# Usage:
#   ./setup.sh                    # Auto-detect best backend (CUDA -> Vulkan -> CPU)
#   ./setup.sh --auto-model -y    # 1-shot: full setup + auto-pick & download best coding LLM
#   ./setup.sh --model <spec> -y  # 1-shot: full setup + download a specific model
#   ./setup.sh --check            # Dry-run hardware & Docker readiness report only
#   ./setup.sh --cuda             # Force NVIDIA CUDA passthrough (offers nvidia-container-toolkit)
#   ./setup.sh --cuda -y          # Same, auto-confirming nvidia-container-toolkit installation
#   ./setup.sh --vulkan           # Force Vulkan (/dev/dri) passthrough
#   ./setup.sh --cpu              # Force CPU-only SIMD mode

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODE="auto"
CHECK_ONLY=0
AUTO_YES=0
AUTO_MODEL=0
EXPLICIT_MODEL=""
PORT="${NULKAST_PORT:-8205}"
CONTAINER_NAME="nulkast-llm-ui"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --auto)   MODE="auto"; shift ;;
    --cuda)   MODE="cuda"; shift ;;
    --vulkan) MODE="vulkan"; shift ;;
    --cpu)    MODE="cpu"; shift ;;
    --check)  CHECK_ONLY=1; shift ;;
    -y|--yes) AUTO_YES=1; shift ;;
    --auto-model|--pull|--install-model) AUTO_MODEL=1; shift ;;
    --model)
      if [[ $# -lt 2 ]]; then
        echo "Option --model requires a model spec argument." >&2
        exit 1
      fi
      AUTO_MODEL=1
      EXPLICIT_MODEL="$2"
      shift 2
      ;;
    --model=*)
      AUTO_MODEL=1
      EXPLICIT_MODEL="${1#*=}"
      shift
      ;;
    -h|--help)
      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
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

info()  { printf "${CYAN}[nk-setup]${RESET} %s\n" "$*"; }
ok()    { printf "${GREEN}[  OK  ]${RESET} %s\n" "$*"; }
warn()  { printf "${YELLOW}[ WARN ]${RESET} %s\n" "$*"; }
err()   { printf "${RED}[ERROR ]${RESET} %s\n" "$*" >&2; }

printf "\n${BOLD}NulKast-LLM Setup & Hardware Auto-Detection${RESET}\n"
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
info "Building Docker toolchain image (nk-dev)..."
docker compose build nk-dev >/dev/null
ok "Docker toolchain image ready"

info "Compiling native-optimized NulKast-LLM release binary inside Docker..."
docker compose run --rm -e RUSTFLAGS="-C target-cpu=native" nk-dev cargo build --release --bin nk
ok "Release binary compiled (target/release/nk)"

# 5. Start / Recreate NulKast-LLM Server Container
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

info "Starting NulKast-LLM server container (${CONTAINER_NAME}) on http://localhost:${PORT}..."
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

# Ensure named volumes exist (match docker-compose.yml volume naming)
COMPOSE_PROJ="$(basename "$REPO_DIR" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_-]//g')"
MODELS_VOL="${COMPOSE_PROJ}_nk-models"
TARGET_VOL="${COMPOSE_PROJ}_nk-cargo-target"

# Auto-detect existing host external GGUF caches (llama.cpp, HF, Ollama, LM Studio, WSL2 Windows)
# and mount them read-only (:ro) into /data/external/<label> so nk can use them zero-copy.
DOCKER_EXT_ARGS=()
EXT_MOUNT_COUNT=0
add_ext_mount() {
  local label="$1"
  local host_dir="$2"
  if [[ -n "$host_dir" && -d "$host_dir" ]]; then
    # Avoid duplicate mount labels or duplicate host paths
    local canon
    canon="$(cd "$host_dir" 2>/dev/null && pwd -P || echo "$host_dir")"
    if [[ " ${SEEN_EXT_CANON[*]:-} " != *" ${canon} "* ]]; then
      SEEN_EXT_CANON+=("$canon")
      DOCKER_EXT_ARGS+=(-v "${canon}:/data/external/${label}:ro")
      EXT_MOUNT_COUNT=$((EXT_MOUNT_COUNT + 1))
      info "Mounting external cache read-only: ${canon} -> /data/external/${label}"
    fi
  fi
}
SEEN_EXT_CANON=()
[[ -n "${LLAMA_CACHE:-}" ]] && add_ext_mount "llama.cpp-env" "$LLAMA_CACHE"
[[ -n "${XDG_CACHE_HOME:-}" ]] && add_ext_mount "llama.cpp-xdg" "${XDG_CACHE_HOME}/llama.cpp"
add_ext_mount "llama.cpp" "${HOME}/.cache/llama.cpp"
add_ext_mount "huggingface" "${HOME}/.cache/huggingface/hub"
add_ext_mount "ollama" "${HOME}/.ollama/models"
add_ext_mount "ollama-sys" "/usr/share/ollama/.ollama/models"
add_ext_mount "lmstudio" "${HOME}/.lmstudio/models"
if [[ -d /mnt/c/Users ]]; then
  for wuser in /mnt/c/Users/*; do
    [[ -d "$wuser" ]] || continue
    wbase="$(basename "$wuser")"
    case "${wbase,,}" in
      "all users"|"default"|"default user"|"public") continue ;;
    esac
    add_ext_mount "llama.cpp-win-${wbase}" "${wuser}/AppData/Local/llama.cpp"
    add_ext_mount "llama.cpp-win-cache-${wbase}" "${wuser}/.cache/llama.cpp"
    add_ext_mount "huggingface-win-${wbase}" "${wuser}/.cache/huggingface/hub"
    add_ext_mount "ollama-win-${wbase}" "${wuser}/.ollama/models"
    add_ext_mount "lmstudio-win-${wbase}" "${wuser}/.lmstudio/models"
  done
fi
if [[ -n "${NULKAST_EXTERNAL_DIRS:-}" ]]; then
  IFS=':' read -r -a CUSTOM_EXT_DIRS <<< "$NULKAST_EXTERNAL_DIRS"
  ext_idx=1
  for cdir in "${CUSTOM_EXT_DIRS[@]}"; do
    [[ -n "$cdir" ]] && add_ext_mount "custom-${ext_idx}" "$cdir"
    ext_idx=$((ext_idx + 1))
  done
fi
if [[ $EXT_MOUNT_COUNT -gt 0 ]]; then
  DOCKER_EXT_ARGS+=(-e NULKAST_EXTERNAL_DIRS=/data/external)
fi

docker run -d \
  --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  -p "${PORT}:8205" \
  -v "${REPO_DIR}:/workspace" \
  -v "${TARGET_VOL}:/workspace/target" \
  -v "${MODELS_VOL}:/data/models" \
  -e NULKAST_HOST=0.0.0.0 \
  -e NULKAST_PORT=8205 \
  -e NULKAST_DATA_DIR=/data/models \
  -e NULKAST_WEB_DIR=/workspace/web \
  -e NULKAST_BACKEND="$BACKEND_ENV" \
  "${DOCKER_EXT_ARGS[@]}" \
  "${DOCKER_GPU_ARGS[@]}" \
  nulkast-llm-dev:cpu \
  /workspace/target/release/nk serve >/dev/null

# 6. Migrate away from legacy Python CLI & install native Rust `nk` binary into ~/.local/bin
mkdir -p "$HOME/.local/bin"
if [[ -L "$HOME/.local/bin/nk" ]]; then
  rm -f "$HOME/.local/bin/nk"
  info "Removed legacy Python 'nk' symlink from ~/.local/bin/nk"
fi
# Clean up any leftover legacy Python CLI files from older checkouts
rm -rf "$REPO_DIR/tools/nk_cli" "$REPO_DIR/tools/nk_shell.py" "$REPO_DIR/tools/nk_context.py" "$REPO_DIR/tools/nk_tools.py" 2>/dev/null || true

if docker cp "${CONTAINER_NAME}:/workspace/target/release/nk" "$HOME/.local/bin/nk.tmp" >/dev/null 2>&1 \
  && chmod +x "$HOME/.local/bin/nk.tmp" \
  && "$HOME/.local/bin/nk.tmp" --version >/dev/null 2>&1; then
  mv -f "$HOME/.local/bin/nk.tmp" "$HOME/.local/bin/nk"
  ok "Installed native Rust 'nk' CLI -> $HOME/.local/bin/nk ($("$HOME/.local/bin/nk" --version))"
else
  rm -f "$HOME/.local/bin/nk.tmp"
  err "Failed to export or execute native Rust 'nk' binary on host. Check glibc compatibility."
  exit 1
fi

if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
  if [[ $AUTO_YES -eq 1 ]]; then
    for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
      if [[ -f "$rc" ]] && ! grep -q '\.local/bin' "$rc" 2>/dev/null; then
        printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$rc"
        ok "Added ~/.local/bin to $rc"
      fi
    done
    if [[ ! -f "$HOME/.bashrc" && ! -f "$HOME/.zshrc" ]]; then
      printf 'export PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.bashrc"
      ok "Created ~/.bashrc with ~/.local/bin in PATH"
    fi
  else
    warn "$HOME/.local/bin is not in your PATH. Add this line to ~/.bashrc or ~/.zshrc:"
    printf "  export PATH=\"\$HOME/.local/bin:\$PATH\"\n"
  fi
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
ok "NulKast-LLM server is live at http://localhost:${PORT}"

if [[ $EXT_MOUNT_COUNT -gt 0 ]]; then
  info "Scanning ${EXT_MOUNT_COUNT} mounted external cache(s) for existing GGUF models..."
  NULKAST_URL="http://127.0.0.1:${PORT}" "$HOME/.local/bin/nk" scan || true
fi

printf "\n"
NULKAST_URL="http://127.0.0.1:${PORT}" "$HOME/.local/bin/nk" diag || true
printf "\n"
NULKAST_URL="http://127.0.0.1:${PORT}" "$HOME/.local/bin/nk" recommend || true

# 8. Optional 1-Shot Auto-Model Selection & Download (--auto-model / --model <spec>)
if [[ $AUTO_MODEL -eq 1 ]]; then
  printf "\n"
  PICKED_INFO="$(
    NULKAST_URL="http://127.0.0.1:${PORT}" EXPLICIT_MODEL="$EXPLICIT_MODEL" python3 - <<'PY'
import json, os, sys, urllib.request

base = os.environ["NULKAST_URL"]
explicit = os.environ.get("EXPLICIT_MODEL", "").strip()
try:
    with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as r:
        installed = {m["name"] for m in json.loads(r.read().decode()).get("models", [])}
except Exception:
    installed = set()

if explicit:
    status = "installed" if explicit in installed else "pull"
    print(f"{status}\t{explicit}\tExplicitly requested model")
    sys.exit(0)

try:
    with urllib.request.urlopen(f"{base}/api/hardware", timeout=5) as r:
        hw = json.loads(r.read().decode())
except Exception as e:
    print(f"error\t\tFailed to query /api/hardware: {e}")
    sys.exit(0)

recs = hw.get("recommendations") or []
if not recs:
    print("error\t\tNo model recommendations returned by /api/hardware")
    sys.exit(0)

top = recs[0]
spec = top.get("pull", "").strip()
role = f"{top.get('role', 'Recommended Coder')} ({top.get('size_gb', '?')} GiB · {top.get('tier', 'auto')})"
status = "installed" if spec in installed else "pull"
print(f"{status}\t{spec}\t{role}")
PY
  )"
  IFS=$'\t' read -r PICK_STATUS PICK_MODEL PICK_DESC <<< "$PICKED_INFO"
  if [[ "$PICK_STATUS" == "installed" ]]; then
    ok "Best coding model already installed: ${PICK_MODEL} (${PICK_DESC})"
  elif [[ "$PICK_STATUS" == "pull" && -n "$PICK_MODEL" ]]; then
    info "Auto-selected best coding model for this hardware: ${PICK_DESC}"
    info "Downloading ${PICK_MODEL}..."
    NULKAST_URL="http://127.0.0.1:${PORT}" "$HOME/.local/bin/nk" pull "$PICK_MODEL"
    ok "Downloaded & verified ${PICK_MODEL}"
  else
    warn "Auto-model selection skipped: ${PICK_DESC:-unknown error}"
  fi
fi

printf "\n${BOLD}Quickstart:${RESET}\n"
printf "  Web UI          : ${CYAN}http://localhost:%s${RESET}\n" "$PORT"
printf "  Interactive CLI : ${GREEN}nk${RESET}  (or ${GREEN}nk -y${RESET} for auto-approve)\n"
printf "  Diagnostics     : ${GREEN}nk diag${RESET}  |  Hardware Advisor: ${GREEN}nk recommend${RESET}  |  Bench: ${GREEN}nk bench${RESET}\n"
printf "  OpenCode Setup  : ${GREEN}nk opencode-config${RESET}\n\n"
