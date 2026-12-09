#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/spv"
mkdir -p "$OUT_DIR"

for src in "${SCRIPT_DIR}"/*.comp; do
    name="$(basename "$src" .comp)"
    out="${OUT_DIR}/${name}.spv"
    echo "[vulkan-spv] compiling ${name}.comp -> spv/${name}.spv"
    glslangValidator -V --target-env vulkan1.2 "$src" -o "$out"
    spirv-opt -O "$out" -o "$out"
    spirv-val --target-env vulkan1.2 "$out"
done
echo "[vulkan-spv] all shaders compiled and validated!"
