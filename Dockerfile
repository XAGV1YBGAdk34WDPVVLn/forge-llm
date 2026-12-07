# syntax=docker/dockerfile:1.7
# ForgeLLM Multi-Stage Docker Toolchain
# Targets:
#   - dev-cpu : Fast Rust 1.85 builder/tester (CPU SIMD, unit tests, clippy)
#   - dev-gpu : CUDA 12.8 (Blackwell sm_120) + Vulkan SPIR-V + Rust 1.85
#   - runtime : Lean production image serving :8205

FROM rust:slim-bookworm AS dev-cpu
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config ca-certificates python3 sqlite3 \
    && rm -rf /var/lib/apt/lists/*
RUN rustup component add clippy rustfmt
ENV CARGO_TERM_COLOR=always
CMD ["cargo", "test", "--workspace"]

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS dev-gpu
WORKDIR /workspace
ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:$PATH \
    CUDA_ARCH=sm_120
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates build-essential pkg-config python3 sqlite3 \
    libvulkan-dev vulkan-tools glslang-tools spirv-tools mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal \
    && rustup component add clippy rustfmt
CMD ["cargo", "test", "--workspace"]

FROM dev-cpu AS builder-cpu
COPY Cargo.toml ./
COPY crates ./crates
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/workspace/target \
    cargo build --release --bin forge && \
    cp /workspace/target/release/forge /usr/local/bin/forge

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libvulkan1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder-cpu /usr/local/bin/forge /usr/local/bin/forge
COPY web /srv/forge/web
ENV FORGE_HOST=0.0.0.0 \
    FORGE_PORT=8205 \
    FORGE_DATA_DIR=/data/models \
    FORGE_WEB_DIR=/srv/forge/web
VOLUME ["/data/models"]
EXPOSE 8205
ENTRYPOINT ["/usr/local/bin/forge"]
CMD ["serve"]
