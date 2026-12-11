.PHONY: setup setup-check summary qa arch fixtures test test-ci test-local test-local-full test-all test-gpu clippy fmt build build-release build-native build-gpu perf-report

setup:
	@./setup.sh

setup-check:
	@./setup.sh --check

summary:
	@python3 tools/nk_dev.py summary

arch:
	@python3 tools/nk_dev.py verify-arch

fixtures:
	@python3 tools/gguf_fixture_gen.py --out-dir fixtures

qa:
	@python3 tools/nk_dev.py qa

test:
	@docker compose run --rm nk-dev cargo test --workspace

test-all:
	@python3 tools/test_harness.py

test-ci:
	@python3 tools/verify_ptx_and_shaders.py
	@python3 tools/test_harness.py --ci

test-local:
	@python3 tools/local_gpu_regression.py

test-local-full:
	@python3 tools/local_gpu_regression.py --with-qwen4

test-gpu:
	@docker compose --profile gpu run --rm nk-dev-gpu cargo test --workspace --features cuda,vulkan

clippy:
	@docker compose run --rm nk-dev cargo clippy --workspace --all-targets -- -D warnings

fmt:
	@docker compose run --rm nk-dev cargo fmt --all -- --check

build:
	@docker compose run --rm nk-dev cargo build --workspace

build-release:
	@docker compose run --rm nk-dev cargo build --release --bin nk

build-native:
	@docker compose run --rm -e RUSTFLAGS="-C target-cpu=native" nk-dev cargo build --release --bin nk

build-gpu:
	@docker compose --profile gpu build nk-dev-gpu

perf-report:
	@python3 tools/perf_harness.py report
