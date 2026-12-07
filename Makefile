.PHONY: setup setup-check summary qa arch fixtures test test-all test-gpu clippy fmt build build-release build-native build-gpu perf-report

setup:
	@./setup.sh

setup-check:
	@./setup.sh --check

summary:
	@python3 tools/forge_dev.py summary

arch:
	@python3 tools/forge_dev.py verify-arch

fixtures:
	@python3 tools/gguf_fixture_gen.py --out-dir fixtures

qa:
	@python3 tools/forge_dev.py qa

test:
	@docker compose run --rm forge-dev cargo test --workspace

test-all:
	@python3 tools/test_harness.py --with-bench

test-gpu:
	@docker compose --profile gpu run --rm forge-dev-gpu cargo test --workspace --features cuda,vulkan

clippy:
	@docker compose run --rm forge-dev cargo clippy --workspace --all-targets -- -D warnings

fmt:
	@docker compose run --rm forge-dev cargo fmt --all -- --check

build:
	@docker compose run --rm forge-dev cargo build --workspace

build-release:
	@docker compose run --rm forge-dev cargo build --release --bin forge

build-native:
	@docker compose run --rm -e RUSTFLAGS="-C target-cpu=native" forge-dev cargo build --release --bin forge

build-gpu:
	@docker compose --profile gpu build forge-dev-gpu

perf-report:
	@python3 tools/perf_harness.py report
