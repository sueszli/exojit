.PHONY: precommit-hook
precommit-hook:
	@! git rev-parse --git-dir >/dev/null 2>&1 || \
	test -n "$$(git config --get core.hooksPath)" || \
	test -e "$$(git rev-parse --git-path hooks/pre-push)" || \
	test -L "$$(git rev-parse --git-path hooks/pre-push)" || ( \
		cd "$$(git rev-parse --path-format=absolute --git-common-dir)" && mkdir -p hooks && \
		printf '#!/bin/sh\nmake precommit\n' > hooks/pre-push && chmod +x hooks/pre-push \
	)

.PHONY: fmt
fmt:
	uv run ruff check --fix *.py bench_microgpt tests
	uv run ruff format *.py bench_microgpt tests

.PHONY: lint
lint:
	uv run vulture --min-confidence 80 *.py bench_microgpt tests
	uv run pyright exojit.py backend_metal.py

.PHONY: microgpt
microgpt:
	uv run python bench_microgpt/exojit_impl.py

.PHONY: tests
tests:
	uv run pytest -W ignore tests/
	uv run lit -j $$(nproc 2>/dev/null || sysctl -n hw.logicalcpu) tests/filecheck/

.PHONY: precommit
precommit:
	uv sync
	$(MAKE) precommit-hook
	$(MAKE) fmt
	$(MAKE) lint
	uv run python example.py
	$(MAKE) tests

.PHONY: leaderboard
leaderboard:
	uv run python bench_microgpt/utils.py

.PHONY: benchmark
benchmark:
	@uv run --locked python bench_microgpt/benchmark.py
