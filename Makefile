UV := uv
PYTHON := $(UV) run python

STORE := $(firstword $(wildcard $(HOME)/goinfre /goinfre/$(USER) \
	$(HOME)/sgoinfre /sgoinfre/$(USER)))

ifneq ($(STORE),)
BASE := $(STORE)/rag_against_the_machine
export UV_CACHE_DIR := $(BASE)/uv_cache
export UV_PYTHON_INSTALL_DIR := $(BASE)/uv_python
export UV_LINK_MODE := copy
export HF_HOME := $(BASE)/hf_cache
export TORCH_HOME := $(BASE)/torch_cache
export MYPY_CACHE_DIR := $(BASE)/mypy_cache
endif

.PHONY: setup install reinstall run debug lint lint-strict test
.PHONY: clean fclean info

setup:
	@test -z "$(STORE)" || mkdir -p $(BASE)

install: setup
	$(UV) sync

reinstall: fclean install

run: setup
	$(PYTHON) -m src $(ARGS)

debug: setup
	$(PYTHON) -m pdb -m src $(ARGS)

lint: setup
	$(UV) run flake8 .
	$(UV) run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict: setup
	$(UV) run flake8 .
	$(UV) run mypy . --strict

test: setup
	$(UV) run pytest

clean:
	find . -type d -name __pycache__ -not -path "./data/*" \
		-prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

fclean: clean
	rm -rf .venv
	@test -z "$(STORE)" || rm -rf $(BASE)

info:
	@echo "STORE = $(if $(STORE),$(STORE),none)"
	@echo "BASE  = $(BASE)"
	@echo "VENV  = $(CURDIR)/.venv"
