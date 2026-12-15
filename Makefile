# Targets of Sections 12.6 and 12.7. Later sections add the repository targets to this file.
PYTHON   ?= python3
NOTEBOOK ?= NextHikes Solutions - Notebook - 2.ipynb
REPRO_REQUIREMENTS ?= requirements-notebook.lock
IMAGE    ?= tweetclf:local
MODEL_ARTIFACT_SHA256 := $(shell $(PYTHON) -c "import json;print(json.load(open('models/serving/metadata.json'))['artifact_sha256'])")

# bitwise on Linux; on macOS the reference and a Linux container use different numerical libraries (labels must still be equal)
CONTAINER_TOL ?= $(if $(filter Linux,$(shell uname -s)),0,1e-9)

.PHONY: help venv-lean reload-check reload-check-http reproduce reproduce-selftest traceability test smoke \
        format lint security lock lock-notebook pin-base docker-build docker-verify up down

help:
	@echo "venv-lean          build .venv-lean with exactly the libraries of the reference run"
	@echo "reload-check       fresh isolated process in the lean environment against the 11.11 reference set"
	@echo "reload-check-http  the same rows through the HTTP API (starts the service on a free port)"
	@echo "reproduce          run the whole notebook twice in a fresh environment and compare (AC-04, AC-05)"
	@echo "traceability       requirements-to-tests matrix from the JUnit files"
	@echo "test | smoke       the deterministic test suite | the quick smoke subset"
	@echo "format | lint      black on the code | ruff, black --check, mypy, import-linter (what CI runs)"
	@echo "security           bandit and pip-audit (what CI runs)"
	@echo "lock | lock-notebook  regenerate the hash-locked requirement files (service and CI | notebook environment)"
	@echo "pin-base           write the current digest of python:3.13-slim into the Dockerfile"
	@echo "docker-build | docker-verify | up | down   build the image | build and verify it | run it with compose | stop it"

venv-lean: .venv-lean/bin/python
.venv-lean/bin/python:
	$(PYTHON) -m venv .venv-lean
	$(PYTHON) scripts/reload_check.py --print-pins > .venv-lean/pins.txt
	.venv-lean/bin/pip install --quiet -r .venv-lean/pins.txt

reload-check: venv-lean
	$(PYTHON) scripts/reload_check.py --python .venv-lean/bin/python --report reports/reload_report.json

reload-check-http:
	$(PYTHON) scripts/reload_check.py --mode http --start-server --report reports/reload_report_http.json

.venv-repro/bin/python:
	@test -f $(REPRO_REQUIREMENTS) || { echo "$(REPRO_REQUIREMENTS) does not exist: run 'make lock-notebook' in the environment that runs the notebook"; exit 1; }
	$(PYTHON) -m venv .venv-repro
	.venv-repro/bin/pip install --quiet --require-hashes --no-deps -r $(REPRO_REQUIREMENTS)
	.venv-repro/bin/pip install --quiet nbclient nbformat ipykernel

reproduce: .venv-repro/bin/python
	.venv-repro/bin/python scripts/reproduce.py --notebook "$(NOTEBOOK)" --keep-executed reports/executed

reproduce-selftest:
	$(PYTHON) scripts/reproduce.py --self-test

traceability:
	$(PYTHON) scripts/traceability.py --junit reports/tests/junit_run3.xml reports/tests/junit_perf.xml $(wildcard reports/tests/junit_127.xml) --gates reports/gate_log.json

test:
	$(PYTHON) -m pytest tests -m "not perf"

smoke:
	$(PYTHON) -m pytest tests -m smoke

# ---- 12.7: code quality, locks, container
format:
	black src scripts tests

lint:
	ruff check src scripts tests
	black --check src scripts tests
	mypy
	PYTHONPATH=src lint-imports

security:
	bandit -q -r src -ll
	pip-audit --require-hashes --disable-pip -r requirements.lock

lock:
	$(PYTHON) scripts/reload_check.py --print-pins > constraints-model.txt
	uv pip compile requirements-app.txt -c constraints-model.txt --universal --generate-hashes --python-version 3.13 -o requirements.lock
	uv pip compile requirements-ci.in -c constraints-model.txt --universal --generate-hashes --python-version 3.13 -o requirements-ci.lock

# run this in the environment that runs the notebook (the kernel's virtual environment): it freezes what is installed there
lock-notebook:
	$(PYTHON) -m pip freeze --exclude-editable > requirements-notebook.in
	uv pip compile requirements-notebook.in --generate-hashes --python-version 3.13 -o requirements-notebook.lock

pin-base:
	$(PYTHON) scripts/pin_base_image.py

docker-build:
	docker build --build-arg MODEL_ARTIFACT_SHA256=$(MODEL_ARTIFACT_SHA256) -t $(IMAGE) .

docker-verify:
	$(PYTHON) scripts/container_verify.py --build --image $(IMAGE) --tolerance $(CONTAINER_TOL)

up:
	MODEL_ARTIFACT_SHA256=$(MODEL_ARTIFACT_SHA256) docker compose up --build -d

down:
	docker compose down
