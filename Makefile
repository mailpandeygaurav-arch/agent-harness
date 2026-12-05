.PHONY: install install-all test lint eval demo smoke run
install:     ; pip install -e ".[dev]"
install-all: ; pip install -e ".[dev,llm,tracing]"
test:        ; pytest -q
lint:        ; ruff check .
eval:        ; python -m harness.evals            # release gate: exits 1 if it fails
demo:        ; python scripts/demo.py             # every layer, offline, no keys
smoke:       ; python scripts/smoke_llm.py        # live check against your real provider (.env keys)
run:         ; uvicorn harness.api:create_app --factory --reload --port 8000
