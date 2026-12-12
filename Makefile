PYTHON := uv run --project services/api --frozen --group dev

.PHONY: run stop logs lint test test-unit test-integration test-system test-system-local verify verify-score evidence
run:
	bash scripts/run.sh
stop:
	docker compose down
	python3 scripts/cloud-auth.py stop "$$(docker compose config --format json | python3 -c 'import json,sys; print(next(v["source"] for v in json.load(sys.stdin)["services"]["api"]["volumes"] if v["target"] == "/run/stepwise-auth"))')"
logs:
	docker compose logs --no-color
lint:
	$(PYTHON) ruff check --select E9,F services shared scripts tests
	$(PYTHON) ruff check --exclude ms3/colab --select E9,F63,F7,F82 ms3
	npm run lint
test: test-unit test-integration
test-unit:
	$(PYTHON) pytest tests/unit -q
	npm test
test-integration:
	$(PYTHON) pytest tests/integration -q
test-system:
	npm run test:system
test-system-local:
	npx playwright test -c playwright.local.config.mjs
verify:
	python3 -m scripts.verify
verify-score:
	python3 -m scripts.verify --score-only
evidence:
	bash scripts/evidence.sh

.PHONY: coverage
coverage:
	$(PYTHON) pytest tests/unit tests/integration -q --cov=services --cov=shared --cov-report=term-missing --cov-report=json:runtime/coverage.json --cov-report=xml:runtime/coverage.xml --cov-fail-under=70
