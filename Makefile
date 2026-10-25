.PHONY: run stop logs test verify evidence ms3-data ms3-smoke
run:
	bash scripts/run.sh
stop:
	docker compose down
logs:
	docker compose logs --no-color
test:
	uv run --directory services/api --group dev pytest ../../tests/unit -q
verify:
	python3 scripts/verify.py
evidence:
	bash scripts/evidence.sh
ms3-data:
	docker compose --profile ms3 run --rm essays
ms3-smoke:
	docker compose --profile ms3 run --rm train
