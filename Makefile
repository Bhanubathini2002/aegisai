.PHONY: up test lint eval redteam load seed
up:        ## full stack
	docker compose up --build
test:      ## all phase tests (offline, no services needed)
	.venv/bin/python -m pytest -q
lint:
	.venv/bin/ruff check apps/api tests scripts
eval:      ## regression eval gate
	.venv/bin/python scripts/eval_gate.py
redteam:   ## adversarial security runner
	.venv/bin/python scripts/red_team.py
load:      ## throughput vs latency (locust, headless)
	.venv/bin/locust -f scripts/load_test.py --headless -u 20 -r 5 -t 30s --host http://localhost:8000
seed:
	.venv/bin/python scripts/seed_demo.py
