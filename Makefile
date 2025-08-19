.PHONY: setup test lint format type-check clean docker-build docker-run

# Development setup
setup:
	pip install poetry
	poetry install
	poetry run pre-commit install

# Testing
test:
	poetry run pytest tests/ -v --cov=src/fintrix --cov-report=term-missing

test-fast:
	poetry run pytest tests/ -x --tb=short

# Linting and formatting
lint:
	poetry run ruff check src/ scripts/ tests/
	poetry run black --check src/ scripts/ tests/
	poetry run mypy src/ scripts/

format:
	poetry run ruff check --fix src/ scripts/ tests/
	poetry run black src/ scripts/ tests/

type-check:
	poetry run mypy src/ scripts/

# Data operations
fetch-crypto:
	poetry run python scripts/fetch.py --symbol BTCUSDT --tf 1m --limit 1000

fetch-all:
	poetry run python scripts/fetch.py --symbol BTCUSDT,ETHUSDT,SOLUSDT --tf 1m --limit 1000 --resample 15m,30m,1h

# Backtesting
backtest-btc:
	poetry run python scripts/backtest.py --symbol BTCUSDT --tf 15m

backtest-all:
	poetry run python scripts/backtest.py --symbol BTCUSDT,ETHUSDT --tf 15m,30m

# Scanning
scan-once:
	poetry run python scripts/scan_async.py --symbols BTCUSDT,ETHUSDT --tfs 15m,30m

scan-loop:
	poetry run python scripts/scan_async.py --symbols BTCUSDT,ETHUSDT,SOLUSDT,XAUUSD --tfs 15m,30m --loop --sleep 300

# Paper trading
paper-trade:
	poetry run python scripts/paper_trade.py --symbol BTCUSDT --tf 15m --risk_pct 0.5

# Dashboard
dashboard:
	poetry run streamlit run dashboard/app.py --server.port 5000 --server.address 0.0.0.0

# Docker operations
docker-build:
	docker build -t fintrix-ai .

docker-run:
	docker-compose up -d

docker-logs:
	docker-compose logs -f

docker-down:
	docker-compose down

# Cleanup
clean:
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name "*.egg-info" -delete
