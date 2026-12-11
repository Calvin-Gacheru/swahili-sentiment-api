SENT_LANG ?= swa
.PHONY: data train install test lint all clean serve docker gate repro mlflow-ui monitor

install:
	pip install -e ".[dev,mlops]"

data:
	python -m swsent.data --lang $(SENT_LANG)

train:
	python -m swsent.train --lang $(SENT_LANG)

all: data train

serve:
	uvicorn swsent.api:app --reload --port 8000

docker:
	docker build -t swahili-sentiment-api .
	docker run --rm -p 8000:8000 swahili-sentiment-api

gate:
	python -m swsent.quality_gate

repro:
	dvc repro

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

monitor:
	python -m swsent.monitoring

test:
	pytest -q

lint:
	ruff check src tests

clean:
	rm -rf data models logs mlruns mlflow.db reports/*.json reports/*.png reports/*.html .pytest_cache
