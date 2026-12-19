.PHONY: install install-dev test test-unit test-integration lint type fmt clean curate train eval export serve docker-build docker-run docker-push

PYTHON ?= python3.11
CONFIG ?= configs/dpo_v5e.yaml
EXPORT_DIR ?= ./exports/tunix_dpo_gemma_3_1b_it
IMAGE_NAME ?= tunix-dpo-serve
GCP_PROJECT ?= your-gcp-project

install:
	pip install -e .

install-dev:
	pip install -e '.[all]'
	pre-commit install

test:
	pytest

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

lint:
	ruff check src tests

fmt:
	ruff format src tests

type:
	mypy src

clean:
	rm -rf build/ dist/ *.egg-info/ src/*.egg-info/ .pytest_cache/ .mypy_cache/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +

curate:
	tunix-curate --format dpo --output_dir ./data

train:
	tunix-train --config $(CONFIG)

eval:
	tunix-eval --base_model google/gemma-3-1b-it \
	           --tuned_model ./checkpoints/dpo_v5e_run/final \
	           --output_dir ./benchmark_results

export:
	tunix-export --checkpoint_dir ./checkpoints/dpo_v5e_run/final \
	             --base_model google/gemma-3-1b-it \
	             --output_dir $(EXPORT_DIR)

serve:
	tunix-serve --model $(EXPORT_DIR) --port 8000

docker-build:
	docker build -t $(IMAGE_NAME):latest .

docker-run:
	docker run --rm --gpus all -p 8000:8000 \
	  -v $(abspath $(EXPORT_DIR)):/models/tunix_dpo_gemma_3_1b_it:ro \
	  $(IMAGE_NAME):latest

docker-push:
	docker tag $(IMAGE_NAME):latest gcr.io/$(GCP_PROJECT)/$(IMAGE_NAME):latest
	docker push gcr.io/$(GCP_PROJECT)/$(IMAGE_NAME):latest
