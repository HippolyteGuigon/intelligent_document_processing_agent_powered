.DEFAULT_GOAL := help
.PHONY: help venv install activate shell clean pre-commit lint run_pytest evaluate compare_pages \
	serve_vllm serve_fake_vllm compare_backends

VENV := .venv
MODEL_CONFIG ?= configs/qwen_vl_3b.yaml
NUM_SAMPLES ?= 50
BACKEND ?= transformers
DATASET ?= docvqa
PAGES ?= all
MAX_PAGES ?= 0

help: ## Affiche les commandes disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-17s\033[0m %s\n", $$1, $$2}'

venv: ## Crée l'environnement virtuel uv (.venv)
	uv venv $(VENV)

install: ## Installe les dépendances et les hooks pre-commit
	uv sync
	uv run pre-commit install

pre-commit: ## Lance les hooks pre-commit sur tous les fichiers
	uv run pre-commit run --all-files --show-diff-on-failure

lint: ## Lint et formatage avec Ruff
	uv run ruff check --fix .
	uv run ruff format .

run_pytest: ## Lance les tests
	uv run pytest

evaluate: ## Évalue la baseline (BACKEND=transformers|vllm, DATASET=..., PAGES=all|oracle, MAX_PAGES=..., MODEL_CONFIG=..., NUM_SAMPLES=...)
	uv run python -m docagent_kv.evaluation.run_baseline \
		--model-config $(MODEL_CONFIG) --num-samples $(NUM_SAMPLES) \
		--backend $(BACKEND) \
		--dataset $(DATASET) --pages $(PAGES) --max-pages $(MAX_PAGES)

compare_pages: ## Compare toutes les pages et page seule (ALL=trace.jsonl, ORACLE=trace.jsonl)
	uv run python -m docagent_kv.evaluation.compare_pages $(ALL) $(ORACLE)

serve_vllm: ## Lance le modèle sur vLLM, GPU CUDA requis (MODEL_CONFIG=...)
	uv run python -m docagent_kv.serving.serve_vllm --model-config $(MODEL_CONFIG)

serve_fake_vllm: ## Lance un faux serveur vLLM, sans modèle ni GPU (MODEL_CONFIG=...)
	uv run python -m docagent_kv.serving.fake_vllm --model-config $(MODEL_CONFIG)

compare_backends: ## Compare deux moteurs (REF=trace.jsonl, NEW=trace.jsonl)
	uv run python -m docagent_kv.evaluation.compare_backends $(REF) $(NEW)

activate: ## Affiche la commande pour activer l'environnement
	@echo "Pour activer l'environnement, lancez :"
	@echo "  source $(VENV)/bin/activate"
	@echo "Ou utilisez 'make shell' pour ouvrir un shell déjà activé."

shell: install ## Ouvre un nouveau shell avec l'environnement activé (quitter avec 'exit')
	@. $(VENV)/bin/activate && exec $$SHELL

clean: ## Supprime l'environnement virtuel
	rm -rf $(VENV)
