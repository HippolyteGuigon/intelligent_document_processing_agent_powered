.DEFAULT_GOAL := help
.PHONY: help venv install activate shell clean pre-commit lint run_pytest

VENV := .venv

help: ## Affiche les commandes disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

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

activate: ## Affiche la commande pour activer l'environnement
	@echo "Pour activer l'environnement, lancez :"
	@echo "  source $(VENV)/bin/activate"
	@echo "Ou utilisez 'make shell' pour ouvrir un shell déjà activé."

shell: install ## Ouvre un nouveau shell avec l'environnement activé (quitter avec 'exit')
	@. $(VENV)/bin/activate && exec $$SHELL

clean: ## Supprime l'environnement virtuel
	rm -rf $(VENV)
