.DEFAULT_GOAL := help
.PHONY: help venv install activate shell clean

VENV := .venv

help: ## Affiche les commandes disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

venv: ## Crée l'environnement virtuel uv (.venv)
	uv venv $(VENV)

install: ## Installe/synchronise les dépendances avec uv
	uv sync

activate: ## Affiche la commande pour activer l'environnement
	@echo "Pour activer l'environnement, lancez :"
	@echo "  source $(VENV)/bin/activate"
	@echo "Ou utilisez 'make shell' pour ouvrir un shell déjà activé."

shell: install ## Ouvre un nouveau shell avec l'environnement activé (quitter avec 'exit')
	@. $(VENV)/bin/activate && exec $$SHELL

clean: ## Supprime l'environnement virtuel
	rm -rf $(VENV)
