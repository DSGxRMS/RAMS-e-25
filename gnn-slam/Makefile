.PHONY: test data graphs validate train evaluate ablations rank

test:
	python -m pytest

data:
	python scripts/01_generate_data.py

graphs:
	python scripts/02_build_graphs.py

validate:
	python scripts/03_validate_representation.py

train:
	python scripts/04_train.py

evaluate:
	python scripts/05_evaluate.py

ablations:
	python scripts/06_run_ablations.py

rank:
	python scripts/07_rank_example.py