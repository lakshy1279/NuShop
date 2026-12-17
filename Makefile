.PHONY: install rebuild-index eval demo

PYTHON := .venv/bin/python
PYTHONPATH := src:.

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

rebuild-index:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nushop.cli --rebuild-index

eval:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m eval.run_eval

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m nushop.cli --file data/dev_queries.txt --metrics
