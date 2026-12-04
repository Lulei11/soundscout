PY ?= python

.PHONY: help install data analysis train product hypotheses report landing test api dashboard all clean

help:
	@echo "install   - install dependencies"
	@echo "data      - clean raw data"
	@echo "analysis  - EDA tables, figures, insights.md"
	@echo "train     - train 5 models + metrics"
	@echo "product   - Free/Premium, ads, years, personas, product report"
	@echo "hypotheses - 14 hypothesis checks + JSON/MD/figure"
	@echo "report    - one-page HTML report"
	@echo "landing   - self-contained landing page"
	@echo "test      - pytest (pipeline + models + API + hypotheses)"
	@echo "api       - run FastAPI on :8000"
	@echo "dashboard - run Streamlit on :8501"
	@echo "all       - full pipeline + tests"

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m src.prepare_data

analysis:
	$(PY) -m src.analysis

train:
	$(PY) -m src.train_models

product:
	$(PY) -m src.product_analysis

hypotheses:
	$(PY) -m src.hypotheses

report:
	$(PY) -m src.make_report

landing:
	$(PY) -m src.landing

test:
	$(PY) -m pytest -q

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

dashboard:
	$(PY) -m streamlit run app.py --server.port 8501

all: data analysis train product hypotheses report landing test
	@echo "Done: reports/report.html, landing.html, reports/hypotheses.md"

clean:
	$(PY) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['__pycache__', '.pytest_cache', 'src/__pycache__', 'tests/__pycache__', 'api/__pycache__']]"
