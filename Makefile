.PHONY: install data train app api test lint notebooks docker

install:
	pip install -r requirements-dev.txt && pip install -e .

data:            ## regenerate the synthetic dataset
	rm -f data/tickets.csv && python -m ticket_intel.train --no-figures

train:           ## train all models, write reports/metrics.json + figures
	python -m ticket_intel.train

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn api.main:app --reload

test:
	pytest -q

lint:
	ruff check src app api tests scripts

notebooks:
	cd notebooks && jupyter nbconvert --to notebook --execute --inplace *.ipynb

docker:
	docker build -t ticket-intel . && docker run -p 8501:8501 --env-file .env ticket-intel
