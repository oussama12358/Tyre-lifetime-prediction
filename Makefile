PY ?= python

.PHONY: install data optimize train evaluate simulate app test fast clean
install:    ; $(PY) -m pip install -r requirements.txt
data:       ; $(PY) scripts/generate_data.py
optimize:   ; $(PY) scripts/optimize.py
train:      ; $(PY) scripts/train.py
evaluate:   ; $(PY) scripts/evaluate.py --sections all
simulate:   ; $(PY) scripts/run_simulation.py --compare
app:        ; streamlit run app/Home.py
test:       ; $(PY) -m pytest -q
fast:       ; $(PY) scripts/generate_data.py --mode fast && $(PY) scripts/train.py --mode fast && $(PY) scripts/evaluate.py --mode fast
clean:      ; rm -rf .pytest_cache **/__pycache__
