PYTHON ?= python3

STEPS ?= 100

.PHONY: train predict clean data

data:
	$(PYTHON) -c "import math, csv; from pathlib import Path; \
p = Path('dataset/sine_wave.csv'); \
rows = [(i, math.sin(i * 0.1)) for i in range(500)]; \
f = p.open('w', newline=''); w = csv.writer(f); \
w.writerow(['index', 'value']); w.writerows(rows); f.close(); \
print(f'wrote {p} ({len(rows)} samples)')"

train: data
	$(PYTHON) src/main.py train

predict:
	$(PYTHON) src/main.py predict --steps $(STEPS)

# Remove generated artifacts (keeps dataset/ and source).
clean:
	rm -rf output
	rm -rf src/__pycache__
	find . -name '.DS_Store' -delete
	find . -name '*.pyc' -delete
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
