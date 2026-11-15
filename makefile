PYTHON ?= python3

TASK ?= sine
STEPS ?= 100
SEED ?=

.PHONY: train predict clean data

data:
	$(PYTHON) -c "import math, csv; from pathlib import Path; \
p = Path('dataset/sine/sine_wave.csv'); p.parent.mkdir(parents=True, exist_ok=True); \
rows = [(i, math.sin(i * 0.1)) for i in range(500)]; \
f = p.open('w', newline=''); w = csv.writer(f); \
w.writerow(['index', 'value']); w.writerows(rows); f.close(); \
print(f'wrote {p} ({len(rows)} samples)')"

# Only regenerate sine CSV when training the sine task.
train:
ifeq ($(TASK),sine)
	@$(MAKE) data
endif
	$(PYTHON) src/main.py train --task $(TASK)

predict:
ifeq ($(TASK),text)
ifneq ($(SEED),)
	$(PYTHON) src/main.py predict --task text --steps $(STEPS) --seed "$(SEED)"
else
	$(PYTHON) src/main.py predict --task text --steps $(STEPS)
endif
else
	$(PYTHON) src/main.py predict --task sine --steps $(STEPS)
endif

# Remove generated artifacts (keeps dataset/ and source).
clean:
	rm -rf output
	rm -rf src/__pycache__
	find . -name '.DS_Store' -delete
	find . -name '*.pyc' -delete
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
