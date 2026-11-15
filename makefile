PYTHON ?= python3

STEPS ?= 100
SEED ?=

.PHONY: train predict clean

train:
	$(PYTHON) src/main.py train

predict:
ifneq ($(SEED),)
	$(PYTHON) src/main.py predict --steps $(STEPS) --seed "$(SEED)"
else
	$(PYTHON) src/main.py predict --steps $(STEPS)
endif

# Remove generated artifacts (keeps dataset/ and source).
clean:
	rm -rf output
	rm -rf src/__pycache__
	find . -name '.DS_Store' -delete
	find . -name '*.pyc' -delete
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
