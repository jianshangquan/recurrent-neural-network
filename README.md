# Simple RNN (PyTorch)

Vanilla recurrent network that predicts the **next value** of a sine wave from a short sliding window.

```text
window [t … t+T-1]  →  nn.RNN  →  Linear  →  value at t+T
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
make train
# or: python3 src/main.py train
```

Generates `dataset/sine_wave.csv` if missing, then trains. Writes:

- `output/model.pt` — weights + architecture metadata
- `output/train.log` — console-mirrored training log
- `output/prediction.png` — test actual vs predicted

## Predict

```bash
make predict
make predict STEPS=200
# or: python3 src/main.py predict --steps 200
```

Autoregressive rollout from the end of the series → `output/forecast.png`.

## Clean

```bash
make clean
```

Removes `output/` (checkpoint, logs, plots). Does not touch `dataset/` or source.

## Explain

Step-by-step guide (with SVG diagrams in `explain/{en,cn,mm}/assets/`):

- English: [`explain/en/EXPLAIN.md`](explain/en/EXPLAIN.md)
- 中文: [`explain/cn/EXPLAIN.md`](explain/cn/EXPLAIN.md)
- မြန်မာ: [`explain/mm/EXPLAIN.md`](explain/mm/EXPLAIN.md)

## Layout

| Path | Description |
|------|-------------|
| `src/model.py` | `SimpleRNN` — `nn.RNN` + linear head |
| `src/dataset.py` | Load CSV + sliding windows |
| `src/train.py` | Train loop, checkpoint |
| `src/evaluate.py` | Held-out MSE + prediction plot |
| `src/predict.py` | Multi-step forecast |
| `src/logger.py` | Console + `train.log` logger |
| `src/config.py` | Paths, seq len, epochs, LR, device |
| `src/main.py` | CLI (`train` / `predict`) |
| `dataset/sine_wave.csv` | Synthetic sine series |
| `output/` | Checkpoint, log, plots |
