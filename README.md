# Simple RNN (PyTorch)

Vanilla character-level RNN: predict the **next character** from a short window.

```text
window of char ids  →  Embedding  →  nn.RNN  →  Linear(H→V)  →  next char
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

Uses `dataset/text/sample.txt`. Writes:

- `output/model.pt` — weights + vocab
- `output/train.log` — console-mirrored training log

## Predict

```bash
make predict
make predict STEPS=200
make predict STEPS=200 SEED="To be or not to be"
# or: python3 src/main.py predict --steps 200 --seed "To be or not to be"
```

Writes `output/forecast.txt`.

## Custom text

Replace or edit `dataset/text/sample.txt` (any UTF-8 plain text), then:

```bash
make clean
make train
make predict STEPS=300
```

## Clean

```bash
make clean
```

Removes `output/`. Does not touch `dataset/` or source.

## Explain

- English: [`explain/en/EXPLAIN.md`](explain/en/EXPLAIN.md)
- 中文: [`explain/cn/EXPLAIN.md`](explain/cn/EXPLAIN.md)
- မြန်မာ: [`explain/mm/EXPLAIN.md`](explain/mm/EXPLAIN.md)

## Layout

| Path | Description |
|------|-------------|
| `src/model.py` | `CharRNN` — Embed + `nn.RNN` + linear head |
| `src/dataset.py` | Text → char vocab + sliding windows |
| `src/train.py` | Train loop, checkpoint |
| `src/evaluate.py` | Held-out loss + accuracy |
| `src/predict.py` | Character generation |
| `src/config.py` | Paths, seq len, epochs, LR, device |
| `src/main.py` | CLI (`train` / `predict`) |
| `dataset/text/sample.txt` | Character corpus |
| `output/` | Checkpoint, log, forecast |
