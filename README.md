# Simple RNN (NumPy, from scratch)

Vanilla character-level RNN **without PyTorch**: embedding + tanh RNN + softmax, with manual BPTT.

```text
ids  →  E[ids]  →  h_t = tanh(x W_xh + h W_hh + b)  →  logits = h W_hy + b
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

- `output/model.npz` — weights + vocab
- `output/train.log` — console-mirrored training log

## Predict

```bash
make predict
make predict STEPS=200
make predict STEPS=200 SEED="To be or not to be"
```

Writes `output/forecast.txt`.

## Custom text

Edit `dataset/text/sample.txt`, then `make clean && make train`.

## Clean

```bash
make clean
```

## Explain

- English: [`explain/en/EXPLAIN.md`](explain/en/EXPLAIN.md)
- 中文: [`explain/cn/EXPLAIN.md`](explain/cn/EXPLAIN.md)
- မြန်မာ: [`explain/mm/EXPLAIN.md`](explain/mm/EXPLAIN.md)

## Layout

| Path | Description |
|------|-------------|
| `src/model.py` | `CharRNN` forward + BPTT |
| `src/optim.py` | NumPy Adam |
| `src/dataset.py` | Text → vocab + windows + batches |
| `src/train.py` | Train loop, `model.npz` |
| `src/evaluate.py` | Held-out loss + accuracy |
| `src/predict.py` | Character generation |
| `src/config.py` | Paths, sizes, LR |
| `dataset/text/sample.txt` | Character corpus |
| `output/` | Checkpoint, log, forecast |

## vs PyTorch

| Piece | Here (NumPy) | PyTorch |
|-------|--------------|---------|
| Embed | `E[ids]` table | `nn.Embedding` |
| RNN step | hand-written `tanh(...)` | `nn.RNN` |
| Gradients | manual BPTT in `backward` | `loss.backward()` |
| Update | NumPy Adam in `optim.py` | `torch.optim.Adam` |
| Checkpoint | `np.savez` → `.npz` | `torch.save` → `.pt` |
