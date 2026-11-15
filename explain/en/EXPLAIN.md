# Simple RNN — full step-by-step explanation

This document walks through **exactly** what this repo does: sine CSV → sliding windows → vanilla `nn.RNN` → next-step MSE → autoregressive forecast.

It is a **tiny sequence model**. It is **not** an LSTM, GRU, or Transformer.

[မြန်မာမူ](../mm/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## 0. Big picture

![Big picture](assets/00-big-picture.png)

| Piece | Role |
|-------|------|
| **Window** | Last `SEQ_LEN=20` values |
| **RNN** | Reads the window one step at a time; keeps a **hidden state** |
| **Linear head** | Maps final hidden vector → one next value |
| **Train** | MSE between prediction and true next sample |
| **Predict** | Feed prediction back in (autoregressive rollout) |

```text
dataset/sine/sine_wave.csv
        │
        ▼  sliding windows  (src/dataset.py)
  x: [B, 20, 1]   y: [B, 1]
        │
        ▼  SimpleRNN  (src/model.py)
  nn.RNN → last timestep → Linear(H→1)
        │
        ▼  train  (src/train.py)
  MSE + Adam → output/model.pt
        │
        ▼  predict  (src/predict.py)
  seed window → roll out N future steps → forecast.png
```

**Intuition:** an MLP sees one fixed vector. An RNN sees a **sequence** and updates memory (`h`) after each step, so order matters.

---

## 1. Why an RNN here?

A sine wave is a **time series**: the next value depends on recent history, not on a single unrelated number.

| Approach | What it sees | Fit for sine next-step? |
|----------|--------------|-------------------------|
| One scalar → Linear | only `x_t` | weak (no phase/history) |
| Flattened window → MLP | 20 numbers as a bag | works, but no explicit time order |
| **RNN over window** | 20 steps + hidden state | natural for sequences |

We use a **vanilla RNN** on purpose: few parts, easy to read in `src/model.py`.

---

## 2. The data: sine CSV + sliding windows

File: `dataset/sine/sine_wave.csv` (built by `make data` / `make train`).

```text
index,value
0,0.0
1,0.09983341664
2,0.19866933079
...
```

500 samples of `sin(i * 0.1)`.

### Sliding window

`src/dataset.py` → `make_windows`:

```text
series:  v0  v1  v2  ...  v19  v20  v21  ...
          └────── window ──────┘   ▲
                                   │
                              target (next value)
```

- Input `x[i] = series[i : i+20]` → shape `(20,)` then unsqueezed to `(20, 1)`
- Target `y[i] = series[i+20]` → shape `(1,)`
- Number of examples = `500 - 20 = 480`
- Split: **80% train / 20% test** (contiguous)

Batched shapes in the loaders:

```text
x: (batch, 20, 1)
y: (batch, 1)
```

`batch_first=True` in `nn.RNN` matches this layout.

---

## 3. What is a hidden state?

At each time step `t`, a vanilla RNN does roughly:

```text
h_t = tanh( W_ih · x_t + W_hh · h_{t-1} + b )
```

| Symbol | Meaning |
|--------|---------|
| `x_t` | input at step `t` (here: 1 number) |
| `h_{t-1}` | memory from the previous step |
| `h_t` | updated memory |
| `W_ih`, `W_hh` | learnable weights (input→hidden, hidden→hidden) |

![Hidden state unroll](assets/01-hidden-state.png)

```text
h_0 = 0
  │
  ▼
x_0 → RNN cell → h_1 → out_0
  │
  ▼
x_1 → RNN cell → h_2 → out_1
  │
  ▼
 ...
  │
  ▼
x_19 → RNN cell → h_20 → out_19   ← we use this last output
```

The recurrence is the loop **hidden → next step**. Unrolled in time, it looks like a deep chain of the **same** weights.

---

## 4. Architecture in this repo

`SimpleRNN` in `src/model.py` (defaults from `src/config.py`):

```text
x  [B, 20, 1]
 │
 ▼  nn.RNN(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
out [B, 20, 32]    h_n [1, B, 32]
 │
 ▼  out[:, -1, :]     # last timestep only
last [B, 32]
 │
 ▼  Linear(32 → 1)
y_hat [B, 1]
```

![Architecture](assets/02-architecture.png)

### Parameter count (≈ 1,153)

| Block | Math | Count |
|-------|------|------:|
| RNN input→hidden | `1×32` weights + `32` bias | 64 |
| RNN hidden→hidden | `32×32` weights + `32` bias | 1,056 |
| Linear head | `32×1` weights + `1` bias | 33 |
| **Total** | | **1,153** |

PyTorch’s `nn.RNN` packs the two linear maps + biases inside the cell. We only add the final `fc` head.

### Why take the last timestep?

For **next-step prediction**, the last hidden vector has already “seen” the whole window. Earlier `out[:, t, :]` values are intermediate summaries; we discard them for the loss.

---

## 5. One forward pass (shapes)

```text
batch_x:     (32, 20, 1)     # BATCH_SIZE=32, SEQ_LEN=20
     │
     ▼  self.rnn(x)
out:         (32, 20, 32)
h_n:         (1, 32, 32)     # (num_layers, batch, hidden)
     │
     ▼  out[:, -1, :]
last:        (32, 32)
     │
     ▼  self.fc(last)
prediction:  (32, 1)
```

Code path (`src/model.py`):

```text
out, h_n = self.rnn(x, h)
last = out[:, -1, :]
prediction = self.fc(last)
return prediction, h_n
```

---

## 6. Training loop

`src/train.py` — same family of ideas as the 3-neuron project, but **mini-batched** over windows.

```text
for each epoch:
  for each batch (x, y):
    pred, _ = model(x)
    loss = MSE(pred, y)
    loss.backward()
    optimizer.step()   # Adam, lr=0.01
```

| Hyperparameter | Default | Where |
|----------------|--------:|-------|
| `EPOCHS` | 100 | `config.py` |
| `BATCH_SIZE` | 32 | `config.py` |
| `LR` | 0.01 | `config.py` |
| `SEQ_LEN` | 20 | `config.py` |
| `HIDDEN_SIZE` | 32 | `config.py` |
| Loss | MSE | next-step regression |
| Optimizer | Adam | |

After training:

| Artifact | Meaning |
|----------|---------|
| `output/model.pt` | weights + `hidden_size` / `num_layers` / `seq_len` |
| `output/train.log` | mirrored console log |
| `output/prediction.png` | test actual vs predicted (one-step) |

Checkpoint keys (`RnnCheckpoint` in `src/predict.py`):

```text
model, hidden_size, num_layers, seq_len
```

---

## 7. Evaluation (one-step)

`src/evaluate.py` runs the held-out windows **without** feeding predictions back:

```text
for each test window:
  pred = model(window)          # one next value
  compare to true series[t+20]
```

That measures **teacher-forced / one-step** accuracy (MSE). It is easier than long rollouts because each input window is still real data.

---

## 8. Predict: autoregressive forecast

`src/predict.py` starts from the **last 20 points** of the CSV, then loops:

```text
window = series[-20:]
for step in 1 .. STEPS:
  y_hat = model(window)           # shape → one float
  append y_hat to forecast
  window = window[1:] + [y_hat]   # slide: drop oldest, add prediction
```

![Autoregressive forecast](assets/03-forecast.png)

This is **autoregressive**: errors can compound over many steps. One-step test MSE can look excellent while a long forecast slowly drifts — that is expected for a tiny vanilla RNN.

Writes `output/forecast.png`.

```bash
make predict
make predict STEPS=200
```

---

## 9. Vocabulary map (this project)

| Term | In this repo |
|------|----------------|
| **Sequence** | Ordered sine samples |
| **Window / seq_len** | 20 past values fed as one example |
| **Hidden state `h`** | RNN memory vector (size 32) |
| **Timestep** | One position inside the window |
| **Recurrence** | Same RNN cell reused across timesteps |
| **One-step prediction** | Predict `t+1` from a real window |
| **Autoregressive** | Predict, then feed prediction back in |
| **Parameter** | RNN weights/biases + linear head (~1,153) |
| **Hyperparameter** | `SEQ_LEN`, `HIDDEN_SIZE`, `LR`, `EPOCHS`, … |
| **MSE** | Mean squared error on next value |
| **Epoch** | One full pass over train windows |
| **Batch** | Several windows updated together |

---

## 10. Vanilla RNN vs LSTM / GRU / Transformer

| Model | Memory idea | Typical use |
|-------|-------------|-------------|
| **Vanilla RNN** (this repo) | single `h`, tanh | short sequences, teaching |
| **LSTM / GRU** | gated memory | longer sequences, older NLP |
| **Transformer** | attention over all positions | modern NLP / LLMs |

Vanilla RNNs can suffer **vanishing gradients** on long dependencies. Our window is only length 20 and the signal is a smooth sine, so a plain RNN is enough.

---

## 11. Mental picture

Think of reading the sine wave **left to right** with a sticky note (`h`):

1. See `x_0` → jot a summary on the note  
2. See `x_1` → rewrite the note using old note + new value  
3. … repeat through `x_19`  
4. Read the final note → guess the next height on the wave  

Training nudges the “how to rewrite the note” rules (weights) so the guess matches the true next sample.

---

## 12. File map

| Path | Role |
|------|------|
| `src/config.py` | paths, `SEQ_LEN`, sizes, device |
| `src/dataset.py` | CSV → windows → DataLoaders |
| `src/model.py` | `SimpleRNN` |
| `src/train.py` | train + checkpoint |
| `src/evaluate.py` | test MSE + `prediction.png` |
| `src/predict.py` | multi-step forecast |
| `src/logger.py` | console + `train.log` |
| `src/main.py` | `train` / `predict` CLI |
| `dataset/sine/sine_wave.csv` | synthetic series |
| `output/` | `model.pt`, logs, plots |

---

## 13. Commands

```bash
make train                 # data (if needed) + train
make predict STEPS=100     # forecast
make clean                 # wipe output/
```

---

[မြန်မာမူ](../mm/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)
