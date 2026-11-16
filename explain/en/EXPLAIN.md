# Simple RNN — full step-by-step explanation

This document walks through **exactly** what this repo does: text file → character ids → sliding windows → **NumPy CharRNN** (manual forward + BPTT) → next-character prediction → autoregressive generation.

It is a **tiny sequence model from scratch**. No PyTorch. It is **not** an LSTM, GRU, or Transformer.

[မြန်မာမူ](../mm/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## 0. Big picture

![Big picture](assets/00-big-picture.png)

| Piece | Role |
|-------|------|
| **Text** | `dataset/text/sample.txt` as a character stream |
| **Vocab** | Unique characters → integer ids |
| **Window** | Last `SEQ_LEN=20` character ids |
| **Embed** | Lookup table `embedding_weights[id]` → vector |
| **RNN** | Updates `hidden_state` each step (`tanh`) |
| **Head** | Final `hidden_state` → logits over vocab |
| **Train** | Softmax cross-entropy + **manual BPTT** + NumPy Adam |
| **Predict** | Greedy next char, feed back into the window |

```text
dataset/text/sample.txt
        │
        ▼  char vocab + windows  (src/dataset.py)
  x: [B, 20] ids    y: [B] next-id
        │
        ▼  CharRNN  (src/model.py)  — NumPy only
  embedding_weights[character_ids] → hidden_t = tanh(...) → logits = hidden @ hidden_to_output_weights + output_bias
        │
        ▼  train  (src/train.py)
  CE + BPTT + Adam → output/model.npz
        │
        ▼  predict  (src/predict.py)
  seed → roll out N chars → forecast.txt
```

**Intuition:** an MLP sees one fixed vector. An RNN sees a **sequence** and rewrites a sticky note (`h`) after each character, so order matters.

**Why no PyTorch?** So every piece is visible: embedding table, RNN math, softmax CE, BPTT, Adam — all in plain NumPy.

---

## 1. Why an RNN here?

Text is a **sequence**: the next character depends on recent history (`"th"` → often `"e"`).

| Approach | What it sees | Fit for next-char? |
|----------|--------------|--------------------|
| Bag of chars → MLP | ids with no order | weak |
| Flattened window → MLP | 20 ids as a bag | works, but no shared time step |
| **RNN over window** | 20 steps + hidden state | natural for sequences |

We use a **vanilla tanh RNN** on purpose: few matrices, readable BPTT in `src/model.py`.

---

## 2. The data: text → ids → windows

File: `dataset/text/sample.txt` (UTF-8 plain text).

1. Build vocab = sorted unique characters → `stoi` / `itos`
2. Encode whole file to a 1D id array
3. Sliding windows:

```text
ids:  c0  c1  c2  ...  c19  c20  c21  ...
       └────── window ──────┘   ▲
                                │
                           target (next char id)
```

- Input `x[i] = ids[i : i+20]` → shape `(20,)`
- Target `y[i] = ids[i+20]` → scalar id
- Split: **80% train / 20% test**
- Batches: NumPy `BatchIter` (no `DataLoader`)

---

## 3. What is a hidden state?

At each time step `t`:

```text
hidden_t = tanh( embedding_at_t @ input_to_hidden_weights + hidden_{t-1} @ hidden_to_hidden_weights + hidden_bias )
```

| Symbol | Meaning |
|--------|---------|
| `embedding_at_timestep` | embedding of character at step `t` (`embedding_weights[id]`) |
| `hidden_state` (previous) | memory from the previous step |
| `hidden_state` (current) | updated memory |
| `input_to_hidden_weights`, `hidden_to_hidden_weights` | learnable matrices |
| `hidden_bias` | bias added inside the tanh |

![Hidden state unroll](assets/01-hidden-state.png)

```text
hidden_0 = 0
  │
  ▼
id_0 → embedding_weights → emb_0 → RNN cell → hidden_1
  │
  ▼
id_1 → embedding_weights → emb_1 → RNN cell → hidden_2
  │
  ▼
 ...
  │
  ▼
id_19 → embedding_weights → emb_19 → RNN cell → hidden_20  ← used for logits
```

Same weights are **reused** at every step (that is the recurrence).

---

## 4. Architecture in this repo

`CharRNN` in `src/model.py`:

```text
character_ids  [batch, 20]
 │
 ▼  embedding_weights[character_ids]     shape [V, embed_size]
embeddings  [batch, 20, 32]
 │
 ▼  for timestep in 0..19:
 │     hidden = tanh(
 │         emb_t @ input_to_hidden_weights
 │       + hidden @ hidden_to_hidden_weights
 │       + hidden_bias
 │     )
 │
 ▼  logits = hidden @ hidden_to_output_weights + output_bias     [batch, V]
```

![Architecture](assets/02-architecture.png)

Defaults (`src/config.py`): `SEQ_LEN=20`, `EMBED_SIZE=32`, `HIDDEN_SIZE=64`.

### Parameters (example ~10k for V≈44)

| Block | Shape |
|-------|-------|
| `embedding_weights` | `[V, 32]` |
| `input_to_hidden_weights` | `[32, 64]` |
| `hidden_to_hidden_weights` | `[64, 64]` |
| `hidden_bias` | `[64]` |
| `hidden_to_output_weights` | `[64, V]` |
| `output_bias` | `[V]` |

### Why only the last timestep for the loss?

Same idea as “next token” training: after reading the whole window, predict **one** next character. BPTT still flows back through all 20 steps so earlier characters can help.

---

## 5. Loss and accuracy

Softmax cross-entropy on logits vs true next id (`model.loss_and_acc`):

```text
probs = softmax(logits)
loss  = -mean(log probs[row, target])
acc   = mean(argmax(probs) == target)
```

`logit_gradients` for backprop: `probs - one_hot(target)` (averaged over batch).

---

## 6. Manual BPTT (the important part)

PyTorch would do `loss.backward()`. Here `model.backward(cache, logit_gradients)` does it by hand:

1. Gradients into `hidden_to_output_weights`, `output_bias` from `logit_gradients`
2. `hidden_state_gradients` into the final hidden state
3. For `timestep = T-1 … 0`:
   - through `tanh`: `pre_activation_gradients = hidden_state_gradients * (1 - hidden²)`
   - into `input_to_hidden_weights`, `hidden_to_hidden_weights`, `hidden_bias`, embedding rows
   - `hidden_state_gradients ←` previous step
4. NumPy Adam (`src/optim.py`) updates all six parameter arrays

That loop **through time** is Backpropagation Through Time (BPTT).

---

## 7. Training loop

`src/train.py`:

```text
for each epoch:
  for each batch (x, y):
    logits, cache = model.forward(x)
    loss, acc, logit_gradients = model.loss_and_acc(logits, y)
    grads = model.backward(cache, logit_gradients)
    optimizer.step(model, grads)   # NumPy Adam
```

Saves `output/model.npz` (weights + `chars` vocab array) and `output/train.log`.

```bash
make train
```

---

## 8. Predict: autoregressive characters

`src/predict.py`:

```text
window = last 20 chars (or --seed)
for step in 1 .. STEPS:
  next_id = argmax(model(window))
  append char
  window = window[1:] + [next_id]
```

![Autoregressive forecast](assets/03-forecast.png)

Writes `output/forecast.txt`.

```bash
make predict STEPS=200
make predict STEPS=200 SEED="To be or not to be"
```

Errors can compound over long rollouts — expected for a tiny vanilla RNN.

---

## 9. Vocabulary map (this project)

| Term | In this repo |
|------|----------------|
| **Character / token** | One Unicode char from the text file |
| **Vocab** | Unique chars ↔ integer ids |
| **Embedding** | Row of table `embedding_weights` |
| **Hidden state** | `hidden_state` — RNN memory vector (size 64) |
| **BPTT** | Backprop through the 20-step window |
| **Autoregressive** | Feed predicted char back in |
| **Parameter** | `embedding_weights`, `input_to_hidden_weights`, `hidden_to_hidden_weights`, `hidden_bias`, `hidden_to_output_weights`, `output_bias` |
| **Checkpoint** | `output/model.npz` |

---

## 10. NumPy vs PyTorch (same idea)

| Piece | Here (NumPy) | Typical PyTorch |
|-------|--------------|-----------------|
| Embed | `embedding_weights[character_ids]` | `nn.Embedding` |
| RNN step | hand-written `tanh(...)` | `nn.RNN` |
| Gradients | `backward` → `ParameterGradients` | `loss.backward()` |
| Update | `src/optim.py` Adam | `torch.optim.Adam` |
| Save | `np.savez` → `.npz` | `torch.save` → `.pt` |

---

## 11. Vanilla RNN vs LSTM / GRU / Transformer

| Model | Memory idea | Typical use |
|-------|-------------|-------------|
| **Vanilla RNN** (this repo) | single `h`, tanh | short sequences, teaching |
| **LSTM / GRU** | gated memory | longer sequences |
| **Transformer** | attention over positions | modern NLP / LLMs |

---

## 12. Mental picture

Read the text **left to right** with a sticky note (`h`):

1. See char → look up embedding → rewrite the note  
2. Repeat for 20 chars  
3. Read the note → pick the most likely next character  
4. At generate time: append that char and slide the window  

Training adjusts the rewrite rules (weights) so the guess matches the true next character.

---

## 13. File map

| Path | Role |
|------|------|
| `src/config.py` | paths, sizes, LR |
| `src/dataset.py` | text → vocab → windows → batches |
| `src/model.py` | `CharRNN` forward + BPTT |
| `src/optim.py` | NumPy Adam |
| `src/train.py` | train loop → `model.npz` |
| `src/evaluate.py` | test loss / accuracy |
| `src/predict.py` | generate characters |
| `src/main.py` | CLI |
| `dataset/text/sample.txt` | corpus |
| `output/` | checkpoint, log, forecast |

---

## 14. Commands

```bash
make train
make predict STEPS=100
make predict STEPS=200 SEED="To be or not to be"
make clean
```

---

[မြန်မာမူ](../mm/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)
