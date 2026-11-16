# Simple RNN — အဆင့်ဆင့် အပြည့်အစုံ ရှင်းလင်းချက်

ဤစာရွက်သည် ဤ repo လုပ်ပုံကို **တိတိကျကျ** လိုက်ရှင်းသည်။  
စာသား → character id → sliding window → **NumPy CharRNN** (လက်ဖြင့် forward + BPTT) → နောက်စာလုံး → autoregressive ထုတ်လုပ်ခြင်း။

**NumPy ဖြင့် ကိုယ်တိုင် ရေးသော** သေးငယ် sequence model ဖြစ်သည်။ PyTorch **မသုံး**။ LSTM, GRU, Transformer **မဟုတ်**။

[English](../en/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## ၀။ ပုံကြီး

![ပုံကြီး](assets/00-big-picture.png)

| အပိုင်း | အခန်းကဏ္ဍ |
|---------|-----------|
| **Text** | `dataset/text/sample.txt` ကို character စီးကြောင်းအဖြစ် |
| **Vocab** | ထူးခြားစာလုံးများ → ကိန်းပြည့် id |
| **Window** | နောက်ဆုံး `SEQ_LEN=20` character id |
| **Embed** | ဇယား `embedding_weights[id]` → vector |
| **RNN** | အဆင့်တိုင်း `tanh` ဖြင့် `hidden_state` အပ်ဒိတ် |
| **Head** | နောက်ဆုံး `hidden_state` → vocab logits |
| **Train** | Softmax CE + **လက်ရေး BPTT** + NumPy Adam |
| **Predict** | နောက်စာလုံးကို greedy ယူပြီး window ထဲ ပြန်ထည့် |

```text
dataset/text/sample.txt
        │
        ▼  char vocab + windows  (src/dataset.py)
  x: [B, 20] ids    y: [B] next-id
        │
        ▼  CharRNN  (src/model.py)  — NumPy သာ
  embedding_weights[character_ids] → hidden_t = tanh(...) → logits = hidden @ hidden_to_output_weights + output_bias
        │
        ▼  train  (src/train.py)
  CE + BPTT + Adam → output/model.npz
        │
        ▼  predict  (src/predict.py)
  seed → စာလုံး N ခု → forecast.txt
```

**နားလည်ရန်:** MLP သည် ပုံသေ vector တစ်ခုသာ မြင်သည်။  
RNN သည် **sequence** မြင်ပြီး စာလုံးတိုင်းတွင် sticky note (`h`) ကို ပြန်ရေးသည် — **အစဉ်** အရေးကြီးသည်။

**ဘာကြောင့် PyTorch မသုံးသလဲ?** embedding ဇယား၊ RNN သင်္ချာ၊ softmax CE၊ BPTT၊ Adam အားလုံးကို NumPy ဖြင့် မြင်အောင်။

---

## ၁။ ဒီမှာ ဘာကြောင့် RNN လဲ?

စာသားသည် **sequence** ဖြစ်သည်။ နောက်စာလုံးသည် မကြာသေးမီ သမိုင်းပေါ် မူတည်သည် (`"th"` → မကြာခဏ `"e"`)။

| နည်းလမ်း | မြင်ရသောအရာ | နောက်စာလုံးနှင့် ကိုက်သလား |
|----------|--------------|------------------------------|
| Bag of chars → MLP | အစဉ်မရှိ id | အားနည်း |
| Flatten window → MLP | id ၂၀ အိတ်လို | လုပ်နိုင်၊ သို့သော် အချိန်ဆင့် မျှဝေမရှိ |
| **RNN ဖြင့် window** | ၂၀ ဆင့် + hidden state | sequence အတွက် သဘာဝကျ |

**Vanilla tanh RNN** ကို ရည်ရွယ်ချက်ရှိရှိ သုံးသည် — matrix နည်း၊ `src/model.py` ထဲ BPTT ဖတ်ရလွယ်။

---

## ၂။ ဒေတာ: စာသား → id → windows

ဖိုင်: `dataset/text/sample.txt` (UTF-8 plain text)။

1. Vocab = စီထားသော ထူးခြားစာလုံးများ → `stoi` / `itos`
2. ဖိုင်တစ်ခုလုံးကို 1D id အဖြစ် encode
3. Sliding windows:

```text
ids:  c0  c1  c2  ...  c19  c20  c21  ...
       └────── window ──────┘   ▲
                                │
                           target (နောက်စာလုံး id)
```

- Input `x[i] = ids[i : i+20]` → `(20,)`
- Target `y[i] = ids[i+20]` → စကလာ id
- ခွဲခြား: **80% train / 20% test**
- Batch: NumPy `BatchIter` (`DataLoader` မရှိ)

---

## ၃။ Hidden state ဆိုတာ ဘာလဲ?

အချိန်ဆင့် `t` တိုင်း:

```text
hidden_t = tanh( embedding_at_t @ input_to_hidden_weights + hidden_{t-1} @ hidden_to_hidden_weights + hidden_bias )
```

| သင်္ကေတ | အဓိပ္ပာယ် |
|---------|-----------|
| `embedding_at_timestep` | ဆင့် `t` ၏ character embedding (`embedding_weights[id]`) |
| `hidden_state` (အရင်) | အရင်ဆင့်မှ မှတ်ဉာဏ် |
| `hidden_state` (လက်ရှိ) | အပ်ဒိတ်လုပ်ပြီး မှတ်ဉာဏ် |
| `input_to_hidden_weights`, `hidden_to_hidden_weights` | သင်ယူနိုင်သော matrix များ |
| `hidden_bias` | tanh အတွင်း bias |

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
id_19 → embedding_weights → emb_19 → RNN cell → hidden_20  ← logits အတွက် သုံး
```

အဆင့်တိုင်းတွင် **တူညီသော weight** များကို ပြန်သုံးသည် (ဒါက recurrence)။

---

## ၄။ ဤ repo ၏ architecture

`src/model.py` ထဲ `CharRNN`:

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

မူရင်း (`src/config.py`): `SEQ_LEN=20`, `EMBED_SIZE=32`, `HIDDEN_SIZE=64`။

### Parameter များ (V≈44 တွင် ~10k)

| အပိုင်း | ပုံသဏ္ဍာန် |
|---------|------------|
| `embedding_weights` | `[V, 32]` |
| `input_to_hidden_weights` | `[32, 64]` |
| `hidden_to_hidden_weights` | `[64, 64]` |
| `hidden_bias` | `[64]` |
| `hidden_to_output_weights` | `[64, V]` |
| `output_bias` | `[V]` |

### ဘာကြောင့် နောက်ဆုံး timestep သာ loss လဲ?

“နောက် token” သင်ခြင်းနှင့် တူသည် — window တစ်ခုလုံး ဖတ်ပြီး **နောက်စာလုံးတစ်ခု** ခန့်မှန်းသည်။  
BPTT က အဆင့် ၂၀ အားလုံးကို ဖြတ်သွားသေးသောကြောင့် အရင်စာလုံးများလည်း ကူညီနိုင်သည်။

---

## ၅။ Loss နှင့် accuracy

Logits နှင့် အမှန် နောက် id ပေါ် softmax CE (`model.loss_and_acc`):

```text
probs = softmax(logits)
loss  = -mean(log probs[row, target])
acc   = mean(argmax(probs) == target)
```

Backprop အတွက် `logit_gradients`: `probs - one_hot(target)` (batch ပျမ်းမျှ)။

---

## ၆။ လက်ရေး BPTT (အရေးကြီးသော အပိုင်း)

PyTorch ဆိုရင် `loss.backward()`။  
ဤတွင် `model.backward(cache, logit_gradients)` က လက်ဖြင့် လုပ်သည်:

1. `logit_gradients` မှ `hidden_to_output_weights`, `output_bias` gradient
2. နောက်ဆုံး hidden သို့ `hidden_state_gradients`
3. `timestep = T-1 … 0` အတွက်:
   - `tanh` ဖြတ်: `pre_activation_gradients = hidden_state_gradients * (1 - hidden²)`
   - `input_to_hidden_weights`, `hidden_to_hidden_weights`, `hidden_bias`, embedding တန်းများသို့
   - `hidden_state_gradients ←` အရင်ဆင့်
4. NumPy Adam (`src/optim.py`) က parameter ခြောက်ခု အပ်ဒိတ်

အချိန်အလိုက် ပြန်လည်ပျံ့နှံ့ခြင်းသည် BPTT ဖြစ်သည်။

---

## ၇။ သင်ကြားမှု လည်ပတ်မှု

`src/train.py`:

```text
for each epoch:
  for each batch (x, y):
    logits, cache = model.forward(x)
    loss, acc, logit_gradients = model.loss_and_acc(logits, y)
    grads = model.backward(cache, logit_gradients)
    optimizer.step(model, grads)   # NumPy Adam
```

`output/model.npz` (weights + `chars` vocab) နှင့် `output/train.log` သိမ်းသည်။

```bash
make train
```

---

## ၈။ Predict: autoregressive စာလုံးများ

`src/predict.py`:

```text
window = နောက်ဆုံး စာလုံး ၂၀ (သို့ --seed)
for step in 1 .. STEPS:
  next_id = argmax(model(window))
  စာလုံး ထည့်
  window = window[1:] + [next_id]
```

![Autoregressive forecast](assets/03-forecast.png)

`output/forecast.txt` ရေးသည်။

```bash
make predict STEPS=200
make predict STEPS=200 SEED="To be or not to be"
```

ရှည်လျား generation တွင် အမှား စုပုံနိုင်သည် — သေးငယ် vanilla RNN အတွက် မျှော်လင့်ရသည်။

---

## ၉။ ဝေါဟာရ မြေပုံ (ဤ project)

| ဝေါဟာရ | ဤ repo တွင် |
|---------|-------------|
| **Character / token** | စာသားမှ Unicode စာလုံး တစ်လုံး |
| **Vocab** | ထူးခြားစာလုံး ↔ ကိန်းပြည့် id |
| **Embedding** | ဇယား `embedding_weights` ၏ တန်း |
| **Hidden state** | `hidden_state` — RNN မှတ်ဉာဏ် vector (အရွယ် ၆၄) |
| **BPTT** | window အဆင့် ၂၀ ဖြတ် reverse |
| **Autoregressive** | ခန့်မှန်းစာလုံးကို ပြန်ထည့်ခြင်း |
| **Parameter** | `embedding_weights`, `input_to_hidden_weights`, `hidden_to_hidden_weights`, `hidden_bias`, `hidden_to_output_weights`, `output_bias` |
| **Checkpoint** | `output/model.npz` |

---

## ၁၀။ NumPy vs PyTorch (တူညီသော အတွေး)

| အပိုင်း | ဤနေရာ (NumPy) | ပုံမှန် PyTorch |
|---------|----------------|----------------|
| Embed | `embedding_weights[character_ids]` | `nn.Embedding` |
| RNN step | လက်ရေး `tanh(...)` | `nn.RNN` |
| Gradient | `backward` → `ParameterGradients` | `loss.backward()` |
| Update | `src/optim.py` Adam | `torch.optim.Adam` |
| Save | `np.savez` → `.npz` | `torch.save` → `.pt` |

---

## ၁၁။ Vanilla RNN vs LSTM / GRU / Transformer

| Model | မှတ်ဉာဏ် အတွေး | ပုံမှန် သုံးစွဲမှု |
|-------|----------------|-------------------|
| **Vanilla RNN** (ဤ repo) | `h` တစ်ခု၊ tanh | sequence တို၊ သင်ကြားရေး |
| **LSTM / GRU** | gated memory | sequence ပိုရှည် |
| **Transformer** | နေရာများအကြား attention | ခေတ်သစ် NLP / LLM |

---

## ၁၂။ စိတ်ထဲ ပုံဖော်ရန်

စာသားကို **ဘယ်မှညာ** ဖတ်ပြီး sticky note (`h`) ကိုင်ထားသည်ဟု မြင်ပါ:

1. စာလုံး မြင် → embedding ရှာ → note ပြန်ရေး  
2. စာလုံး ၂၀ အထိ ထပ်လုပ်  
3. note ဖတ် → ဖြစ်နိုင်ဆုံး နောက်စာလုံး ရွေး  
4. ထုတ်လုပ်ချိန်: ထိုစာလုံးကို ဆက်ပြီး window ဆွဲ |

သင်ကြားခြင်းသည် note ပြန်ရေး စည်းမျဉ်းများ (weights) ကို ညှိပြီး အမှန် နောက်စာလုံးနှင့် ကိုက်အောင် လုပ်ခြင်း ဖြစ်သည်။

---

## ၁၃။ ဖိုင် မြေပုံ

| လမ်းကြောင်း | အခန်းကဏ္ဍ |
|-------------|-----------|
| `src/config.py` | လမ်းကြောင်း၊ အရွယ်၊ LR |
| `src/dataset.py` | text → vocab → windows → batches |
| `src/model.py` | `CharRNN` forward + BPTT |
| `src/optim.py` | NumPy Adam |
| `src/train.py` | train → `model.npz` |
| `src/evaluate.py` | test loss / accuracy |
| `src/predict.py` | စာလုံး ထုတ် |
| `src/main.py` | CLI |
| `dataset/text/sample.txt` | corpus |
| `output/` | checkpoint, log, forecast |

---

## ၁၄။ အမိန့်များ

```bash
make train
make predict STEPS=100
make predict STEPS=200 SEED="To be or not to be"
make clean
```

---

[English](../en/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)
