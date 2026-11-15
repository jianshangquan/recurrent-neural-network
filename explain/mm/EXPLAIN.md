# Simple RNN — အဆင့်ဆင့် အပြည့်အစုံ ရှင်းလင်းချက်

ဤစာရွက်သည် ဤ repo လုပ်ပုံကို **တိတိကျကျ** လိုက်ရှင်းသည်။  
sine CSV → sliding window → vanilla `nn.RNN` → နောက်တန်ဖိုး MSE → autoregressive ခန့်မှန်း။

**သေးငယ်သော sequence model** ဖြစ်သည်။ LSTM, GRU, Transformer **မဟုတ်**။

[English](../en/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)

---

## ၀။ ပုံကြီး

![ပုံကြီး](assets/00-big-picture.png)

| အပိုင်း | အခန်းကဏ္ဍ |
|---------|-----------|
| **Window** | နောက်ဆုံး `SEQ_LEN=20` တန်ဖိုးများ |
| **RNN** | window ကို တစ်ဆင့်ချင်း ဖတ်ပြီး **hidden state** ထိန်းသည် |
| **Linear head** | နောက်ဆုံး hidden vector → နောက်တန်ဖိုး တစ်ခု |
| **Train** | ခန့်မှန်းနှင့် အမှန် နောက်နမူနာကြား MSE |
| **Predict** | ခန့်မှန်းကို ပြန်ထည့် (autoregressive rollout) |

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
  seed window → အနာဂတ် N ဆင့် → forecast.png
```

**နားလည်ရန်:** MLP သည် ပုံသေ vector တစ်ခုသာ မြင်သည်။  
RNN သည် **sequence** မြင်ပြီး အဆင့်တိုင်းတွင် မှတ်ဉာဏ် (`h`) ကို အပ်ဒိတ်လုပ်သည် — **အစဉ်အလိုက်** အရေးကြီးသည်။

---

## ၁။ ဒီမှာ ဘာကြောင့် RNN လဲ?

sine wave သည် **time series** ဖြစ်သည်။ နောက်တန်ဖိုးသည် မကြာသေးမီ သမိုင်းပေါ် မူတည်သည်။

| နည်းလမ်း | မြင်ရသောအရာ | sine နောက်ဆင့်နှင့် ကိုက်သလား |
|----------|--------------|--------------------------------|
| စကလာ တစ်ခု → Linear | `x_t` သာ | အားနည်း (phase/history မရှိ) |
| Flatten window → MLP | ဂဏန်း ၂၀ အိတ်လို | လုပ်နိုင်၊ သို့သော် အချိန်အစဉ် မပေါ် |
| **RNN ဖြင့် window** | ၂၀ ဆင့် + hidden state | sequence အတွက် သဘာဝကျ |

**Vanilla RNN** ကို ရည်ရွယ်ချက်ရှိရှိ သုံးသည် — အစိတ်အပိုင်း နည်း၊ `src/model.py` ဖတ်ရလွယ်။

---

## ၂။ ဒေတာ: sine CSV + sliding windows

ဖိုင်: `dataset/sine/sine_wave.csv` (`make data` / `make train` က ထုတ်သည်)။

```text
index,value
0,0.0
1,0.09983341664
2,0.19866933079
...
```

နမူနာ ၅၀၀ — `sin(i * 0.1)`။

### Sliding window

`src/dataset.py` → `make_windows`:

```text
series:  v0  v1  v2  ...  v19  v20  v21  ...
          └────── window ──────┘   ▲
                                   │
                              target (နောက်တန်ဖိုး)
```

- Input `x[i] = series[i : i+20]` → `(20,)` ပြီး `(20, 1)` သို့ ချဲ့
- Target `y[i] = series[i+20]` → `(1,)`
- ဥပမာအရေအတွက် = `500 - 20 = 480`
- ခွဲခြား: **80% train / 20% test** (ဆက်တိုက်)

Loader ပုံသဏ္ဍာန်:

```text
x: (batch, 20, 1)
y: (batch, 1)
```

`nn.RNN` ၏ `batch_first=True` နှင့် ကိုက်ညီသည်။

---

## ၃။ Hidden state ဆိုတာ ဘာလဲ?

အချိန်ဆင့် `t` တိုင်းတွင် vanilla RNN က အကြမ်းအားဖြင့်:

```text
h_t = tanh( W_ih · x_t + W_hh · h_{t-1} + b )
```

| သင်္ကေတ | အဓိပ္ပာယ် |
|---------|-----------|
| `x_t` | ဆင့် `t` တွင် input (ဤတွင် ဂဏန်း ၁ ခု) |
| `h_{t-1}` | အရင်ဆင့်မှ မှတ်ဉာဏ် |
| `h_t` | အပ်ဒိတ်လုပ်ပြီး မှတ်ဉာဏ် |
| `W_ih`, `W_hh` | သင်ယူနိုင်သော ကိုယ်အလေးချိန်များ |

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
x_19 → RNN cell → h_20 → out_19   ← ဤ နောက်ဆုံး output ကို သုံးသည်
```

Recurrence သည် **hidden → နောက်ဆင့်** ကွင်းဖြစ်သည်။ အချိန်အလိုက် ဖြန့်ကြည့်လျှင် **တူညီသော weight** များသုံးသော ကွင်းဆက် ဖြစ်သည်။

---

## ၄။ ဤ repo ၏ architecture

`src/model.py` ထဲရှိ `SimpleRNN` (`src/config.py` မူရင်းများ):

```text
x  [B, 20, 1]
 │
 ▼  nn.RNN(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
out [B, 20, 32]    h_n [1, B, 32]
 │
 ▼  out[:, -1, :]     # နောက်ဆုံး timestep သာ
last [B, 32]
 │
 ▼  Linear(32 → 1)
y_hat [B, 1]
```

![Architecture](assets/02-architecture.png)

### Parameter အရေအတွက် (≈ 1,153)

| အပိုင်း | တွက်ချက်မှု | အရေအတွက် |
|---------|------------|--------:|
| RNN input→hidden | `1×32` weights + `32` bias | 64 |
| RNN hidden→hidden | `32×32` weights + `32` bias | 1,056 |
| Linear head | `32×1` weights + `1` bias | 33 |
| **စုစုပေါင်း** | | **1,153** |

PyTorch `nn.RNN` သည် linear map နှစ်ခု + bias ကို cell ထဲ ထည့်ထားသည်။ ကျွန်ုပ်တို့က နောက်ဆုံး `fc` head သာ ထပ်ထည့်သည်။

### ဘာကြောင့် နောက်ဆုံး timestep လဲ?

**နောက်ဆင့် ခန့်မှန်း** အတွက် နောက်ဆုံး hidden vector သည် window တစ်ခုလုံးကို “မြင်ပြီး” ဖြစ်သည်။  
အစောပိုင်း `out[:, t, :]` များသည် အလယ်အလတ် အနှစ်ချုပ် — loss အတွက် မသုံး။

---

## ၅။ Forward တစ်ကြိမ် (ပုံသဏ္ဍာန်)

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

ကုဒ်လမ်း (`src/model.py`):

```text
out, h_n = self.rnn(x, h)
last = out[:, -1, :]
prediction = self.fc(last)
return prediction, h_n
```

---

## ၆။ သင်ကြားမှု လည်ပတ်မှု

`src/train.py` — 3-neuron ပရောဂျက်နှင့် မိသားစုတူ၊ သို့သော် window များကို **mini-batch** လုပ်သည်။

```text
for each epoch:
  for each batch (x, y):
    pred, _ = model(x)
    loss = MSE(pred, y)
    loss.backward()
    optimizer.step()   # Adam, lr=0.01
```

| Hyperparameter | မူရင်း | နေရာ |
|----------------|------:|------|
| `EPOCHS` | 100 | `config.py` |
| `BATCH_SIZE` | 32 | `config.py` |
| `LR` | 0.01 | `config.py` |
| `SEQ_LEN` | 20 | `config.py` |
| `HIDDEN_SIZE` | 32 | `config.py` |
| Loss | MSE | နောက်ဆင့် regression |
| Optimizer | Adam | |

သင်ပြီးနောက်:

| ထွက်ရှိမှု | အဓိပ္ပာယ် |
|-----------|-----------|
| `output/model.pt` | weights + `hidden_size` / `num_layers` / `seq_len` |
| `output/train.log` | console နှင့် တူညီသော log |
| `output/prediction.png` | test အမှန် vs ခန့်မှန်း (တစ်ဆင့်) |

Checkpoint သော့များ (`src/predict.py` ထဲ `RnnCheckpoint`):

```text
model, hidden_size, num_layers, seq_len
```

---

## ၇။ အကဲဖြတ်ခြင်း (တစ်ဆင့်)

`src/evaluate.py` သည် test window များကို **ခန့်မှန်း ပြန်မထည့်ဘဲ** ပြေးသည်:

```text
for each test window:
  pred = model(window)          # နောက်တန်ဖိုး တစ်ခု
  အမှန် series[t+20] နှင့် နှိုင်း
```

ဤသည် **teacher-forced / one-step** တိကျမှု (MSE) ဖြစ်သည်။  
input window တိုင်းသည် အမှန်ဒေတာဖြစ်သောကြောင့် ရှည်လျား rollout ထက် လွယ်သည်။

---

## ၈။ Predict: autoregressive ခန့်မှန်း

`src/predict.py` သည် CSV ၏ **နောက်ဆုံး ၂၀ မှတ်** မှ စပြီး ကွင်းလုပ်သည်:

```text
window = series[-20:]
for step in 1 .. STEPS:
  y_hat = model(window)           # → float တစ်ခု
  forecast ထဲ ထည့်
  window = window[1:] + [y_hat]   # ရှေးအကျဆုံး ဖယ်၊ ခန့်မှန်း ထည့်
```

![Autoregressive forecast](assets/03-forecast.png)

ဤသည် **autoregressive** ဖြစ်သည် — အဆင့်များစွာတွင် အမှား စုပုံနိုင်သည်။  
တစ်ဆင့် test MSE ကောင်းနေသော်လည်း ရှည် forecast သည် တဖြည်းဖြည်း ရွေ့နိုင်သည် — သေးငယ်သော vanilla RNN အတွက် မျှော်လင့်ရသည်။

`output/forecast.png` ရေးသည်။

```bash
make predict
make predict STEPS=200
```

---

## ၉။ ဝေါဟာရ မြေပုံ (ဤ project)

| ဝေါဟာရ | ဤ repo တွင် |
|---------|-------------|
| **Sequence** | အစဉ်လိုက် sine နမူနာများ |
| **Window / seq_len** | ဥပမာတစ်ခုအဖြစ် ပေးသော အရင်တန်ဖိုး ၂၀ |
| **Hidden state `h`** | RNN မှတ်ဉာဏ် vector (အရွယ် ၃၂) |
| **Timestep** | window အတွင်း နေရာတစ်ခု |
| **Recurrence** | တူညီသော RNN cell ကို အချိန်အလိုက် ပြန်သုံးခြင်း |
| **One-step prediction** | အမှန် window မှ `t+1` ခန့်မှန်း |
| **Autoregressive** | ခန့်မှန်းပြီး ပြန်ထည့်ခြင်း |
| **Parameter** | RNN weights/biases + linear head (~1,153) |
| **Hyperparameter** | `SEQ_LEN`, `HIDDEN_SIZE`, `LR`, `EPOCHS`, … |
| **MSE** | နောက်တန်ဖိုးအတွက် mean squared error |
| **Epoch** | train window အားလုံး တစ်ကျော့ |
| **Batch** | တစ်ကြိမ်တည်း အပ်ဒိတ်လုပ်သော window အုပ်စု |

---

## ၁၀။ Vanilla RNN vs LSTM / GRU / Transformer

| Model | မှတ်ဉာဏ် အတွေး | ပုံမှန် သုံးစွဲမှု |
|-------|----------------|-------------------|
| **Vanilla RNN** (ဤ repo) | `h` တစ်ခု၊ tanh | sequence တို၊ သင်ကြားရေး |
| **LSTM / GRU** | gated memory | sequence ပိုရှည်၊ ဟောင်း NLP |
| **Transformer** | နေရာအားလုံး attention | ခေတ်သစ် NLP / LLM |

Vanilla RNN သည် ကြာရှည် မှီခိုမှုတွင် **vanishing gradient** ဖြစ်နိုင်သည်။  
ကျွန်ုပ်တို့၏ window သည် အရှည် ၂၀ သာရှိပြီး အချက်ပြမှုမှာ ချောမွေ့ sine ဖြစ်သောကြောင့် plain RNN လုံလောက်သည်။

---

## ၁၁။ စိတ်ထဲ ပုံဖော်ရန်

sine wave ကို **ဘယ်မှညာ** ဖတ်ပြီး sticky note (`h`) တစ်ရွက် ကိုင်ထားသည်ဟု မြင်ပါ:

1. `x_0` မြင် → note ပေါ် အနှစ်ချုပ် ရေး  
2. `x_1` မြင် → အဟောင်း note + တန်ဖိုးအသစ်ဖြင့် ပြန်ရေး  
3. … `x_19` အထိ  
4. နောက်ဆုံး note ဖတ် → လှိုင်းပေါ် နောက်အမြင့်ကို ခန့်မှန်း  

သင်ကြားခြင်းသည် “note ကို ဘယ်လို ပြန်ရေးမလဲ” စည်းမျဉ်းများ (weights) ကို ညှိပြီး ခန့်မှန်းကို အမှန် နောက်နမူနာနှင့် ကိုက်အောင် လုပ်ခြင်း ဖြစ်သည်။

---

## ၁၂။ ဖိုင် မြေပုံ

| လမ်းကြောင်း | အခန်းကဏ္ဍ |
|-------------|-----------|
| `src/config.py` | လမ်းကြောင်းများ၊ `SEQ_LEN`၊ အရွယ်၊ device |
| `src/dataset.py` | CSV → windows → DataLoaders |
| `src/model.py` | `SimpleRNN` |
| `src/train.py` | train + checkpoint |
| `src/evaluate.py` | test MSE + `prediction.png` |
| `src/predict.py` | အဆင့်များစွာ ခန့်မှန်း |
| `src/logger.py` | console + `train.log` |
| `src/main.py` | `train` / `predict` CLI |
| `dataset/sine/sine_wave.csv` | synthetic series |
| `output/` | `model.pt`, logs, plots |

---

## ၁၃။ အမိန့်များ

```bash
make train                 # data (လိုလျှင်) + train
make predict STEPS=100     # forecast
make clean                 # output/ ဖျက်
```

---

[English](../en/EXPLAIN.md) · [中文版](../cn/EXPLAIN.md)
