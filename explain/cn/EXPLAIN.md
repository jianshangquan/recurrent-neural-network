# Simple RNN — 完整逐步说明

本文按本仓库的真实流程讲解：正弦 CSV → 滑动窗口 → 原生 `nn.RNN` → 下一步 MSE → 自回归预测。

这是一个**很小的序列模型**。它**不是** LSTM、GRU，也不是 Transformer。

[English](../en/EXPLAIN.md) · [မြန်မာမူ](../mm/EXPLAIN.md)

---

## 0. 总览

![总览](assets/00-big-picture.png)

| 部分 | 作用 |
|------|------|
| **窗口** | 最近 `SEQ_LEN=20` 个值 |
| **RNN** | 逐步读窗口，并维护**隐藏状态** |
| **线性头** | 把最后的隐藏向量映射成一个下一步值 |
| **训练** | 预测值与真实下一步的 MSE |
| **预测** | 把预测再喂回去（自回归展开） |

```text
dataset/sine/sine_wave.csv
        │
        ▼  滑动窗口  (src/dataset.py)
  x: [B, 20, 1]   y: [B, 1]
        │
        ▼  SimpleRNN  (src/model.py)
  nn.RNN → 最后时间步 → Linear(H→1)
        │
        ▼  训练  (src/train.py)
  MSE + Adam → output/model.pt
        │
        ▼  预测  (src/predict.py)
  种子窗口 → 展开 N 步未来 → forecast.png
```

**直觉：** MLP 看到的是一个固定向量。RNN 看到的是**序列**，每一步更新记忆 (`h`)，因此**顺序很重要**。

---

## 1. 为什么这里用 RNN？

正弦波是**时间序列**：下一步取决于近期历史，而不是单个无关数字。

| 做法 | 看到什么 | 适合下一步预测吗？ |
|------|----------|-------------------|
| 单个标量 → Linear | 只有 `x_t` | 弱（没有相位/历史） |
| 展平窗口 → MLP | 20 个数当一袋 | 能用，但没有显式时间顺序 |
| **RNN 扫过窗口** | 20 步 + 隐藏状态 | 对序列更自然 |

我们刻意使用**原生 RNN**：零件少，`src/model.py` 好读。

---

## 2. 数据：正弦 CSV + 滑动窗口

文件：`dataset/sine/sine_wave.csv`（由 `make data` / `make train` 生成）。

```text
index,value
0,0.0
1,0.09983341664
2,0.19866933079
...
```

500 个样本：`sin(i * 0.1)`。

### 滑动窗口

`src/dataset.py` → `make_windows`：

```text
series:  v0  v1  v2  ...  v19  v20  v21  ...
          └────── 窗口 ──────┘   ▲
                                 │
                            目标（下一个值）
```

- 输入 `x[i] = series[i : i+20]` → `(20,)`，再扩成 `(20, 1)`
- 目标 `y[i] = series[i+20]` → `(1,)`
- 样本数 = `500 - 20 = 480`
- 划分：**80% 训练 / 20% 测试**（连续切分）

DataLoader 中的形状：

```text
x: (batch, 20, 1)
y: (batch, 1)
```

`nn.RNN` 的 `batch_first=True` 与此一致。

---

## 3. 什么是隐藏状态？

每个时间步 `t`，原生 RNN 大致做：

```text
h_t = tanh( W_ih · x_t + W_hh · h_{t-1} + b )
```

| 符号 | 含义 |
|------|------|
| `x_t` | 第 `t` 步输入（这里是 1 个数） |
| `h_{t-1}` | 上一步的记忆 |
| `h_t` | 更新后的记忆 |
| `W_ih`, `W_hh` | 可学习权重（输入→隐藏，隐藏→隐藏） |

![隐藏状态展开](assets/01-hidden-state.png)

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
x_19 → RNN cell → h_20 → out_19   ← 我们用这最后输出
```

循环就是 **隐藏状态 → 下一步**。按时间展开后，像一条**共享同一组权重**的深链。

---

## 4. 本仓库的结构

`src/model.py` 中的 `SimpleRNN`（默认见 `src/config.py`）：

```text
x  [B, 20, 1]
 │
 ▼  nn.RNN(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
out [B, 20, 32]    h_n [1, B, 32]
 │
 ▼  out[:, -1, :]     # 只要最后时间步
last [B, 32]
 │
 ▼  Linear(32 → 1)
y_hat [B, 1]
```

![结构](assets/02-architecture.png)

### 参数量（约 1,153）

| 模块 | 计算 | 数量 |
|------|------|-----:|
| RNN 输入→隐藏 | `1×32` 权重 + `32` 偏置 | 64 |
| RNN 隐藏→隐藏 | `32×32` 权重 + `32` 偏置 | 1,056 |
| 线性头 | `32×1` 权重 + `1` 偏置 | 33 |
| **合计** | | **1,153** |

PyTorch 的 `nn.RNN` 把两套线性映射和偏置装在 cell 里。我们只额外加了最终的 `fc` 头。

### 为什么取最后时间步？

对于**下一步预测**，最后的隐藏向量已经“看过”整个窗口。更早的 `out[:, t, :]` 是中间摘要；算损失时我们不用它们。

---

## 5. 一次前向（形状）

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

代码路径（`src/model.py`）：

```text
out, h_n = self.rnn(x, h)
last = out[:, -1, :]
prediction = self.fc(last)
return prediction, h_n
```

---

## 6. 训练循环

`src/train.py` — 思路与 3-neuron 项目同族，但对窗口做**小批量**。

```text
for each epoch:
  for each batch (x, y):
    pred, _ = model(x)
    loss = MSE(pred, y)
    loss.backward()
    optimizer.step()   # Adam, lr=0.01
```

| 超参数 | 默认 | 位置 |
|--------|-----:|------|
| `EPOCHS` | 100 | `config.py` |
| `BATCH_SIZE` | 32 | `config.py` |
| `LR` | 0.01 | `config.py` |
| `SEQ_LEN` | 20 | `config.py` |
| `HIDDEN_SIZE` | 32 | `config.py` |
| 损失 | MSE | 下一步回归 |
| 优化器 | Adam | |

训练后：

| 产物 | 含义 |
|------|------|
| `output/model.pt` | 权重 + `hidden_size` / `num_layers` / `seq_len` |
| `output/train.log` | 控制台镜像日志 |
| `output/prediction.png` | 测试集真实 vs 预测（单步） |

检查点字段（`src/predict.py` 中的 `RnnCheckpoint`）：

```text
model, hidden_size, num_layers, seq_len
```

---

## 7. 评估（单步）

`src/evaluate.py` 在测试窗口上跑，**不**把预测再喂回去：

```text
for each test window:
  pred = model(window)          # 一个下一步
  与真实 series[t+20] 比较
```

这衡量的是**教师强制 / 单步**精度（MSE）。比长程展开容易，因为每个输入窗口仍是真实数据。

---

## 8. 预测：自回归预报

`src/predict.py` 从 CSV **最后 20 个点**开始，然后循环：

```text
window = series[-20:]
for step in 1 .. STEPS:
  y_hat = model(window)           # → 一个浮点数
  把 y_hat 追加到预报
  window = window[1:] + [y_hat]   # 滑动：丢掉最旧，加入预测
```

![自回归预报](assets/03-forecast.png)

这是**自回归**：多步后误差会累积。单步测试 MSE 可以很好，而长预报慢慢漂移——对小原生 RNN 来说很正常。

写出 `output/forecast.png`。

```bash
make predict
make predict STEPS=200
```

---

## 9. 词汇表（本项目）

| 术语 | 在本仓库中 |
|------|------------|
| **序列（Sequence）** | 有序的正弦采样 |
| **窗口 / seq_len** | 作为一例输入的 20 个过去值 |
| **隐藏状态 `h`** | RNN 记忆向量（长度 32） |
| **时间步（Timestep）** | 窗口内的一个位置 |
| **循环（Recurrence）** | 同一 RNN cell 在时间上复用 |
| **单步预测** | 用真实窗口预测 `t+1` |
| **自回归（Autoregressive）** | 预测后再把预测喂回去 |
| **参数（Parameter）** | RNN 权重/偏置 + 线性头（约 1,153） |
| **超参数（Hyperparameter）** | `SEQ_LEN`、`HIDDEN_SIZE`、`LR`、`EPOCHS`… |
| **MSE** | 下一步值的均方误差 |
| **Epoch** | 扫完一遍训练窗口 |
| **Batch** | 一次一起更新的若干窗口 |

---

## 10. 原生 RNN vs LSTM / GRU / Transformer

| 模型 | 记忆方式 | 典型用途 |
|------|----------|----------|
| **原生 RNN**（本仓库） | 单个 `h` + tanh | 短序列、教学 |
| **LSTM / GRU** | 门控记忆 | 更长序列、早期 NLP |
| **Transformer** | 对所有位置做注意力 | 现代 NLP / LLM |

原生 RNN 在长依赖上可能有**梯度消失**。我们的窗口只有 20，信号又是平滑正弦，所以普通 RNN 足够。

---

## 11. 心智图像

想象从左到右读正弦波，手里有一张便利贴（`h`）：

1. 看到 `x_0` → 在便利贴上写摘要  
2. 看到 `x_1` → 用旧便利贴 + 新值改写  
3. … 一直到 `x_19`  
4. 读最终便利贴 → 猜波上的下一个高度  

训练就是在调整“如何改写便利贴”的规则（权重），让猜测贴近真实下一步。

---

## 12. 文件对照

| 路径 | 作用 |
|------|------|
| `src/config.py` | 路径、`SEQ_LEN`、尺寸、设备 |
| `src/dataset.py` | CSV → 窗口 → DataLoader |
| `src/model.py` | `SimpleRNN` |
| `src/train.py` | 训练 + 检查点 |
| `src/evaluate.py` | 测试 MSE + `prediction.png` |
| `src/predict.py` | 多步预报 |
| `src/logger.py` | 控制台 + `train.log` |
| `src/main.py` | `train` / `predict` CLI |
| `dataset/sine/sine_wave.csv` | 合成序列 |
| `output/` | `model.pt`、日志、图 |

---

## 13. 命令

```bash
make train                 # 需要时生成数据 + 训练
make predict STEPS=100     # 预报
make clean                 # 清空 output/
```

---

[English](../en/EXPLAIN.md) · [မြန်မာမူ](../mm/EXPLAIN.md)
