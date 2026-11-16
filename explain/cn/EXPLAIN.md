# Simple RNN — 完整逐步说明

本文按本仓库的真实流程讲解：文本 → 字符 id → 滑动窗口 → **NumPy CharRNN**（手写前向 + BPTT）→ 下一字符 → 自回归生成。

这是一个**从零实现的小型序列模型**。不用 PyTorch。它**不是** LSTM、GRU，也不是 Transformer。

[English](../en/EXPLAIN.md) · [မြန်မာမူ](../mm/EXPLAIN.md)

---

## 0. 总览

![总览](assets/00-big-picture.png)

| 部分 | 作用 |
|------|------|
| **文本** | `dataset/text/sample.txt` 当作字符流 |
| **词表** | 唯一字符 → 整数 id |
| **窗口** | 最近 `SEQ_LEN=20` 个字符 id |
| **嵌入** | 查表 `embedding_weights[id]` → 向量 |
| **RNN** | 每步用 `tanh` 更新 `hidden_state` |
| **输出头** | 最终 `hidden_state` → 词表上的 logits |
| **训练** | Softmax 交叉熵 + **手写 BPTT** + NumPy Adam |
| **预测** | 贪心取下一字符，再塞回窗口 |

```text
dataset/text/sample.txt
        │
        ▼  字符词表 + 窗口  (src/dataset.py)
  x: [B, 20] ids    y: [B] next-id
        │
        ▼  CharRNN  (src/model.py)  — 仅 NumPy
  embedding_weights[character_ids] → hidden_t = tanh(...) → logits = hidden @ hidden_to_output_weights + output_bias
        │
        ▼  训练  (src/train.py)
  CE + BPTT + Adam → output/model.npz
        │
        ▼  预测  (src/predict.py)
  种子 → 展开 N 个字符 → forecast.txt
```

**直觉：** MLP 看到的是一个固定向量。RNN 看到的是**序列**，每读一个字符就改写一张便利贴（`h`），因此**顺序很重要**。

**为什么不用 PyTorch？** 为了让每一步都看得见：嵌入表、RNN 公式、softmax CE、BPTT、Adam —— 全是纯 NumPy。

---

## 1. 为什么这里用 RNN？

文本是**序列**：下一个字符取决于近期历史（`"th"` 后面经常是 `"e"`）。

| 做法 | 看到什么 | 适合下一字符吗？ |
|------|----------|------------------|
| 字符袋 → MLP | 无序 id | 弱 |
| 展平窗口 → MLP | 20 个 id 当一袋 | 能用，但没有共享时间步 |
| **RNN 扫过窗口** | 20 步 + 隐藏状态 | 对序列更自然 |

我们刻意使用**原生 tanh RNN**：矩阵少，`src/model.py` 里的 BPTT 好读。

---

## 2. 数据：文本 → id → 窗口

文件：`dataset/text/sample.txt`（UTF-8 纯文本）。

1. 词表 = 排序后的唯一字符 → `stoi` / `itos`
2. 整文件编码成一维 id 数组
3. 滑动窗口：

```text
ids:  c0  c1  c2  ...  c19  c20  c21  ...
       └────── 窗口 ──────┘   ▲
                              │
                         目标（下一字符 id）
```

- 输入 `x[i] = ids[i : i+20]` → `(20,)`
- 目标 `y[i] = ids[i+20]` → 标量 id
- 划分：**80% 训练 / 20% 测试**
- 批次：NumPy `BatchIter`（没有 `DataLoader`）

---

## 3. 什么是隐藏状态？

每个时间步 `t`：

```text
hidden_t = tanh( embedding_at_t @ input_to_hidden_weights + hidden_{t-1} @ hidden_to_hidden_weights + hidden_bias )
```

| 符号 | 含义 |
|------|------|
| `embedding_at_timestep` | 第 `t` 步字符的嵌入（`embedding_weights[id]`） |
| `hidden_state`（上一步） | 上一步的记忆 |
| `hidden_state`（当前） | 更新后的记忆 |
| `input_to_hidden_weights`, `hidden_to_hidden_weights` | 可学习矩阵 |
| `hidden_bias` | tanh 内部的偏置 |

![隐藏状态展开](assets/01-hidden-state.png)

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
id_19 → embedding_weights → emb_19 → RNN cell → hidden_20  ← 用来算 logits
```

每一步**复用同一组权重**（这就是循环）。

---

## 4. 本仓库的结构

`src/model.py` 中的 `CharRNN`：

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

![结构](assets/02-architecture.png)

默认（`src/config.py`）：`SEQ_LEN=20`，`EMBED_SIZE=32`，`HIDDEN_SIZE=64`。

### 参数（V≈44 时约 1 万）

| 模块 | 形状 |
|------|------|
| `embedding_weights` | `[V, 32]` |
| `input_to_hidden_weights` | `[32, 64]` |
| `hidden_to_hidden_weights` | `[64, 64]` |
| `hidden_bias` | `[64]` |
| `hidden_to_output_weights` | `[64, V]` |
| `output_bias` | `[V]` |

### 为什么损失只看最后时间步？

和“下一个 token”训练一样：读完整窗后只预测**一个**下一字符。BPTT 仍会穿过全部 20 步，让前面的字符也能起作用。

---

## 5. 损失与准确率

对 logits 与真实下一 id 做 softmax 交叉熵（`model.loss_and_acc`）：

```text
probs = softmax(logits)
loss  = -mean(log probs[row, target])
acc   = mean(argmax(probs) == target)
```

反传用的 `logit_gradients`：`probs - one_hot(target)`（按 batch 平均）。

---

## 6. 手写 BPTT（关键部分）

若用 PyTorch 会写 `loss.backward()`。这里由 `model.backward(cache, logit_gradients)` 手算：

1. 由 `logit_gradients` 得到 `hidden_to_output_weights`、`output_bias` 的梯度
2. `hidden_state_gradients` 进入最后隐藏状态
3. 对 `timestep = T-1 … 0`：
   - 过 `tanh`：`pre_activation_gradients = hidden_state_gradients * (1 - hidden²)`
   - 进入 `input_to_hidden_weights`、`hidden_to_hidden_weights`、`hidden_bias`、嵌入行
   - `hidden_state_gradients ←` 上一步
4. NumPy Adam（`src/optim.py`）更新六组参数

这个**沿时间回传**的循环就是 BPTT（Backpropagation Through Time）。

---

## 7. 训练循环

`src/train.py`：

```text
for each epoch:
  for each batch (x, y):
    logits, cache = model.forward(x)
    loss, acc, logit_gradients = model.loss_and_acc(logits, y)
    grads = model.backward(cache, logit_gradients)
    optimizer.step(model, grads)   # NumPy Adam
```

写出 `output/model.npz`（权重 + `chars` 词表）和 `output/train.log`。

```bash
make train
```

---

## 8. 预测：自回归字符

`src/predict.py`：

```text
window = 最后 20 个字符（或 --seed）
for step in 1 .. STEPS:
  next_id = argmax(model(window))
  追加字符
  window = window[1:] + [next_id]
```

![自回归生成](assets/03-forecast.png)

写出 `output/forecast.txt`。

```bash
make predict STEPS=200
make predict STEPS=200 SEED="To be or not to be"
```

长生成时误差会累积——对小原生 RNN 来说很正常。

---

## 9. 词汇表（本项目）

| 术语 | 在本仓库中 |
|------|------------|
| **字符 / token** | 文本里的一个 Unicode 字符 |
| **词表（Vocab）** | 唯一字符 ↔ 整数 id |
| **嵌入（Embedding）** | 表 `embedding_weights` 的一行 |
| **隐藏状态** | `hidden_state` — RNN 记忆向量（长度 64） |
| **BPTT** | 穿过 20 步窗口的反向传播 |
| **自回归** | 把预测字符再喂回去 |
| **参数** | `embedding_weights`, `input_to_hidden_weights`, `hidden_to_hidden_weights`, `hidden_bias`, `hidden_to_output_weights`, `output_bias` |
| **检查点** | `output/model.npz` |

---

## 10. NumPy vs PyTorch（同一思路）

| 部分 | 这里（NumPy） | 常见 PyTorch |
|------|---------------|--------------|
| 嵌入 | `embedding_weights[character_ids]` | `nn.Embedding` |
| RNN 一步 | 手写 `tanh(...)` | `nn.RNN` |
| 梯度 | `backward` → `ParameterGradients` | `loss.backward()` |
| 更新 | `src/optim.py` Adam | `torch.optim.Adam` |
| 保存 | `np.savez` → `.npz` | `torch.save` → `.pt` |

---

## 11. 原生 RNN vs LSTM / GRU / Transformer

| 模型 | 记忆方式 | 典型用途 |
|------|----------|----------|
| **原生 RNN**（本仓库） | 单个 `h` + tanh | 短序列、教学 |
| **LSTM / GRU** | 门控记忆 | 更长序列 |
| **Transformer** | 位置间注意力 | 现代 NLP / LLM |

---

## 12. 心智图像

从左到右读文本，手里有一张便利贴（`h`）：

1. 看到字符 → 查嵌入 → 改写便利贴  
2. 重复 20 次  
3. 读便利贴 → 选出最可能的下一字符  
4. 生成时：把该字符接上并滑动窗口  

训练就是在调整“如何改写便利贴”的规则（权重），让猜测贴近真实下一字符。

---

## 13. 文件对照

| 路径 | 作用 |
|------|------|
| `src/config.py` | 路径、尺寸、LR |
| `src/dataset.py` | 文本 → 词表 → 窗口 → batch |
| `src/model.py` | `CharRNN` 前向 + BPTT |
| `src/optim.py` | NumPy Adam |
| `src/train.py` | 训练 → `model.npz` |
| `src/evaluate.py` | 测试 loss / 准确率 |
| `src/predict.py` | 生成字符 |
| `src/main.py` | CLI |
| `dataset/text/sample.txt` | 语料 |
| `output/` | 检查点、日志、预报 |

---

## 14. 命令

```bash
make train
make predict STEPS=100
make predict STEPS=200 SEED="To be or not to be"
make clean
```

---

[English](../en/EXPLAIN.md) · [မြန်မာမူ](../mm/EXPLAIN.md)
