# Simple RNN (PyTorch)

Vanilla recurrent network with **two tasks**:

| Task | Data | Goal | Loss |
|------|------|------|------|
| `sine` | `dataset/sine/sine_wave.csv` | next float value | MSE |
| `text` | `dataset/text/sample.txt` | next character | CrossEntropy |

```text
sine:  window of floats  →  nn.RNN  →  Linear(H→1)       →  next value
text:  window of char ids →  Embed → nn.RNN → Linear(H→V) →  next char
```

You **cannot** feed text into the sine model as-is: numbers are continuous regression; characters are discrete classes (need embedding + vocab + CrossEntropy).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
make train                 # default: sine
make train TASK=text       # character-level text
# or: python3 src/main.py train --task text
```

Writes:

- `output/model_sine.pt` or `output/model_text.pt`
- `output/train_sine.log` / `output/train_text.log`
- `output/prediction_sine.png` (sine only)

## Predict

```bash
make predict TASK=sine STEPS=100
make predict TASK=text STEPS=200
make predict TASK=text STEPS=200 SEED="To be or not to be"
```

- sine → `output/forecast_sine.png`
- text → `output/forecast_text.txt`

## Custom text

Replace or edit `dataset/text/sample.txt` (any UTF-8 plain text), then:

```bash
make clean
make train TASK=text
make predict TASK=text STEPS=300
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
| `src/model.py` | `SimpleRNN` (sine) + `CharRNN` (text) |
| `src/dataset.py` | CSV windows + char vocab / windows |
| `src/train.py` | Train loop per task |
| `src/evaluate.py` | MSE (sine) / accuracy (text) |
| `src/predict.py` | Forecast / generate |
| `src/config.py` | Paths, sizes, `TASK` helpers |
| `dataset/sine/sine_wave.csv` | Numeric series |
| `dataset/text/sample.txt` | Character corpus |
| `output/` | Checkpoints, logs, plots |
