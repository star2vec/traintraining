# Time series

Rows ordered in time. Two kinds of tasks:
- **A. one answer per sequence**: classify a recording (skeleton moves, phone accelerometer, a machine's sensors). Each sequence becomes one row of statistics, then a normal tabular model.
- **B. predict future values**: forecasting. Each moment becomes one row of past values (lags), then a normal tabular model.

Names used below:
- `frames`: one row per frame, with `id` (which sequence), `t` (time or frame number), signal columns, and the label (tasks A)
- `series`: one row per moment, with `t` and `value` (task B)
- `evaluate(model, X, y, kf, metric)` from `validation.md`; `GroupedKF` from `tabular.md`; `fit` from `deep-learning.md`

## Pipeline

| step | A. one answer per sequence | B. forecasting |
|---|---|---|
| 1. LOAD | sort by `id`, `t`; look at lengths and a few plots | sort by `t` |
| 2. GAPS | `interpolate` inside each sequence | `ffill` (past only) |
| 3. FEATURES | statistics per sequence → one row per `id` | lags and rolling means → one row per moment |
| 4. MODEL | HistGradientBoosting; GRU if not enough | HistGradientBoosting, beat "same as last value" |
| 5. VALIDATE | k-fold over sequences (by person if known) | train on past, validate on what follows |

-----

## STEP 1: load and look

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

frames = frames.sort_values(['id', 't']).reset_index(drop=True)
signal_cols = [c for c in frames.columns if c not in ['id', 't', 'label']]

lengths = frames.groupby('id').size()
print(lengths.describe())                                   # very different lengths = length is a feature

labels = frames.groupby('id')['label'].first()
print(labels.value_counts())

for cls in labels.unique():                                 # 2 sequences per class, one signal
    for sid in labels[labels == cls].index[:2]:
        part = frames[frames['id'] == sid]
        plt.plot(part['t'].values, part[signal_cols[0]].values, label=f'class {cls}')
plt.legend()
plt.show()
```

Dates as text (`"2024-03-01 14:30"`): convert first, then sorting, differences and date parts work.
```python
series['t'] = pd.to_datetime(series['t'])                          # add format='%d/%m/%Y %H:%M' if the guess fails
series['hour'] = series['t'].dt.hour                                # also .dt.dayofweek (0 = Monday), .dt.month
gap = series['t'].diff().dt.total_seconds()                     # seconds between rows
```
Numbers as time (seconds, frame number): nothing to convert.

-----

## STEP 2: gaps

```python
parts = []                                                  # A: fill each sequence on its own
for sid, part in frames.groupby('id'):
    part = part.copy()
    for col in signal_cols:
        part[col] = part[col].interpolate().ffill().bfill()
    parts.append(part)
frames = pd.concat(parts, ignore_index=True)

series['value'] = series['value'].ffill()                                                                       # B
```
- `ffill`: copy the last known value forward. Uses only the past.
- `interpolate`: draw a straight line between the known values before and after the gap. Uses the next value, so it is fine for a finished recording (A) but leaks the future when forecasting (B).
- `bfill` after them: fills a gap at the very start, which has no value before it.
- Irregular times in B (readings at random moments): put them on a regular grid first, one row per hour with the mean of the readings inside it:
  `series = series.set_index('t').resample('1h').mean().reset_index()` (`'1min'`, `'1D'` also work; `.sum()` for counts)

-----

## STEP 3A: one row per sequence

The statistics of every signal over the whole sequence, and of its changes from frame to frame (speed).
```python
def seq_features(arr):                                      # arr: (frames, signals) for one sequence
    feats = [len(arr)]
    speed = np.diff(arr, axis=0)                            # change from one frame to the next
    if len(speed) == 0:
        speed = np.zeros((1, arr.shape[1]))
    for j in range(arr.shape[1]):
        col = arr[:, j]
        feats += [col.mean(), col.std(), col.min(), col.max(), col.max() - col.min(),
                  col[-1] - col[0]]                         # where it ends compared to where it starts
        sp = speed[:, j]
        feats += [np.abs(sp).mean(), np.abs(sp).max()]
    return feats

ids = []
rows = []
for sid, part in frames.groupby('id'):
    ids.append(sid)
    rows.append(seq_features(part[signal_cols].values))
X = pd.DataFrame(rows, index=ids)
y = frames.groupby('id')['label'].first().loc[ids]
```

Extra columns before calling `seq_features`, when they make sense:
- **relative position** (skeletons): subtract a reference point, so the features describe the pose and not where the person stands.
  ```python
  for k in range(1, 26):
      for axis in ['X', 'Y', 'Z']:
          frames[f'R{k}{axis}'] = frames[f'J{k}{axis}'] - frames[f'J1{axis}']     # J1 = spine base
  ```
- **distance between two points**: `np.sqrt((xa - xb) ** 2 + (ya - yb) ** 2 + (za - zb) ** 2)`, for example hand to head.
- **total strength** (accelerometer): `np.sqrt(x ** 2 + y ** 2 + z ** 2)`, the same however the phone is held.
- **an angle**: `np.arctan2(dz, dx)` of the line between two points, for example the shoulders seen from above: tells the direction the body faces.

Long recordings with one label for each moment: cut them into windows, one row per window.
```python
def windows(arr, size, step):                               # arr: (frames, signals)
    out = []
    for start in range(0, len(arr) - size + 1, step):
        out.append(arr[start:start + size])
    return out                                              # label of a window: the most common label inside it
```

-----

## STEP 3B: lags for forecasting

The model gets one row per moment: the value at that moment is the target, the columns are what was already known before it.

`shift(k)` moves a column down k rows, so each row sees the value from k steps earlier:

| t | value | shift(1) | shift(2) |
|---|---|---|---|
| 0 | 10 | NaN | NaN |
| 1 | 12 | 10 | NaN |
| 2 | 15 | 12 | 10 |
| 3 | 11 | 15 | 12 |

Why everything starts at `shift(H)`: the data ends at the last known moment, and the task asks for the next `H` moments. For the last of them, the newest known value is `H` steps back. So every row, in training too, is built only from values at least `H` steps old. The model learns "what comes `H` steps after what I know", and then predicts all `H` future rows at once, because their columns are already filled.
```python
def lag_features(series, H, lags=(0, 1, 2, 24), windows=(3, 24)):
    out = pd.DataFrame(index=series.index)
    past = series['value'].shift(H)               # value from H steps before each row
    for k in lags:
        out[f'lag_{k}'] = past.shift(k)           # value from H + k steps before
    for w in windows:
        out[f'mean_{w}'] = past.rolling(w).mean() # average of the w values ending H steps before
    out['hour'] = series['t'].dt.hour             # the calendar of the row's own moment is known in advance
    out['dayofweek'] = series['t'].dt.dayofweek
    return out
```
- Hourly data, `H = 24`: `lag_0` = same hour yesterday, `lag_24` = same hour two days ago, `mean_24` = the average of the last known day.
- The first rows have empty columns (no history yet): drop them before training.
- Many series: call it inside `for sid, part in series.groupby('series_id')`, so one series never uses another one's values.

-----

## STEP 4: model

```python
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)    # A
model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05)     # B
```
Baselines to beat: the most common class (A); "same as the last known value" (B), that is the column `lag_0`.

### GRU on the raw sequence (A, when the statistics are not enough)
Every sequence is cut or stretched to `T` frames by picking evenly spaced frames, then the GRU reads them in order.
```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

T = 64

def fixed_length(arr, T):
    idx = [i * len(arr) // T for i in range(T)]             # evenly spaced frame numbers
    return arr[idx]

seqs = np.array([fixed_length(part[signal_cols].values, T) for sid, part in frames.groupby('id')])
mean = seqs.mean(axis=(0, 1))                               # one mean and spread per signal
std = seqs.std(axis=(0, 1)) + 1e-6
seqs = (seqs - mean) / std
codes = {c: i for i, c in enumerate(sorted(labels.unique()))}
y_idx = np.array([codes[c] for c in labels.loc[[sid for sid, part in frames.groupby('id')]]])

class GRUClassifier(nn.Module):
    def __init__(self, n_signals, n_classes, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_signals, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):                                   # x: (batch, T, signals)
        out, last = self.gru(x)                             # last: (1, batch, hidden), state after the last frame
        return self.head(last[0])

def loss_fn(model, batch):
    xb, yb = batch
    return nn.functional.cross_entropy(model(xb.to(DEVICE)), yb.to(DEVICE))

def score_fn(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb.to(DEVICE)).argmax(dim=1).cpu()
            correct += (pred == yb).sum().item()
            total += len(yb)
    return correct / total

def loader(rows, shuffle):
    data = TensorDataset(torch.tensor(seqs[rows], dtype=torch.float32), torch.tensor(y_idx[rows]))
    return DataLoader(data, batch_size=64, shuffle=shuffle)
```
Training on one fold (`fit_rows`, `val_rows` from `kf.split`):
```python
model = fit(GRUClassifier(len(signal_cols), len(codes)), loader(fit_rows, True), loader(val_rows, False),
            loss_fn, score_fn, epochs=30)
```
Test sequences: the same `fixed_length`, scaled with the same `mean` and `std`.

-----

## Validation

A, one row per sequence: plain k-fold over the rows, they are already separate sequences.
```python
from sklearn.model_selection import StratifiedKFold

def accuracy(pred, truth):
    return np.mean(np.array(pred) == np.array(truth))

evaluate(model, X, y, StratifiedKFold(5, shuffle=True, random_state=0), accuracy)
```
- A person or recording column that differs between train and test: `GroupedKF(5, groups)`, so one person is never on both sides.
- Windows (3A): always group by recording; overlapping windows on both sides give a fake perfect score.

B, forecasting: train on the past, validate on what follows. `TimeSeriesSplit` does that with the same `evaluate`.
```python
from sklearn.model_selection import TimeSeriesSplit

def mae(pred, truth):
    return np.mean(np.abs(np.array(pred) - np.array(truth)))

evaluate(model, X, y, TimeSeriesSplit(n_splits=5), mae)
```

-----

## Traps

- Unsorted frames: `diff`, `shift` and `rolling` then mix unrelated moments. Sort by `id`, `t` first.
- `diff` or `shift` over the whole table: the first frame of a sequence uses the last frame of the previous one. Do it per sequence (`groupby`).
- Shuffled folds when forecasting: the future ends up in training.
- `rolling` without the shift: the row's own target is inside its feature.
- `interpolate` or `bfill` when forecasting: they use the future.
- Removing what the label depends on: relative positions erase where the person stands and which way the body faces. Good for the action, bad if the label is the camera or the direction.
- Mean and spread for scaling computed on test data, or on all folds at once for the GRU.

-----

## Full templates

### Template 1: one label per sequence (skeleton, sensors)
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
ID = 'IDSample'
TIME = 'FrameNumber'
LABEL = 'Action'
signal_cols = [c for c in train.columns if c not in [ID, TIME, 'Action', 'Camera']]

def prepare(frames):
    frames = frames.sort_values([ID, TIME])
    parts = []
    for sid, part in frames.groupby(ID):                  # one sequence at a time
        part = part.copy()
        for col in signal_cols:
            part[col] = part[col].interpolate()           # gaps in the middle: straight line between neighbours
            part[col] = part[col].ffill()                 # gaps at the end: last known value
            part[col] = part[col].bfill()                 # gaps at the start: first known value
        parts.append(part)
    return pd.concat(parts, ignore_index=True)

def table(frames):
    ids = []
    rows = []
    for sid, part in frames.groupby(ID):
        ids.append(sid)
        rows.append(seq_features(part[signal_cols].values))      # STEP 3A
    return pd.DataFrame(rows, index=ids)

train = prepare(train)
test = prepare(test)
X = table(train)
y = train.groupby(ID)[LABEL].first().loc[X.index]
X_test = table(test)

model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)
evaluate(model, X, y, StratifiedKFold(5, shuffle=True, random_state=0), accuracy)

model.fit(X, y)
sub = pd.DataFrame({ID: X_test.index, LABEL: model.predict(X_test)})
```

### Template 2: forecast the next H steps
```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

H = 24
series['t'] = pd.to_datetime(series['t'])
series = series.sort_values('t').reset_index(drop=True)
series['value'] = series['value'].ffill()

future = pd.DataFrame({'t': pd.date_range(series['t'].iloc[-1], periods=H + 1, freq='1h')[1:]})   # freq = the data's step
full = pd.concat([series[['t', 'value']], future], ignore_index=True)   # future rows: value empty
features = lag_features(full, H)                                    # STEP 3B: one row of columns per row of full

known = full['value'].notna() & features.notna().all(axis=1)        # real value and full history
X = features[known]
y = full['value'][known]
X_future = features.iloc[len(series):]                              # the H empty rows at the bottom

model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05)
evaluate(model, X, y, TimeSeriesSplit(n_splits=5), mae)
print('same as last value:', mae(X['lag_0'], y))                   # baseline

model.fit(X, y)
sub = pd.DataFrame({'t': future['t'], 'value': model.predict(X_future)})
```
