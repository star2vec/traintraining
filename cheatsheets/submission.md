# SUBMISSION

Use this at the start and at the end of every task: what is handed in, in which format, and the checks before sending. The statement decides the exact format, so its submission section is read first. Models and training: the other files.

ICAIC limits (rules and technical appendix of 4 Dec 2026):

| limit | value |
|---|---|
| one evaluation run | 15 minutes, with training, loading and predicting inside |
| upload | 10 MB for the whole folder |
| submissions | 30 per task |
| final choice | 2 per task, the better one counts |
| error, timeout, broken output, NaN | 0 for the task |
| leaderboard | validation data only, frozen in the last hour |
| score | 0 at the baseline, 100 at 90% of the way to the committee's solution (or at the best contestant, if higher) |

10 MB is about 2.5 million float32 parameters. A larger trained model cannot be uploaded, so its training has to run inside the 15 minutes.

## Pipeline

| step | what happens | result |
|---|---|---|
| 1. READ | the submission section of the statement | the type (table below) and the limits |
| 2. BASELINE | the given baseline or a constant answer, sent in the exact format | a first valid score |
| 3. WRITE | the block for the type | the file or folder to upload |
| 4. CHECK | format, values, size, time | nothing that scores 0 |
| 5. CHOOSE | the two final submissions | the task score |

| what is handed in | block |
|---|---|
| a table of answers (csv) | 3.1 |
| arrays or images in a zip | 3.2 |
| code that the grader runs | 3.3 |
| weights of a model | 3.4 |
| a policy, tree or strategy (json) | 3.5 |

## STEP 1: READ

Questions to answer before writing code:
* What is uploaded: answers, code, weights, or several of them?
* If the grader runs the code: which file, which function names and arguments, where the data is, where the output goes.
* The limits: time, size, number of parameters, which pretrained models.
* The metric, which direction is better, how subtasks are combined.
* Is a sample submission, a validator or a local scoring script given? Then it is used before every submission.

## STEP 2: BASELINE

```python
import pandas as pd

sample = pd.read_csv('sample_submission.csv')
print(sample.head())
print(sample.dtypes)

sub = sample.copy()
sub['answer'] = 0                      # or the most common class, or the median
sub.to_csv('submission.csv', index=False)
```

Sent in the first 15 minutes. If it gets a score, the format is right, and every later score has something to be compared with. A baseline given by the organisers is sent unchanged first.

## STEP 3: WRITE

### 3.1: a table of answers

```python
sub = pd.DataFrame({'id': test['id'], 'answer': preds})
sub['answer'] = sub['answer'].astype(int)          # classes and counts: 3, not 3.0

def checkcsv(sub, sample):
  idcol = sample.columns[0]
  if list(sub.columns) != list(sample.columns):
    print('columns differ:', list(sub.columns), list(sample.columns))
  if len(sub) != len(sample):
    print('rows:', len(sub), 'expected:', len(sample))
  if set(sub[idcol]) != set(sample[idcol]):
    print('ids differ')
  if sub[idcol].duplicated().sum() > 0:
    print('repeated ids')
  if sub.isna().sum().sum() > 0:
    print('missing values')
  print(sub.dtypes)
  print(sub[sub.columns[-1]].value_counts().head())

checkcsv(sub, sample)
sub.to_csv('submission.csv', index=False)
```

Several subtasks in one file: one table per subtask, then joined.

```python
parts = []
parts.append(pd.DataFrame({'subtaskID': 1, 'datapointID': [1], 'answer': [count]}))
parts.append(pd.DataFrame({'subtaskID': 2, 'datapointID': test['id'], 'answer': preds}))
sub = pd.concat(parts, ignore_index=True)
```

### 3.2: arrays or images in a zip

```python
import numpy as np
import zipfile

P = np.clip(P, 0, 1).astype(np.float32)            # dtype and range from the statement
print(P.shape, P.dtype, P.min(), P.max(), np.isnan(P).sum())
np.save('predictions.npy', P)

with zipfile.ZipFile('submission.zip', 'w', zipfile.ZIP_DEFLATED) as z:
  z.write('predictions.npy')
print(zipfile.ZipFile('submission.zip').namelist())
```

The names inside the zip are the ones from the statement, with no extra folder around them. namelist shows what the grader will see.

Masks as images:

```python
from PIL import Image

Image.fromarray((mask * 255).astype(np.uint8)).save('masks/0001.png')    # mask: (H, W) of 0 and 1
```

### 3.3: code that the grader runs

One script from the raw data to the output. It has to work in a new terminal with `python solution.py`. A notebook keeps old variables alive, so cells that work there can fail in a clean run.

* Training stops by the clock, not after a fixed number of epochs (template at the end).
* Paths come from the statement or from the folder of the script, never from the own machine.
* No downloads and no installs.
* Loading a pretrained model counts in the time: it is timed once.
* Functions asked by the statement keep their exact names and arguments.
* Seeds are fixed, so the run that was validated is the run that is graded.

Timing on a small part first, then the estimate for everything:

```python
import time

start = time.time()
run(train[:200])                                    # the slow step on 200 rows
peritem = (time.time() - start) / 200
print('estimated minutes:', round(peritem * len(train) / 60, 1))
```

A statement that asks for functions (for example `adapt` and `predict`): the last cell calls them the way the grader would, on the public data, and the result goes through the given scoring script.

### 3.4: weights of a model

```python
import os
import torch

n = 0
for p in model.parameters():
  n += p.numel()
print(n, 'parameters,', round(n * 4 / 1e6, 2), 'MB as float32')

torch.save(model.state_dict(), 'model.pt')
print(round(os.path.getsize('model.pt') / 1e6, 2), 'MB on disk')
```

Check that the file gives the same predictions in a new model:

```python
model2 = Net()                                      # the same class, built again
model2.load_state_dict(torch.load('model.pt', map_location='cpu'))
model.cpu().eval()
model2.eval()
with torch.no_grad():
  print((model(xb) - model2(xb)).abs().max().item())      # 0.0
```

* Too large: fewer or narrower layers first; `model.half()` before saving halves the file.
* Plain arrays instead of a torch file: `np.savez('policy.npz', w1=w1, b1=b1)`, with the names, shapes and dtype from the statement.
* A model that must run without its class code: `torch.jit.script(model).save('model.pt')`.
* A parameter limit: the count above is printed before training, not after.

### 3.5: a policy, tree or strategy

```python
import json

with open('strategy.json', 'w') as f:
  json.dump({'nodes': nodes}, f)

with open('strategy.json') as f:
  back = json.load(f)
print(len(back['nodes']), back['nodes'][0])
```

numpy numbers cannot be written to json: `int(x)`, `float(x)`, `arr.tolist()`. Limits on the number of nodes or steps are counted before saving.

## STEP 4: CHECK

```python
def foldersize(path):
  total = 0
  for root, dirs, files in os.walk(path):
    if '.git' in root:
      continue
    for name in files:
      total += os.path.getsize(os.path.join(root, name))
  return total / 1e6

print(round(foldersize('.'), 2), 'MB')              # under 10
```

The largest files, when the folder is too big:

```python
sizes = []
for root, dirs, files in os.walk('.'):
  for name in files:
    p = os.path.join(root, name)
    sizes.append((os.path.getsize(p), p))
sizes.sort(reverse=True)
for s, p in sizes[:5]:
  print(round(s / 1e6, 2), p)
```

Before every submission:
* The run starts clean and its time was measured.
* The output has the right names, shapes and ids, no NaN, values in range.
* The predicted shares look like the training shares (`value_counts`).
* The folder is under the size limit.
* One line on paper: number, what changed, local validation score, leaderboard score.

## STEP 5: CHOOSE

* Thirty submissions are enough for format checks and real improvements, not for tuning on the leaderboard. The leaderboard is validation data; the final score comes from hidden test data.
* The two final ones are selected by hand before the end. Without a selection the system takes the two with the best leaderboard scores.
* One of the two is always a submission that was already seen to score. The other can be the riskier, stronger one. The better of the two counts, so a failed second one costs nothing.
* Last hour: the leaderboard is frozen, so decisions come from local validation only.

## VALIDATION

* Local validation and the leaderboard should move in the same direction. If a change helps one and hurts the other twice in a row, the split is wrong (`validation.md`).
* The local score is computed with the metric of the statement, written by hand if no script is given.

## TRAPS

* Answers written as 3.0 instead of 3, or a header that differs by one capital letter.
* `to_csv` without `index=False`: an extra column.
* Rows in a different order from the test file when the grader matches by position.
* A zip that contains a folder with the files inside, when the grader expects the files at the top.
* A script that only works after cells that were run earlier in the notebook.
* Training by epochs on a slower grader: timeout, 0 points.
* Checkpoints, data copies and notebooks with printed images left in the folder: over the size limit.
* Predicting with the model still in train mode, or without the scaler fitted on train.
* Using all 30 submissions before the last hour.

## CODE EXAMPLES

### template 1: a script that trains and predicts inside a time budget

```python
import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

START = time.time()
BUDGET = 15 * 60                                    # seconds for the whole run, from the statement
HERE = os.path.dirname(os.path.abspath(__file__))  # the folder of this file

def setseed(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)

def main():
  setseed(0)
  device = 'cuda' if torch.cuda.is_available() else 'cpu'

  train = pd.read_csv(os.path.join(HERE, 'train.csv'))
  test = pd.read_csv(os.path.join(HERE, 'test.csv'))
  cols = [c for c in train.columns if c not in ['id', 'label']]

  X = train[cols].values.astype(np.float32)
  y = train['label'].values
  X_test = test[cols].values.astype(np.float32)
  mean = X.mean(axis=0)
  std = X.std(axis=0) + 1e-6
  X = (X - mean) / std
  X_test = (X_test - mean) / std

  Xt = torch.tensor(X).to(device)
  yt = torch.tensor(y, dtype=torch.long).to(device)
  model = nn.Sequential(nn.Linear(len(cols), 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
  opt = torch.optim.Adam(model.parameters(), lr=1e-3)

  for epoch in range(1000):
    if time.time() - START > 0.6 * BUDGET:          # stop by the clock, with time left to predict
      print('stopped at epoch', epoch)
      break
    model.train()
    perm = torch.randperm(len(Xt))
    for s in range(0, len(Xt), 64):
      rows = perm[s:s + 64]
      loss = nn.functional.cross_entropy(model(Xt[rows]), yt[rows])
      opt.zero_grad()
      loss.backward()
      opt.step()

  model.eval()
  with torch.no_grad():
    preds = model(torch.tensor(X_test).to(device)).argmax(dim=1).cpu().numpy()

  sub = pd.DataFrame({'id': test['id'], 'label': preds})
  sub.to_csv(os.path.join(HERE, 'submission.csv'), index=False)
  print('rows', len(sub), 'minutes', round((time.time() - START) / 60, 2))

if __name__ == '__main__':
  main()
```

The model is chosen on local validation in the notebook first. The script then trains the chosen settings on all the training rows.
