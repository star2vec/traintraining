# DEEP LEAERNING!!

The training loop fit used by cv.md, nlp.md, audio.md and timeseries.md lives here, with the general pieces: tensors and loaders, losses, saving the best weights, diagnosing training, and the architectures not covered elsewhere (MLP, embeddings, GRU, transformer, autoencoder). Images: cv.md. Text encoders: nlp.md. Given language models: llm.md.

 
## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. DATA | arrays to tensors, batches with a DataLoader | `fit_loader`, `val_loader` |
| 2. MODEL | an `nn.Module` with the right output size | `model` |
| 3. LOSS | matches the output and the target | `loss_fn(model, batch)` |
| 4. TRAIN | `fit`: keeps the best validation weights | trained `model` |
| 5. DIAGNOSE | learning curves, one batch test | fixed settings |
| 6. SAVE, PREDICT | weights to a file, predictions in eval mode | submission |
 
-----

## STEP 1: data

```python
import copy
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def set_seed(seed):                                 # same seed = same run, so changes can be compared
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
set_seed(0)
Xt = torch.tensor(X_fit, dtype=torch.float32)       # (N, d) numbers
yt = torch.tensor(y_fit, dtype=torch.long)          # classes: long; numbers: float32
fit_loader = DataLoader(TensorDataset(Xt, yt), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                      torch.tensor(y_val, dtype=torch.long)), batch_size=256, shuffle=False)
```
* Inputs scaled first (StandardScaler fitted on the fit rows): networks train badly on columns of very different sizes.
* Anything more complex than arrays (files, texts, variable lengths): a Dataset class (cv.md 1.B) or a collate_fn (block 2.D).
* Tensor shapes: print x.shape of one batch before writing the model: xb, yb = next(iter(fit_loader)).

## STEP 2: MODEL

## 2.1: MLP

Layers of Linear with a nonlinearity between them; enough width and depth can fit almost any function, and too much overfits.

```python
class Model(nn.Module):
  def __init__(self, din, dout, hidden, depth, dropout=0.2):
      super().__init__()
      blocks = []
      blocks += [nn.Linear(din, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)]
      for i in range(depth-1):
        blocks += [nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout)]
      blocks += nn.Linear(hidden, dout)
      self.net = nn.Sequential(*blocks)

  def forward(self, x):
    return self.net(x)
```
* BatchNorm1d: rescales every hidden unit over the batch, so gradients stay in a good range.
* Dropout(0.2): turns off 20% of units at random during training; less overfitting. Off in eval().
* Initialization: PyTorch's default is fine for these layers. Only if training is stuck from the start: nn.init.kaiming_normal_(layer.weight) for layers before ReLU.
* On tables, gradient boosting usually wins; an MLP is worth it with many rows, or averaged with the trees.

## 2.2: GRU for sequences (variable lengths) - NU AM REPETAT ASTA!! LEAVING IT HERE ORICUM THO

Reads the sequence step by step and keeps a hidden state; the state after the last real step summarizes the whole sequence. Realistic uses: sensor recordings of different lengths, sequences of codes or events (clicks, DNA letters, an invented language), when hand features (timeseries.md 3.C) or TF-IDF on the tokens (nlp.md) are not enough.

```python
from torch.nn.utils.rnn import pack_padded_sequence

class GRUNet(nn.Module):
    def __init__(self, vocab, d_out, emb=64, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)     # token 0 = padding
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, d_out)

    def forward(self, ids):                         # ids (B, L) long, 0 = padding at the end
        lengths = (ids != 0).sum(dim=1).cpu()       # real length of every sequence
        packed = pack_padded_sequence(self.emb(ids), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)                     # h (1, B, hidden): state after the last real step
        return self.head(h[0])                      # (B, d_out)

def pad_collate(batch):                             # batch: list of (list of ids, label)
    L = max(len(ids) for ids, _ in batch)
    out = torch.zeros((len(batch), L), dtype=torch.long)
    labels = torch.zeros(len(batch), dtype=torch.long)
    for i in range(len(batch)):
        ids, y = batch[i]
        out[i, :len(ids)] = torch.tensor(ids)
        labels[i] = y
    return out, labels

loader = DataLoader(list(zip(seqs, labels)), batch_size=64, shuffle=True, collate_fn=pad_collate)
```
* pack_padded_sequence tells the GRU where each sequence really ends, so padding is never read.
* Numbers instead of tokens (sensors): drop the embedding and pass (B, L, channels) floats, with the lengths given separately.
* Long sequences (over a few hundred steps): the GRU forgets the start; cut into windows, or use a 1D CNN (timeseries.md 4.E).

### 2.3: small transformers encoder - NU L-AM REPETAT

Every position looks at every other position (attention), so long range relations are direct. Positions must be added explicitly, and padding hidden with a mask.

```python
class TinyTransformer(nn.Module):
    def __init__(self, vocab, d_out, d=128, heads=4, layers=2, max_len=512):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)         # a learned vector per position
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, d_out)

    def forward(self, ids):                         # ids (B, L), 0 = padding, L <= max_len
        L = ids.shape[1]
        positions = torch.arange(L, device=ids.device)
        h = self.tok(ids) + self.pos(positions)     # (B, L, d)
        pad = (ids == 0)                            # True = ignore this position
        h = self.enc(h, src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()         # (B, L, 1): 1 on real positions
        mean = (h * keep).sum(dim=1) / keep.sum(dim=1)      # average over real positions only
        return self.head(mean)                      # (B, d_out)
```


norm_first=True and a small learning rate (3e-4 to 1e-3) with warmup keep it stable.

Predicting the next token (a small language model): add mask=nn.Transformer.generate_square_subsequent_mask(L) in self.enc, so position t cannot see later positions, and output self.head(h) per position.

Needs more data than a GRU; with little data, the GRU or a 1D CNN often wins.


### 2.4: autoencoder - NU AM REPETAT

Squeeze the input into a few numbers and rebuild it. The few numbers (the code) are a compact representation; the rebuild error says how normal an input is.

```python
class AutoEncoder(nn.Module):
  def __init__(self, din, hidden, code):
    super().__init__()
    self.encoder = nn.Sequential([nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, code)])
    self.decoder = nn.Sequential([nn.Linear(code, hidden), nn.ReLU(), nn.Linear(hidden, din)])
  def forward(self, x):
    return self.decoder(self.encoder(x))

mse = nn.MSELoss()

def ae_loss(model, batch):
  x = batch[0].to(DEVICE)
  return mse(model(x), x)

def denoise_loss_fn(model, batch):                  # robust version: rebuild the clean input from a corrupted one
    x = batch[0].to(DEVICE)
    noisy = x + 0.1 * torch.randn_like(x)
    return mse(model(noisy), x)

def ae_score_fn(model, loader):
  total = 0.0
  n = 0
  with torch.no_grad():
    for batch in loader:
      x = batch[0].to(DEVICE)
      total += ((model(x) - x) ** 2).sum().item()
      n += x.numel()
  return -total / n

def rebuild_error(model, X):                        # one number per row, for anomalies
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        return ((model(x) - x) ** 2).mean(dim=1).cpu().numpy()

def codes(model, X):                                # the compact representation, for clustering or as features
    model.eval()
    with torch.no_grad():
        return model.encoder(torch.tensor(X, dtype=torch.float32).to(DEVICE)).cpu().numpy()
```

* Quality: compare the rebuild error with a baseline that predicts the column means (((X - X.mean(0)) ** 2).mean()); and with PCA of the same size (anomalies.md 2.D). Not better than PCA: keep PCA.
* Anomalies: train on normal rows only, score with rebuild_error, cutoff as in anomalies.md step 3.
* Images: Conv2d layers down and ConvTranspose2d up (the U-Net of cv.md without the joins).
* Generating new samples needs a variational autoencoder; plain autoencoders only rebuild.

### 2.5: self supervized (labels made from the data)

No labels, but two views of the same item should get close vectors: two augmentations of one image, two crops of one recording, a text and its paraphrase. The loss is the one of similarity.md (optional step): row i should pick its own partner among the batch.

```python
import torch.nn.functional as F

def contrastive_loss_fn(model, batch):              # batch: two augmented views of the same items
    v1, v2 = batch # cele 2 viewuri pt aceeasi chestie
    z1 = F.normalize(model(v1.to(DEVICE)), dim=1)  # (B, d)
    z2 = F.normalize(model(v2.to(DEVICE)), dim=1)
    S = z1 @ z2.T / 0.1                             # (B, B): the right partner is on the diagonal
    target = torch.arange(len(S), device=DEVICE)
    return (F.cross_entropy(S, target) + F.cross_entropy(S.T, target)) / 2
```
Evaluate the learned vectors on the real task: LogisticRegression on them with the few labels available, compared with the same on raw inputs or PCA.

### 2.6: transfer (reusing a pretrained network)

Covered per data type (cv.md 2.C and 2.D, nlp.md 4.D, llm.md LoRA). The general rule under limited time and data:
* Little data: freeze everything, train only a new last layer (or LogisticRegression on features).
* More data: unfreeze everything with a small learning rate (1e-4 for CNNs, 2e-5 for text encoders).
* Check what was lost: score the old task or the zero shot baseline before and after, when the statement cares about it.


## STEP 3: LOSS!!

| target | last layer | loss | predict with |
|---|---|---|---|
| one of K classes | `Linear(.., K)`, no activation | `nn.CrossEntropyLoss()` (labels long 0..K-1) | `softmax`, `argmax` |
| yes/no, or several independent yes/no | `Linear(.., 1 or K)` | `nn.BCEWithLogitsLoss()` (labels float 0/1) | `sigmoid`, threshold |
| a number | `Linear(.., 1)` | `nn.MSELoss()`, or `nn.L1Loss()` with outliers | as is |
| a number in a known range [a, b] | `Linear(.., 1)` | MSE on `a + (b - a) * torch.sigmoid(out)` | the same formula |
| a positive count | `Linear(.., 1)` | `nn.PoissonNLLLoss()` on `out` (log of the count) | `exp(out)` |

```python
ce = nn.CrossEntropyLoss()

def loss_fn(model, batch):
  x, y = batch
  x = x.to(DEVICE)
  return ce(model(x), y)

def accuracy_score_fn(model, loader):
  total = 0.0
  correct = 0
  model.eval()
  with torch.no_grad():
    for batch in loader:
      x, y = batch
      x = x.to(DEVICE)
      preds = model(x).argmax(dim=1).cpu()
      correct += (preds==y).sum().item()
      total += len(y)
  return correct / total
```
* No softmax or sigmoid before CrossEntropyLoss or BCEWithLogitsLoss: they include it, and doing it twice weakens the gradients.
* Regression targets with a large scale: standardize y for training, undo it for predictions.
* score_fn is the statement's metric when possible (macro F1, MAE as minus MAE), so the kept weights are the best for what is scored.

## STEP 4: TRAIN (FIT)

```python
def fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=10, lr=1e-3, time_limit=None):
    # loss_fn(model, batch) -> loss tensor; score_fn(model, loader) -> float, higher = better
    model = model.to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    best_score = None
    best_state = None
    start = time.time()
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in fit_loader:
            loss = loss_fn(model, batch)
            opt.zero_grad()                         # clear the old gradients
            loss.backward()                         # compute new ones
            opt.step()                              # move the weights
            total += loss.item()

        score = score_fn(model, val_loader)         # score_fn puts the model in eval mode
        mark = ''
        if best_score is None or score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())  # a copy of the best weights so far
            mark = ' *'
        print(f'epoch {epoch}  loss {total / len(fit_loader):.4f}  val {score:.4f}  {time.time() - start:.0f}s{mark}')

        if time_limit is not None and time.time() - start > time_limit:
            print('stopped: time limit')
            break

    model.load_state_dict(best_state)               # back to the best epoch
    model.eval()
    print('best val', round(best_score, 4))
    return model
```
* Learning rates to start from:
   - 1e-3 for networks from scratch, 
   - 1e-4 fine tuning a CNN,
   - 2e-5 a text encoder,
   - 3e-4 a transformer from scratch.
 
| Model | Typical epochs |
|---|---|
| Fine tuning a pretrained CNN | 3 to 6 |
| Fine tuning a text encoder | 2 to 4 |
| Small CNN from scratch | 10 to 20 |
| MLP on a table, GRU | 20 to 30 |
| Autoencoder | 30 to 50 |

## STEP 5: diagnose!!

### 5.1: one batch first

A correct model and loss can learn one batch by heart. If not, the bug is in the code, not in the settings.

```python
for batch in fit_loader:
    one_batch = batch                               # keep the first batch only
    break

model = MLP(d_in, K).to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
model.train()
for step in range(200):
    loss = loss_fn(model, one_batch)                # the same batch every step
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        print(step, round(loss.item(), 4))          # should go close to 0
```
### 5.2: reading the printed lines

fit prints the training loss and the validation score after every epoch:

| what the curves show | meaning | fix |
|---|---|---|
| train loss flat from the start | step too small, or a bug | 5.A; raise `lr` x3 |
| loss jumps or becomes `nan` | step too large | lower `lr` x3, check inputs for `nan` |
| train loss falls, val score rises then falls | overfitting | keep the best epoch (automatic), more dropout, augmentation, a smaller model |
| both get better until the last epoch | still learning | more epochs |
| val score jumps around a lot | small validation set or batches | larger validation, average over 2 or 3 seeds |
| val at chance for a few epochs, then rises | BatchNorm settling on small data | wait a few more epochs |

### 5.3: quick learning rate check

```python
for lr in [1e-4, 1e-3, 3e-3]:
  set_seed(0)
  m = MLP(din, K)
  fit(m, fit_loader, val_loader, loss_fn, score_fn, epochs=3, lr=lr)
```
Same seed for every run, so only the learning rate differs.

### 5.4: forgetting

Training on a new task (or new data) can erase what the model knew. Measure both before and after: the old task's score and the new one. Less forgetting: lower lr, fewer epochs, freeze early layers, mix some old data into the new training.

verificam old si new:
```python
old_before = score_fn(model, old_val_loader)
new_before = score_fn(model, new_val_loader)

model = fit(model, new_fit_loader, new_val_loader, loss_fn, score_fn, epochs=5, lr=1e-4)

old_after = score_fn(model, old_val_loader)
new_after = score_fn(model, new_val_loader)
print('old task:', round(old_before, 3), '->', round(old_after, 3))
print('new task:', round(new_before, 3), '->', round(new_after, 3))
```


When the new task has different classes, the last layer must change, so keep the old one aside:
```python
old_head = model.fc                                 # the old last layer, kept
model.fc = nn.Linear(model.fc.in_features, K_new)   # a new one for the new classes
model = fit(model, new_fit_loader, new_val_loader, loss_fn, score_fn, epochs=5, lr=1e-4)

new_head = model.fc
model.fc = old_head                                 # put the old layer back to test the old task
old_after = score_fn(model, old_val_loader)
model.fc = new_head
```

## STEP 6: LOAD, SAVE, PREDICT

```python
torch.save(model.state_dict(), 'model.pt')          # only the weights

model = MLP(d_in, K)                                # the same class and sizes
model.load_state_dict(torch.load('model.pt', map_location=DEVICE))
model = model.to(DEVICE).eval()

def predict(model, loader, kind='class'):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            o = model(x.to(DEVICE)).float()
            if kind == 'class':
                o = torch.softmax(o, dim=1)         # probabilities (N, K)
            elif kind == 'binary':
                o = torch.sigmoid(o)
            out.append(o.cpu().numpy())
    return np.concatenate(out)
```
Memory:
* Out of memory: halve the batch size; del unused models, then torch.cuda.empty_cache().
* Always torch.no_grad() when not training: no gradients stored.
* print(torch.cuda.max_memory_allocated() / 1e9, 'GB') after one epoch shows how close to the limit the run is.

## VALIDATION

* One split (the first fold of validation.md), the same score_fn that fit uses; folds are too slow for networks.
* Seeds: a difference smaller than the change between two seeds of the same setting is noise. For the final choice, 2 or 3 seeds.
* Baselines: the most common class, and a non neural model (gradient boosting, LogisticRegression) on the same split. A network that does not beat them is not worth the time.
* Final model: train again on all the training data for the best epoch count (printed with *), or keep the validated one when time is short.

## TRAPS

* model.eval() forgotten before predicting: dropout still on, BatchNorm using the batch.
* optimizer.zero_grad() missing: gradients add up across batches.
* Labels of the wrong type: long for CrossEntropyLoss, float for BCEWithLogitsLoss and MSE.
* Softmax before CrossEntropyLoss.
* best_state = model.state_dict() without copy.deepcopy.
* Data and model on different devices: move both with .to(DEVICE).
* Inputs not scaled, or scaled with statistics from validation or test.
* Padding read by the GRU (no packing) or not masked in the transformer.
* Shuffling the validation loader is harmless; not shuffling the training loader slows learning (shuffle=True).
* Training longer than the grader's time limit: use time_limit.

## CODE EXAMPLES

### template 1: MLP on a table

```python
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(X, y):
    break
sc = StandardScaler().fit(X[fit_rows])
X_fit = sc.transform(X[fit_rows])
X_val = sc.transform(X[val_rows])
K = len(np.unique(y))

set_seed(0)
fit_loader = DataLoader(TensorDataset(torch.tensor(X_fit, dtype=torch.float32), torch.tensor(y[fit_rows], dtype=torch.long)),
                        batch_size=128, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y[val_rows], dtype=torch.long)),
                        batch_size=512, shuffle=False)

model = MLP(X.shape[1], K, hidden=256, layers=2, dropout=0.2)
model = fit(model, fit_loader, val_loader, loss_fn, accuracy_score_fn, epochs=30, lr=1e-3)

test_loader = DataLoader(TensorDataset(torch.tensor(sc.transform(X_test), dtype=torch.float32)), batch_size=512)
pred = predict(model, test_loader).argmax(axis=1)
```

### template 2: sequences of tokens (GRU or transformer)

```python
# seqs: list of lists of ids (1..vocab-1; 0 is padding), labels: ints; test_seqs
from sklearn.model_selection import StratifiedKFold

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(np.zeros(len(seqs)), labels):
    break
fit_loader = DataLoader([(seqs[i], labels[i]) for i in fit_rows], batch_size=64, shuffle=True, collate_fn=pad_collate)
val_loader = DataLoader([(seqs[i], labels[i]) for i in val_rows], batch_size=256, shuffle=False, collate_fn=pad_collate)
VOCAB = 1 + max(max(s) for s in seqs)
K = len(set(labels))

set_seed(0)
gru = fit(GRUNet(VOCAB, K), fit_loader, val_loader, loss_fn, accuracy_score_fn, epochs=15, lr=1e-3)
set_seed(0)
tr = fit(TinyTransformer(VOCAB, K, max_len=max(len(s) for s in seqs)), fit_loader, val_loader,
         loss_fn, accuracy_score_fn, epochs=15, lr=5e-4)
# keep the one with the better printed best val

test_loader = DataLoader([(s, 0) for s in test_seqs], batch_size=256, shuffle=False, collate_fn=pad_collate)
pred = predict(gru, test_loader).argmax(axis=1)
```
Test sequences longer than max_len: cut them, or build the transformer with a larger max_len.

### template 3: autoencoder for anomalies or compact features

```python
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

kf = KFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(X_good):
    break
sc = StandardScaler().fit(X_good[fit_rows])
A = sc.transform(X_good[fit_rows])
V = sc.transform(X_good[val_rows])
fit_loader = DataLoader(TensorDataset(torch.tensor(A, dtype=torch.float32)), batch_size=128, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(V, dtype=torch.float32)), batch_size=512, shuffle=False)

set_seed(0)
ae = fit(AutoEncoder(X_good.shape[1], code=8), fit_loader, val_loader, ae_loss_fn, ae_score_fn, epochs=50, lr=1e-3)
print('mean baseline error:', round(float(((V - A.mean(axis=0)) ** 2).mean()), 4), ' autoencoder:', round(-ae_score_fn(ae, val_loader), 4))

score = rebuild_error(ae, sc.transform(X_test))     # anomalies: higher = more unusual; cutoff from anomalies.md 3.B
score_good = rebuild_error(ae, V)                   # where normal ends
Z = codes(ae, sc.transform(X_all))                  # compact features: clustering (unsupervised.md) or extra columns
```

