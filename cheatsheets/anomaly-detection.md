# ANOMALY DETECTION

Use this when the statement says: odd, unusual, fake, defect, fraud, outlier, "not one of the known classes", or flag 1/0 per row with very few 1s.

## Pipeline

| step | what happens | result |
|---|---|---|
| 1. VECTORS | every row becomes numbers on a common scale | `X` |
| 2. SCORE | one number per row, higher = more unusual | `score` |
| 3. CUTOFF | rows above a threshold are anomalies | `flag` |

## STEP 1

Step 1 is the same as unsupervised.md step 1. Fit the scaler on X_good when it exists, otherwise on everything.

## STEP 2: score

### 2.1: distance to nearest rows

```python
from sklearn.neighbors import NearestNeighbors

nn = NearestNeighbors(n_neighbours=6).fit(X)
dist, idx = nn.kneighbours(X)
# dist[0] = [0.0, 0.41, 0.77]   distances from row 0 to its 3 nearest rows
# idx[0]  = [0, 12, 5]          those rows are 0 (itself), 12 and 5

score = dist[:, 1:].mean(axis=1)
```
With X_good: fit on X_good and keep all columns, since the scored rows are not in the fitted set.

X_good is a set of rows you know are normal, for example a training set that the statement says contains no anomalies, calibration images where every symbol is valid, as in tastatura, the rows labeled 0 when only a few labels exist

```python
nn = NearestNeighbours(n_neighbours=6).fit(X_good)
dist, idk = nn.kneighbours(X)
score = dist[:, 1:].mean(axis=1)
```

### 2.2: distante to known classes

When normal rows belong to known classes or templates (characters, products), score = distance to the closest one. This is similarity.md with "nothing matches" as the answer.

```python
scores = np.zeros(len(X))
for i in range(len(X)):
  best = None
  for c in range(len(refs)):
    d = np.sqrt(np.sum((X[i]-refs[c]) ** 2))
    if best is None or best < d:
      best = d
  scores[i] = best
```

### 2.3 ISOLATION FOREST

Random trees split the data; odd rows end up alone after few splits. Good default for tables.

```python
from sklearn.ensemble import IsolationForest

iso = IsolationForest(n_estimators=300, random_state=0).fit(X)    # or .fit(X_good)
score = -iso.score_samples(X)                       # sklearn gives higher = more normal, so flip it
```

### 2.4 Rebuild error

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=10, random_state=0).fit(X_good)    # or X; 10 must be well below the column count
R = pca.inverse_transform(pca.transform(X))
score = ((X - R) ** 2).mean(axis=1)
```

### 2.5: Prediction error

When a column can be predicted from the others on normal rows, anomalies are the rows where the prediction misses.

```python
from sklearn.ensemble import HistGradientBoostingRegressor

model = HistGradientBoostingRegressor().fit(X_good_other, y_good_col)
score = np.abs(model.predict(X_other) - y_col)
```

## STEP 3: cutoff / threshold

### 3.1: known share of anomalies

```python
share = 0.05
thr = np.percentile(score, 100*(1-share))
flag = (score > thr).astype(int)

```

SAU FARA PERCENTILES:

```python
share = 0.05
n_odd = int(share * len(score))            # how many rows to flag

order = np.argsort(-score)                 # row numbers, most unusual first
flag = np.zeros(len(score), dtype=int)
for k in range(n_odd):
    flag[order[k]] = 1

## SAU ASA:
srt = np.sort(score)                       # smallest to largest
thr = srt[len(score) - n_odd - 1]          # largest score that is not flagged
flag = (score > thr).astype(int)
```

### 3.2: histograme
```python
import matplotlib.pyplot as plt

plt.hist(score, bins=100, alpha=0.5, density=True, label='to score')
plt.hist(score_good, bins=100, alpha=0.5, density=True, label='known normal')   # if X_good exists
plt.legend()
plt.show()
print(np.percentile(score, [50, 80, 90, 95, 99]))
```
density=True scales each histogram so its total area is 1. Without it, the bar heights are row counts. score can have 10,000 rows and score_good only 500, so the small one would look flat next to the big one. With density=True both get the same total area, and you compare their shapes, which is what matters for placing the cutoff.
Two humps: the cutoff goes in the valley. With known normal rows: just above where their scores end. score_good must come from rows the method did not see (2.A on X_good itself gives distance 0 to themselves). Hold out part of X_good for this.  

### 3.3: a few labelled anomalies

Try every cutoff, keep the best f1 on the labeled rows.

```python
from sklearn.metrics import f1_score

best_thr = None
best_f1 = -1
for thr in np.percentile(score_lab, np.arange(50, 100, 0.5)):
    f1 = f1_score(y_lab, (score_lab > thr).astype(int))
    if f1 > best_f1:
        best_f1 = f1
        best_thr = thr
print(best_thr, round(best_f1, 3))
```

## VALIDATION

### A - avem labeled anomalies

Compare scores without picking a cutoff: average precision is 1 when every anomaly scores above every normal row.

```python
from sklearn.metrics import average_precision_score
print('AP:', round(average_precision_score(y_lab, score_lab), 3), ' share of anomalies:', round(np.mean(y_lab), 3))
```

### B - stim doar normal rows

Hold out part of X_good, fit on the rest, score the held out rows. Those scores show where normal ends (3.B), and the share flagged among them is the false alarm rate.

```python
perm = np.random.default_rng(0).permutation(len(X_good))
cut = int(0.8 * len(X_good))
fit_good = X_good[perm[:cut]]
held_good = X_good[perm[cut:]]
# fit any step 2 method on fit_good, score held_good -> score_good, score X -> score
print('false alarms:', np.mean(score_good > thr))
```

### C - nothing is known

Print or plot the 20 highest scored rows. If they do not look odd, change the method, not the cutoff.

## TRAPS

* Score direction: score_samples and decision_function in sklearn are higher for normal rows.
* fitted on the same rows it scores: column 0 is the row itself, at distance 0.
* Columns not scaled: one column decides everything.
* Fitting on everything when X_good exists: the anomalies become part of "normal".
* Cutoff chosen on rows that also chose the method: the f1 looks better than it will be on test.
* Many anomalies of one kind form their own small group, so their nearest rows are close: use more neighbors in 2.A, or fit on X_good.

## CODE EXAMPLE

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# step 1: scale on normal rows only
scaler = StandardScaler().fit(X_good_raw)
X_good = scaler.transform(X_good_raw)
X = scaler.transform(X_raw)

# hold out some normal rows to see where normal ends
perm = np.random.default_rng(0).permutation(len(X_good))
cut = int(0.8 * len(X_good))
fit_good = X_good[perm[:cut]]
held_good = X_good[perm[cut:]]

# step 2: mean distance to the 5 nearest normal rows
nn = NearestNeighbors(n_neighbors=5).fit(fit_good)
score = nn.kneighbors(X)[0].mean(axis=1)
score_good = nn.kneighbors(held_good)[0].mean(axis=1)

# step 3: cutoff from the given share, checked against the held out normal rows
share = 0.05
thr = np.percentile(score, 100 * (1 - share))
print('threshold:', round(thr, 3), ' false alarms on normal rows:', round(np.mean(score_good > thr), 3))

flag = []
for s in score:
    if s > thr:
        flag.append(1)
    else:
        flag.append(0)
```

