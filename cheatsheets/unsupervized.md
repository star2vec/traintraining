# UNSUPERVIZED / CLUSTERING

PIPELINE:
1. vectors -> 2. reshape (optional) -> 3. cluster (fiecare row primeste a group number) -> 4. tweak la settings -> 5. interpretare

Names used in every block:
* X (N, d): one row of numbers per item; X_test the same for test rows
* K: number of groups
* labels (N,): group number per row
* known_rows: row numbers whose label is known; y the labels, so y[i] is valid for i in known_rows

## STEP 1: vectorizare

### 1.1: tabular data
```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

Xaux = data[cols].copy()
for c in cols:
  Xaux[c] = Xaux[c].fillna(Xaux[c].median())   # each column's gaps get that column's median
X = StandardScaler().fit_transform(Xaux)       # every column: mean 0, std 1
```
Distances decide everything in clustering, so every column must be on the same scale.

Counts or prices with a long tail: num[c] = np.log1p(num[c]) before scaling.
Text categories: pd.get_dummies(df[col]), or drop them. Category codes 0, 1, 2 are not distances. (so basically OH encoding)

### 1.2: basic embeddings
```python
from sklearn.preprocessing import normalize
X = normalize(X)
```

### 1.3: text!!

#### varianta A:
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

vec = TfidfVectorizer(min_df=2, max_df=5, sublinear_tf=True)
X_tfidf = vec.fit_transform(texts)
svd = TruncatedSVD(n_components=100, random_state=0)
X = normalize(svd.fit_transform(X_tfidf))
```

#### varianta B:
sentence embeddings + normalize 

### 1.4: imagini
```python
X = imgs.reshape(len(imgs), -1).astype(np.float32) / 255.0
```
Objects not centered: crop to the object and resize first. Larger photos: CLIP or resnet features, then 1.B.

### 1.5: audio
```python
import torch
import torchaudio
from torchaudio.transforms import MFCC 

mfcc_tf = MFCC(sample_rate=sr, n_mfcc=20)
def clipfeats(wave):
  m = mfcc_tf(torch.tensor(wave, dtype=torch.float32)).numpy()
  return np.concatenate(m.mean(axis=1), m.std(axis=1))

X = StandardScaler.fit_transform(np.array([clipfeats(w) for w in waves]))
```
MFCC (Mel-Frequency Cepstral Coefficients): the clip is cut into frames of ~25 ms;
each frame becomes 20 numbers describing the shape of its sound, on a pitch scale
like human hearing (mel). A clip becomes a (20, frames) table.
Clips differ in length, so each of the 20 rows is summarised by its mean and its
std over time: 20 + 20 = 40 numbers per clip, whatever its length.
`to_mfcc` is the torchaudio tool that does the conversion (replaces librosa, not installed at the contest).

## STEP 2: reshaping (lowk optional)

### 2.a: PCA cu 2 comps pt vizualizare
```python
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

P = PCA(n_components=2).fit_transform(X)
plt.scatter(P[:, 0], P[:, 1], s=3)
plt.show()
X = 
```

### 2.2: PCA inainte de clustering
```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

N_COMP = 20                                        

def addpca(X_fit, y_fit, X_val, k):
    scaler = StandardScaler().fit(X_fit)           
    pca = PCA(n_components=N_COMP, random_state=0).fit(scaler.transform(X_fit))   # directions learned on the fit rows
    Z = pca.transform(scaler.transform(X_val))      # (rows of X_val, N_COMP)
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(Z)
```

### 2.3 LDA - cand stim putintele labels
```python
from sklearn.linear_discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis().fit_transform(X_train, groups_train)
Z_test = lda.transform(X_test)
```
in mod norma sa face KMeans dupa lda (vezi template 3).
The exception is when the test rows come from the same groups as train, for example the same speakers again. Then LDA can label them on its own:
```python
pred = lda.predict(scaler.transform(X_test))     # one of the train groups per row
```
Don't use lda.predict when the test groups are new. It would force every new speaker into one of the old ones.

## STEP 3: 

| situation | first choice |
|---|---|
| K known | KMeans |
| K unknown | KMeans over a range of K |
| odd shapes (rings, lines), or noise rows wanted | DBSCAN  |
| messy groups, labels decided by eye | many small groups |
| under ~5000 rows, a distance cutoff is more natural than K | AgglomerativeClustering |
| groups overlap and probabilities are wanted | GaussianMixture |

### 3.1: KMeans
```python
from sklearn.cluster import KMeans

km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(X)
labels = km.labels_                                 # (N,)
D = km.transform(X)                                 # (N, K) distance to every center
labels_test = km.predict(X_test)                    # nearest center for new rows
print(np.bincount(labels))                          # group sizes
```
n_init = how many random starts; the best one is kept. Use 50 on small data.

### 3.2: DBSCAN

```python
from sklearn.cluster import DBSCAN

labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
print('groups: ', max(labels)+1, 'noise: ', np.sum(labels==-1))
```

A row is in a group when at least min_samples rows lie within distance eps; the rest are noise (-1). No K.

DBSCAN cannot label new rows, so fit it on train and test together. Choosing eps: 4.C.

Every row needs a group: noise rows take the group of the nearest non noise row.

```python
fixed = labels.copy()

for i in range(len(X)):
  if labels[i]==-1:
    best = -1
    bestd = None
    for j in range(len(X)):
      if labels[j] != -1:
        d = np.sum((X[i] - X[j]) ** 2)
        if bestd is None or d < bestd:
          bestd = d
          best = j
    labels[i] = labels[best]

labels = fixed
```

### 3.3: many smaller groups

When the real groups are messy, make far more groups than needed, look at each one, write the mapping

```python
K_SMALL = 50
labels = KMeans(n_clusters=K_SMALL, n_init=10, random_state=0).fit_predict(X)

for c in range(K_SMALL):
  rows = np.where(labels==c)[0][:10]
  print('group', c, 'size', np.sum(labels == c))
  for i in range(len(rows)):
    plt.subplot(1, 10, i+1)
    plt.imshow(imgs[rows[i]], cmap='gray')
    plt.axis('off')
  plt.show()

group_to_label = {0: 'A', 1: 'C', 2: 'A'}       # written after looking
```

### 3.4: Gaussian Mixture

Like KMeans, but every row gets a probability per group.

Needs few columns compared with rows => PCA first. 

```python
from sklearn.mixture import GaussianMixture

gm = GaussianMixture(n_components=K, random_state=0).fit(X)
labels = gm.predict(X)
P = gm.predict_proba(X)                             # (N, K), each row sums to 1
```

## STEP 4: dam tweak la setari

### 4.1: K din statement lmao

### 4.2: silhouette over a range of K

```python
from sklearn.metrics import silhouette_score

for k in range(2, 13):
  lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
  print(k, round(silhouette_score(X, lab), 3), np.bincount(lab))
```
Silhouette is between -1 and 1: high when rows are closer to their own group than to the next one.

Pick the highest value. A flat curve (in false-friends it stayed between 0.04 and 0.06) decides nothing: read the groups for 2 or 3 values of K instead. Over 10k rows add sample_size=5000, random_state=0.

## STEP 5: interpretare

### 5.1: majoritate of the known rows in each group
```python
group_to_label = {}
for c in np.unique(labels):
    counts = {}          # label -> how many known rows of group c have it
    for i in known_rows:
        if labels[i] == c:
            if y[i] not in counts:
                counts[y[i]] = 0
            counts[y[i]] += 1

    best = 'UNKNOWN'
    bestcnt = 0
    for lab in counts:
        if counts[lab] > bestcnt:
            bestcnt = counts[lab]
            best = lab
    if best == 'UNKNOWN':
        print('group', c, 'has no known row: label it by hand')
    group_to_label[c] = best

preds = []
for c in labels:
    preds.append(group_to_label[c])
```

### 5.2: read examples

```python
for c in range(K):
    rows = np.where(labels == c)[0]
    print('=== group', c, 'size', len(rows))
    for i in rows[:4]:
        print('   ', texts[i][:120])
```

### 5.3: confidence per row

```python
d = np.sort(km.transform(X), axis=1)
margin = d[:, 1] - d[:, 0]  # small = between two groups
```

Use it to read the unsure rows first, or to let a second method decide them.

## VALIDATION

### A - some groups are known

Hold out whole groups, cluster them, compare with the truth. The adjusted Rand score is 1 when two groupings agree completely and about 0 for a random one; it ignores which number each group gets.

```python
from sklearn.model_selection import GroupKFold
from sklearn.metrics import adjusted_rand_score

def evalcl(method, X, groups, n_splits=2):
  kf= GroupKFold(n_splits=n_splits)
  scores = []
  for fit_rows, val_rows in kf.split(X, groups=groups):
    X_fit = X[fit_rows]
    k = len(np.unique(groups[val_rows]))
    preds = method(X_fit, groups[fit_rows], X[val_rows], k)
    scores.append(adjusted_rand_score(preds, groups[val_rows]))
  print('folds:', [round(s, 3) for s in scores])
  print('mean:', round(np.mean(scores), 4), ' spread:', round(np.std(scores), 4))
  return scores
```
Every idea is one function with the same inputs, compared against the baseline:

```python
def baseline(X_fit, y_fit, X_val, k):
    X_val = StandardScaler().fit(X_fit).transform(X_val)
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(X_val)

def with_pca(X_fit, y_fit, X_val, k):
    scaler = StandardScaler().fit(X_fit)
    pca = PCA(n_components=20, random_state=0).fit(scaler.transform(X_fit))
    Z = pca.transform(scaler.transform(X_val))
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(Z)

def with_lda(X_fit, y_fit, X_val, k):
    scaler = StandardScaler().fit(X_fit)
    lda = LinearDiscriminantAnalysis().fit(scaler.transform(X_fit), y_fit)
    Z = lda.transform(scaler.transform(X_val))
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(Z)

evalcl(baseline, X, groups)
evalcl(with_pca, X, groups)
evalcl(with_lda, X, groups)
```

PCA(n_components=20) needs at least 20 columns. LDA gives at most (number of fit groups - 1) columns, so it needs several known groups in every fold; with 2 or 3 it fails or gives too few columns.

### B - some rows are known

Leave one known row out, build the mapping from the others, check the row left out.

```python
correct = 0
for out in known_rows:
    counts = {}      # same as 5.A, for the group of row `out`, without `out`
    for i in known_rows:
        if i != out and labels[i] == labels[out]:
            if y[i] not in counts:
                counts[y[i]] = 0
            counts[y[i]] += 1

    best = 'UNKNOWN'
    bestcnt = 0
    for lab in counts:
        if counts[lab] > bestcnt:
            bestcnt = counts[lab]
            best = lab
    if best == y[out]:
        correct += 1
print('known rows right:', correct, 'of', len(known_rows))
```
A known row alone in its group always counts as wrong here. With 1 known row per class this check says nothing; read the groups instead.

### C - nothing is known

* Sizes: np.bincount(labels). One huge group and many tiny ones = wrong K, unscaled columns, or outliers.
* Read 5 examples per group. Nothing replaces this.
* Two seeds: adjusted_rand_score(labels_seed0, labels_seed1) under 0.8 means the grouping is not stable.

## TRAPS

* Columns not scaled: the column with the largest numbers decides the groups.
* Embeddings or SVD output not normalized: KMeans groups by vector length instead of direction.
* Fitting separately on train and on test: the group numbers no longer match. Fit once on everything, or fit on train and predict test.
* Reusing a hand written mapping after refitting with other settings or another seed.
* PCA before clustering without checking it (2.B).
* Trusting a flat silhouette curve (4.B).
* DBSCAN noise left as -1 when every row is scored.
* Clustering on the 2 PCA or t-SNE columns made for the picture.

## EXEMPLE DE COD:

### template 1: text topics, K given

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans

texts = list(test['text'])
K = 4

# step 1 and 2: vectors, then fewer columns
vec = TfidfVectorizer(min_df=2, max_df=0.5, sublinear_tf=True)
X_tfidf = vec.fit_transform(texts)
svd = TruncatedSVD(n_components=100, random_state=0)
X = normalize(svd.fit_transform(X_tfidf))

# step 3: group
km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(X)
labels = km.labels_
print(np.bincount(labels))

## !!!!!!!!! IMPORTANT
# step 5: top words, then the mapping by hand
words = vec.get_feature_names_out()
for c in range(K):
    rows = []
    for i in range(len(labels)):
        if labels[i] == c:
            rows.append(i)
    total = np.zeros(len(words))                    # one number per word
    for i in rows:
        total += X_tfidf[i].toarray()[0]            # row i as a normal array of length V
    mean = total / len(rows)                        # average TF-IDF of every word in group c
    top = np.argsort(mean)[::-1][:15]               # positions of the 15 largest values
    topwords = []
    for j in top:
        topwords.append(words[j])
    print(c, len(rows), topwords)

group_to_label = {0: 'SPORT', 1: 'POLITICS', 2: 'TECH', 3: 'HEALTH'}    # written after reading
preds = []
for c in labels:
    preds.append(group_to_label[c])
```
### template 2: table, a few labeled rows, train and test clustered together

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

cols = [c for c in train.columns if c not in ['id', 'label']]

# fit once on everything, so train and test share the same group numbers
X_all = pd.concat([train[cols], test[cols]], ignore_index=True)
X = StandardScaler().fit_transform(X_all.values)

# step 3: group (eps from 4.C)
labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
print(np.unique(labels, return_counts=True))

# noise rows take the group of the nearest non noise row
fixed = labels.copy()
for i in range(len(X)):
    if labels[i] == -1:
        best = -1
        best_d = None
        for j in range(len(X)):
            if labels[j] != -1:
                d = np.sum((X[i] - X[j]) ** 2)
                if best_d is None or d < best_d:
                    best_d = d
                    best = j
        fixed[i] = labels[best]
labels = fixed

# step 5: majority label of the known rows in each group
y = train['label'].values
known_rows = []
for i in range(len(train)):
    if not pd.isna(y[i]):
        known_rows.append(i)

group_to_label = {}
for c in np.unique(labels):
    counts = {}                                     # label -> how many known rows of group c have it
    for i in known_rows:
        if labels[i] == c:
            if y[i] not in counts:
                counts[y[i]] = 0
            counts[y[i]] += 1

    best = 'UNKNOWN'
    bestcnt = 0
    for lab in counts:
        if counts[lab] > bestcnt:
            bestcnt = counts[lab]
            best = lab
    if best == 'UNKNOWN':
        print('group', c, 'has no known row: label it by hand')
    group_to_label[c] = best

preds = []
for c in labels:
    preds.append(group_to_label[c])
pred_test = preds[len(train):]                      # train rows come first in X_all
```

### template 3:  new groups of a known kind (speakers, authors)

Train has rows with their group ids; test has rows from K new groups.

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cluster import KMeans

# X_train (N, d), groups_train (N,), X_test (M, d), K

evalcl(baseline, X_train, groups_train)             # validation section
evalcl(with_lda, X_train, groups_train)             # keep the LDA lines below only if this one wins

scaler = StandardScaler().fit(X_train)
lda = LinearDiscriminantAnalysis().fit(scaler.transform(X_train))
Z_test = lda.transform(scaler.transform(X_test))
labels = KMeans(n_clusters=K, n_init=50, random_state=0).fit_predict(Z_test)
print(np.bincount(labels))
```
