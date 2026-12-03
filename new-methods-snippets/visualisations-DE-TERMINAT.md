# VIZUALIZRI :3 

A plot is worth drawing when it changes a decision: which threshold, which K, whether the data is dirty, whether the model is learning. Everything else is a print.

## SETUP:

```python
import numpy as np
import matlotlib.pyplot as plt
from PIL import Image
from sklearn.decomposition import PCA
```

!! every plot ends with plt.show()

## HISTOGRAM: one column of numbers

```python
plt.hist(X, bins=50)
plt.show()
```

Use for: the target, prediction errors, anomaly scores, text lengths, distances.

What to look for:
* spikes at certain values (prices 9.99 / 14.99): rounding or categories hidden in a number -> round predictions to them
* two humps: two kinds of rows -> a threshold goes in the valley between them (anomaly scores, reconstruction errors)
* a long tail to the right: np.log1p before linear models
* bins=10 hides spikes, bins=50 shows them; for thresholds go to bins=200..500

Two histograms on top of each other (known good vs suspects, class 0 vs class 1):
```python
plt.hist(a, bins=50, alpha=0.5, density=True, label='known valids')
plt.hist(b, bins=5-, alpha=0.5, density=True, label='suspect')
plt.legend()
plt.show()
```
density=True makes them comparable when the two groups have different sizes. The threshold goes where the two curves cross.

## SCATTER: two columns, colored by class

```python
plt.scatter(df['a'], df['b'], c=df['label'], s=5, cmap='coolwarm')
plt.xlabel('a'); plt.ylabel('b')
plt.show()
```
c = needs numbers (map text labels to 0..K first). s=5 for many points.

What to look for:
* classes in separate blobs: a simple model is enough (even a rectangle rule, as in points_2024)
* a shape no straight line separates (ring, U): trees or KNN, not logistic regression
* one class inside a region of the other: the boundary is spatial, use both columns together

## EMBEDDINGS / many columns in 2d

```python
P = PCA

```





