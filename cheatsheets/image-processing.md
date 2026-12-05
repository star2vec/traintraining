# Image processing

Use this when the images are clean or synthetic (symbols, notes, keys, scans, simple shapes), there are few labels, and the statement asks to count, locate, measure or read objects. Models (CNN, pretrained, CLIP, U-Net): cv.md. Comparing an image with references: also similarity.md.

Names used in every block:
* img (H, W) float in [0, 1], gray; rgb (H, W, 3)
* mask (H, W) bool, True = ink / object
* rows first: pixel img[y, x], size (H, W)

## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. LOOK | types, value range, a few plots | `img` in [0, 1] |
| 2. CLEAN / TRANSFORM | the image becomes a clean mask | `mask` |
| 3. FIND | the mask becomes separate objects | `labels` `(H, W)`, or a list of column ranges |

## STEP 1: look

### 1.1: chec the type before dividing

```python
import numpy as np
from PIL import Image

imgs = np.array([np.array(Image.open(p)) for p in paths]) # same size images; else keep a list
print(imgs.dtype, imgs.shape, imgs.max(), imgs.min()) 
```

| what is printed | meaning | what to do |
|---|---|---|
| uint8, max up to 255 | normal 8 bit image | divide by 255 |
| float, max at most 1 | already scaled | leave it |
| uint16, max in the thousands | 16 bit (medical scans, depth, microscopy) | divide by 65535, or by `imgs.max()` |
| float with negatives (e.g. -1 to 1) | already normalized | leave it |
| float, any other range | sensor values, heatmaps | divide by `imgs.max()` |

Shape `(N, H, W, 3)` = color, `(N, H, W, 4)` = color plus transparency (drop the last channel), `(N, 3, H, W)` = channels first.
Channels first is the torch layout: it comes from `transforms.ToTensor()`, `torchvision.io.read_image`, DataLoader batches, or files saved from tensors. PIL, numpy and matplotlib use channels last. The axis of size 3 (or 1) is the channel axis.
```python
imgs = imgs.transpose(0, 2, 3, 1)       # (N, 3, H, W) -> (N, H, W, 3), to plot or process
imgs = imgs.transpose(0, 3, 1, 2)       # (N, H, W, 3) -> (N, 3, H, W), to feed a torch model
img = img.transpose(1, 2, 0)            # one image: (3, H, W) -> (H, W, 3)
```
For a torch tensor: `.permute` with the same numbers.


### 1.2: gray, ink dark or bright
```python
def to_gray(p):
  return np.array(Image.open(p).convert('L')).astype(np.float32) / 255.0

imgs = []
for p in paths:
  img = to_gray(p)
  if img.mean() < 0.5:
    img = 1-img
  imgs.append(img)
```

### 1.3: vizualizari

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()
for k in range(10):
  axes[k].imshow(to_gray(paths[k]), cmap='gray')
  axes[k].axis('off')

plt.show()
```

## STEP 2: clean

### 2.1: rotate / straighten

PIL works on 0–255 images (255 = white), so the image is converted to that range for the rotation and back to [0, 1] after.
`row_ink[y]` = share of ink pixels in row y. On a straight page, lines of ink sit in a few rows, so some rows are full of ink and the rest are empty: the values are very uneven. On a tilted page, every row gets a little ink and the values are similar.
`.var()` (variance) measures how spread the values are. The angle with the largest variance is the one where the lines are horizontal.

```python
from PIL import Image

def rotate(img, angle):
  pil = Image.fromarray((img*255).astype(np.uint8))
  return np.array(pil.rotate(angle, fillcolor=255)).astype(np.float32) / 255.0

bestscore = -1
best = 0
for angle in range(-30, 31):
  rowink = (rotate(img, angle) < 0.5).mean(axis=1)
  if rowink.var() > bestscore:
    bestscore = rowink.var()
    best = angle
img = rotate(img, best)
```

Only multiples of 90 degrees: `np.rot90(img, k)`.

### 2.2: exemplus de scos grids

```python
def findlines(mask):
  linerows = np.where(mask.mean(axis=1) > 0.5)[0]
  lines = []
  for r in linerows:
    if len(lines)>0 and r - lines[-1][-1] <= 1:
      lines[-1].append(r)
    else:
      lines.append([r])
  line_y = [np.mean(l) for l in lines] # centrele clusterilor de linii
  return lines, line_y

def removelines(mask, lines):
  out = mask.copy()
  H = mask.shape[0]
  for rows in lines:
    above = rows[0]-1
    below = rows[-1]+1
    for x in range(mask.shape[1]):
      crossed = (above>=0 and mask[above, x]) or (below < H and mask[below, x])
      if not crossed:
        for r in rows:
          out[r, x] = False
  return out
```

### 2.3: filters by hand (blur, edges)

A filter replaces every pixel with a weighted sum of its neighbors.

```python
def conv2d(img, kernel):
  H, W = img.shape
  F = kernel.shape[0]
  out = np.zeros((H-F+1, W-F+1))
  for i in range(H-F+1):
    for j in range(W-F+1):
      total = 0.0
      for a in range(F):
        for b in range(F):
          total += img[i+a, j+b] * kernel[a, b]
      out[i, j] = total
  return out

### exemple:
blur = np.ones((3, 3)) / 9
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float)     # vertical edges
edges = np.abs(conv2d(img, sobel_x)) + np.abs(conv2d(img, sobel_x.T))
```
putem sa dam pad la prima imagine inaainte daca vrem sa fie de ac dimeniusne? 

```python
def conv2d_same(img, kernel):
    p = kernel.shape[0] // 2                        # 1 for a 3x3 filter, 15 for 31x31
    padded = np.pad(img, p, mode='edge')            # repeats the border pixels outward
    return conv2d(padded, kernel) 
```
Use mode='edge' rather than padding with zeros. Zeros are black, so a light background would get a fake dark frame, and the edge filter would draw a fake outline around the whole image.

### 2.4: crop, center, resize

```python
SIZE = 28

def cropsquare(img, x1, y1, x2, y2):
  piece = img[y1:y2+1, x1:x2+1]
  h, w = piece.shape
  side = max(h, w)
  top = (side-h)//2
  left = (side-w)//2
  square = np.zeros((side, side), dtype=np.float32)
  square[top:top+h, left:left+w] = piece
  pil = Image.fromarray((square*255).astype(np.uint8)).resize((SIZE, SIZE))
  return np.array(pil).astype(np.float32) / 255.0
```

## STEP 3: find

### 3.1 connected components:

Every group of touching ink pixels gets its own number. Flood fill from every unvisited ink pixel.

```python
def components(mask, diagonal=True):
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=int)            # 0 = background, 1..n = objects
    if diagonal:
        steps = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    n = 0
    for y in range(H):
        for x in range(W):
            if mask[y, x] and labels[y, x] == 0:
                n += 1
                labels[y, x] = n
                stack = [(y, x)]
                while len(stack) > 0:
                    cy, cx = stack.pop()
                    for dy, dx in steps:
                        ny = cy + dy
                        nx = cx + dx
                        if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = n
                            stack.append((ny, nx))
    return labels, n

labels, n = components(mask)
```

VARIANTA MAI SCURTA:
`labels, n = scipy.ndimage.label(mask, structure=np.ones((3, 3)))`

(The structure says which neighbors count as touching. It's a 3×3 grid around each pixel, where 1 means "this neighbor is connected".)

diagonal=True: pixels touching only at a corner join. Thin handwriting usually needs it; touching neighbors may then merge.

### 3.2: slide a template over the image

```python
def matchmap(img, tpl):
  H, W = img.shape
  h, w = tpl.shape
  out = np.zeros((H-h+1, W-w+1))
  for i in range(H-h+1):
    for j in range(W-w+1):
      out[i, j] = np.abs(img[i:i+h, j:j+w]-tpl).mean()
  return out

m = matchmap(img, tpl)
ys, xs = np.where(m < 0.1)
```

## EXTRA: BOXES

Box = [x1, y1, x2, y2], corners included, in pixels.

### Box from a mask
```python
labels, n = components(mask) # every separate area gets its own number

boxes = []
for k in range(1, n + 1):
    ys, xs = np.where(labels == k)       # only the pixels of area k
    if len(ys) < 20:                     # skip specks
        continue
    boxes.append([xs.min(), ys.min(), xs.max(), ys.max()])

## sau daca avem doar una idk:
ys, xs = np.where(mask)
box = [xs.min(), ys.min(), xs.max(), ys.max()]
```

### IoU: overlap of 2 boxes

```python
def iou(a, b):
  ix1 = max(a[0], b[0])
  iy1 = max(a[1], b[1])
  ix2 = min(a[2], b[2])
  iy2 = min(a[3], b[3])
  inter = max(0, ix2-ix1+1) * max(0, iy2-iy1+1)
  area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
  area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
  return inter / (area_a+area_b-inter)
```
### NMS: keep one box per object

Keep the best box, drop every box overlapping it too much, repeat.

scores = minus the match distance.

```python
def nms(boxes, scores, limit=0.5):
  order = sorted(range(len(boxes)), key=lambda i: -scores[i])
  keep = []
  while len(order)>0:
    keep.append(boxes[order[0]])
    rest = []
    for i in order[1:]:
      if iou(boxes[i], boxes[order[0]]) <= limit:
        rest.append(i)
    order = rest
  return keep

```

### scoring predict boxes against the truth

```python
def box_scores(pred_boxes, true_boxes, limit=0.5):
    used = [False] * len(true_boxes)
    tp = 0
    for p in pred_boxes:                            # best scored predictions first
        best_j = -1
        best_v = limit
        for j in range(len(true_boxes)):
            v = iou(p, true_boxes[j])
            if not used[j] and v >= best_v:
                best_v = v
                best_j = j
        if best_j != -1:
            used[best_j] = True
            tp += 1
    precision = tp / max(len(pred_boxes), 1)        # share of predictions that are right
    recall = tp / max(len(true_boxes), 1)           # share of true objects found
    return precision, recall
```

## VALIDATION

```python
def evalpipeline(solve, paths, refs):
  scores = []
  for i in range(len(paths)):
    pred = solve(paths[i])
    scores.append(score_one(pred, refs[i]))
  scores = np.array(scores)
  print('mean:', round(scores.mean(), 4))
  worst = np.argsort(scores)[:10]
  print('worst images:', list(worst))
  return scores
```
Run it after every change. Open the worst images first: each usually shows one broken step.

## TRAPS

* img[y, x], not img[x, y]; sizes are (H, W), but PIL resize takes (W, H).
* uint8 arithmetic wraps around: np.uint8(10) - np.uint8(20) = 246. Convert to float first.
* Ink dark in some images, bright in others: fix it in 1.B for every image.
* Diagonal touches: with diagonal=True two close symbols merge, without it thin strokes break apart.
* Resizing a crop without padding to a square first: tall and wide symbols get stretched.
* A threshold or a minimum area tuned on one image only: check on 10.
* Line removal that also cuts the objects crossing the lines (2.E keeps crossed columns).
* Loops over every pixel are slow: test on 5 images and time it before running on 5000.


## CODE EXAMPLES

### Template 1: read a sequence of symbols

Train has single symbols with labels, test has images with several symbols in a row.

```python
import numpy as np
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier

SIZE = 28

def to_ink(p):
    img = np.array(Image.open(p).convert('L')).astype(np.float32) / 255.0
    if img.mean() < 0.5:
        img = 1 - img
    return 1 - img                                  # 1 = ink, 0 = background

def symbol_crops(ink, min_area=15):
    labels, n = components(ink > 0.5)               # 3.A
    parts = []
    for k in range(1, n + 1):
        ys, xs = np.where(labels == k)
        if len(ys) >= min_area:
            parts.append([xs.min(), xs.max(), [k]])
    parts.sort()

    symbols = []                                    # join parts that overlap the previous symbol
    for left, right, ks in parts:
        if len(symbols) > 0:
            prev = symbols[-1]
            if left < (prev[0] + prev[1]) / 2:
                prev[1] = max(prev[1], right)
                prev[2] += ks
                continue
        symbols.append([left, right, ks])

    crops = []
    for left, right, ks in symbols:
        keep = np.zeros(ink.shape, dtype=bool)
        for k in ks:
            keep = keep | (labels == k)
        part = ink * keep
        ys, xs = np.where(keep)
        crops.append(crop_square(part, xs.min(), ys.min(), xs.max(), ys.max()))    # 4.B
    return crops

# train: one symbol per image
X_train = []
for p in train['path']:
    ink = to_ink(p)
    ys, xs = np.where(ink > 0.5)
    X_train.append(crop_square(ink, xs.min(), ys.min(), xs.max(), ys.max()).flatten())
X_train = np.array(X_train)
y_train = train['label'].values
knn = KNeighborsClassifier(n_neighbors=3).fit(X_train, y_train)

# test: split, then classify every piece
answers = []
for p in test['path']:
    crops = symbol_crops(to_ink(p))
    if len(crops) == 0:
        answers.append('')
        continue
    pred = knn.predict(np.array([c.flatten() for c in crops]))
    answers.append(' '.join(str(s) for s in pred))
```

### Template 2: match every image to references, or say "none"

```python
refs = {}                                           # class -> (SIZE, SIZE) crop, from one clean example per class
for c, p in reference_paths.items():
    ink = to_ink(p)
    ys, xs = np.where(ink > 0.5)
    refs[c] = crop_square(ink, xs.min(), ys.min(), xs.max(), ys.max())

def best_match(p):
    ink = to_ink(p)
    best_c = None
    best_d = None
    for angle in range(-30, 31, 3):                 # straighten by trying angles (2.D)
        rot = 1 - rotate(1 - ink, angle)            # rotate works on light background images
        ys, xs = np.where(rot > 0.5)
        if len(ys) == 0:
            continue
        crop = crop_square(rot, xs.min(), ys.min(), xs.max(), ys.max())
        c, d = closest(crop, refs)                  # 5.B
        if best_d is None or d < best_d:
            best_d = d
            best_c = c
    return best_c, best_d

results = [best_match(p) for p in test['path']]
dists = np.array([d for c, d in results])
# cutoff: distances of images known to match (anomalies.md 3.B), e.g. their 99th percentile
answers = []
for c, d in results:
    if d > threshold:
        answers.append('none')
    else:
        answers.append(c)
```
