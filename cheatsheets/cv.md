# CV

Use this when the images are photos or varied, there are enough labels to train, a pretrained vision model is given, or the output is something rules cannot produce well (masks, boxes on messy photos). Clean or synthetic images, rules, boxes and IoU: image-processing.md. Comparing images (CLIP embeddings, nearest match): similarity.md.

The training loop is in deep-learning.md:

The training loop is in `deep-learning.md`:
```python
model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=10, lr=1e-3)
# loss_fn(model, batch) -> loss tensor
# score_fn(model, loader) -> float, higher = better
# returns the model with the best validation weights
```
 
Names used in every block:
- `x` `(3, H, W)`: one image as a tensor; a batch is `(B, 3, H, W)`
- `paths`, `labels`: lists, one entry per image
- `DEVICE`, `K` (number of classes)

## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. DATA | images become tensors of one size, in batches | `fit_loader`, `val_loader` |
| 2. MODEL | choose it, load its weights from a file, change the last layer | `model` |
| 3. TRAIN | `fit` from `deep-learning.md` | the best weights |
| 4. PREDICT | evaluation mode, flipped copies, thresholds | predictions |
 
-----

## STEP 1: handling the data

### 1.1 imagine -> tensor

Check the type first (image-processing.md 1.A).

```python
import torch
import numpy as np
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MEAN = [0.485, 0.456, 0.406]                        # what models pretrained on ImageNet expect
STD = [0.229, 0.224, 0.225]

def loadimg(path, size):
  img = Image.open(path).convert('RGB').resize((size, size))
  x = np.array(img).astype(np.float32) / 255.0           # (H, W, 3) in [0, 1]
  x = x.transpose(2, 0, 1)                               # (3, H, W): torch wants channels first
  for c in range(3):
    x[c] = (x[c]-MEAN[c]) / STD[c]
  return torch.tensor(x)


def loadgray(path, size):
  img = Image.open(path).convert('L').resize((size, size))
  x = np.array(img).astype(np.float32) / 255.0           # (H, W) in [0, 1]
  x = x.reshape(size, size, 1)                           # (H, W, 1): one channel, like RGB has 3
  x = x.transpose(2, 0, 1)                               # (1, H, W): channels first
  for c in range(1):
    x[c] = (x[c] - MEAN_G[c]) / STD_G[c]
  return torch.tensor(x)
```

* Pretrained model: use its mean and spread (ImageNet values above for torchvision models; Hugging Face models list theirs in preprocessor_config.json).
* Model trained from scratch: dividing by 255 is enough; skip the loop.
* Gray images for a model that wants 3 channels: .convert('RGB') copies the gray value into the 3 channels.

### 1.2 imagine -> tensor

A Dataset says how to get image number i; a DataLoader groups them into batches and shuffles them.

```python
class ImgDataset(Dataset):
  def __init__(self, paths, labels=None, augment=False, size=224):
    self.paths = paths
    self.labels = labels
    self.size = size
    self.augment = augment

  def __len__(self):
    return len(self.paths)

  def __getitem__(self, i):
    x = loadimg(self.paths[i], self.size)
    if self.augment==True:
      x = augment(x)
    if self.labels is None:
      return x
    return x, self.labels[i]

fit_loader = DataLoader(ImageDataset(fit_paths, fit_labels, augment=True), batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(ImageDataset(val_paths, val_labels), batch_size=64, shuffle=False, num_workers=0)
test_loader = DataLoader(ImageDataset(test_paths), batch_size=64, shuffle=False, num_workers=0)
```

Images already in memory as an array (N, H, W) or (N, H, W, 3):

```python

class ArrayDataset(Dataset):
  def __init__(self, X, labels=None, augment=False):
    self.labels = labels
    self.augment = augment
    X = X.astype(np.float32)
    if (X.max() > 1):
      X = X / 255.0
    if X.ndim == 3:
      X = X[:, None, :, :] # (N, 1, H, W): add the channel
    else:
      X = X.transpose(0, 3, 1, 2)  # (N, H, W, 3) -> (N, 3, H, W)
    self.X = torch.tensor(X)

  def __len__(self):
    return len(self.X)

  def __getitem__(self, i):
    x = self.X[i]
    if self.augment==True:
      x = augment(x)
    if self.labels is None:
      return x
    return x, self.labels[i]
```

num_workers=0 in notebooks: more workers often freeze inside Jupyter.

### 1.3 validation split

```python
from sklearn.model_selection import StratifiedKFold

kf = StratifiedKFold(n_splits=5, random_state=0, shuffle=True)
for fitrows, valrows in kf.split(paths, labels):
  break

fitpaths = [paths[i] for i in fitrows]
fitlabs = [labels[i] for i in fitrows]
valpaths = [paths[i] for i in valrows]
vallabs = [labels[i] for i in valrows]
```
Images from several sources (scanners, cameras, patients, videos): GroupKFold by source, so validation sees new sources like test does.

### 1.4: augmentation

New random changes every epoch, so the model sees more variety. Training data only.

```python
def augment(x): # x: (C, H, W)
  if torch.rand(1).item() < 0.5:
    x = torch.flip(x, dims=[2]) # left-right; dims=[1] would be up-down
  if torch.rand(1).item() < 0.5:
    dy = int(torch.randint(-4, 5, (1,)).item())
    dx = int(torch.randint(-4, 5, (1,)).item())
    x = torch.roll(x, shifts=(dy, dx), dims=(1, 2)) # small shift
  x = x * (0.8 + 0.4 * torch.rand(1).item())      # brightness   
  return x
```

* Only changes that keep the label: no left-right flip for text or digits like 2 and 5, no up-down flip for natural photos.
* With a mask: apply the same flip and shift to the mask.
* With a box [x1, y1, x2, y2] in [0, 1]: a left-right flip becomes [1 - x2, y1, 1 - x1, y2].

## STEP 2: MODEL

| situation | first choice |
|---|---|
| small images (28 to 64 pixels), many labels | small CNN (2.1) |
| photos, a pretrained model given | its features + LogisticRegression (2.D), then fine tune (2.C) |
| image against text, or labels written as words | CLIP (CLIP section) |
| a label per pixel | U-Net (segmentation section) |
| class, box and numbers at once | one model with several outputs (several outputs section) |
| a parameter limit | small CNN, width chosen by counting (2.E) |

### 2.1: small CNN

```python
# CBRM si FDL

class SmallCNN(nn.Module):
  def __init__(self, in_ch=1, K=10, w=32): # K - nr de clase
    super().__init__()
    self.features = nn.Sequential(
      nn.Conv2d(in_ch, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(), nn.MaxPool2d(2),
      nn.Conv2d(w, 2*w, 3, padding=1), nn.BatchNorm2d(2*w), nn.ReLU(), nn.MaxPool2d(2),
      nn.Conv2d(2*w, 4*w, 3, padding=1), nn.BatchNorm2d(4*w), nn.ReLU(),
      nn.AdaptiveAvgPool2d(1)) # (B, 4w, 1, 1) whatever the image size
    self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(4*w, K))

  def forward(self, x):
    return self.head(self.features(x)) # (B, K) raw scores
```

* Conv2d(a, b, 3, padding=1): b filters of size 3 x 3 over a channels; same height and width out.
* MaxPool2d(2): keeps the largest of every 2 x 2 square, halving height and width.
* BatchNorm2d: rescales every channel inside the batch, so training is stable with larger learning rates.
* AdaptiveAvgPool2d(1): average over the whole image, one number per channel.

How to build it:
- One block, repeated: `Conv2d 3x3 (padding=1)` -> `BatchNorm2d` -> `ReLU` -> `MaxPool2d(2)`. Each block halves H and W; double the channels each time (w, 2w, 4w).
- Number of blocks: pool until the image is about 4 to 8 pixels (28: 2 pools, 64: 3 pools). Photos of 224: use a pretrained model instead.
- The end is always `AdaptiveAvgPool2d(1)` -> `Flatten` -> `Dropout` -> `Linear(last channels, K)`; the average pool removes the need to compute the size before `Linear`.
- `in_ch` = 1 for gray, 3 for color. The only real choice is `w`.
- Parameters of a 3x3 conv from a to b channels: `a * b * 9 + b`. Most of them are in the last conv, so halving `w` divides the total by about 4.
- Check shapes with a fake batch:
  x = torch.zeros(2, 1, 28, 28)
  for layer in model.features:
      x = layer(x)
      print(type(layer).__name__, tuple(x.shape))
- After the first run: training accuracy low -> larger `w` or one more block; training high but validation low -> more augmentation, more dropout, smaller `w`; too slow or over the parameter limit -> smaller `w`.

### 2.2: pretrained model from a local file

No downloads at the contest: build the model without weights, then load the given file.

```python
import torchvision

model = torchvision.models.resnet18(weights=None)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))
model.fc = nn.Linear(model.fc.in_features, K) # new last layer for K classes
model = model.to(DEVICE)
```

* weights='DEFAULT' downloads, so it fails offline.
* Other torchvision models: the last layer is model.classifier[-1] (efficientnet, mobilenet) or model.heads.head (vit). print(model) shows it.
* Fine tuning: lr=1e-4 for the whole model, or 1e-3 while only the new layer trains.

### 2.3: features + Logistic Regression / alt model

The fastest strong baseline with a pretrained model: no training of the network at all.

```python
from sklearn.linear_model import LogisticRegression

model.fc = nn.Identity()
model = model.to(DEVICE).eval()

def features(loader):
  out = []
  with torch.no_grad():
    for batch in loader:
      x = batch[0] if isinstance(batch, (list, tuple)) else batch
      out.append(model(x.to(DEVICE)).cpu().numpy())
  return np.concatenate(out)

Ffit = features(fit_loader_noaug)                  # a loader with augment=False and shuffle=False
Fval = features(val_loader)
clf = LogisticRegression(max_iter=2000, C=1.0).fit(Ffit, fit_labels)
print('val accuracy:', clf.score(Fval, val_labels))
```

x = batch[0] if isinstance(batch, (list, tuple)) else batch: a loader with labels gives (images, labels), a test loader gives only images. This line takes the images either way.

Fine tuning should beat this; if it does not, keep this.

### 2.4: freeze, count, fit a parameter limit

```python
for p in model.parameters():
  p.requires_grad = False
for p in model.fc.parameters():
  p.requires_grad = True

def countparams(model):
  total = 0
  for p in model.parameters():
    total += p.numel()
  return total

for w in [4, 8, 16, 32]:
  print(w, countparams(SmallCNN(in_ch=1, K=10, w=w)))
```

## STEP 3: TRAIN

Losses for loss_fn(model, batch):

| output | last layer gives | loss |
|---|---|---|
| one of K classes | K raw scores | `nn.CrossEntropyLoss()(out, y)`, `y` class numbers |
| yes/no, or several yes/no | 1 raw score each | `nn.BCEWithLogitsLoss()(out, y.float())` |
| numbers, box corners | the numbers | `nn.L1Loss()` (robust) or `nn.MSELoss()` |
| a mask | 1 raw score per pixel | BCE + Dice (segmentation section) |
 
```python
ce = nn.CrossEntropyLoss()

def loss_fn(model, batch):
  x, y = batch
  return ce(model(x.to(DEVICE)), y.to(DEVICE))

def score_fn(model, loader):
  nrc = 0
  total = 0
  model.eval()
  with torch.no_grad():
    for x, y in loader:
      pred = model(x.to(DEVICE)).argmax(dim=1).cpu() # alegem clasa cu probabilitate maxima
      nrc += (pred == y).sum().item()
      total += len(y)
  return nrc/total

model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=10, lr=1e-3)
```

* Unbalanced classes: nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)).
* Time one epoch first (deep-learning.md prints it); the whole run must fit in the 15 minutes, including prediction.

## STEP 4: predict 

In acest caz: probabilities, averaged with the flipped image

```python
def predprob(model, loader, flip=True):
  model.eval()
  out = []
  with torch.no_grad():
    for batch in loader:
      x = batch[0] if isinstance(batch, (list, tuple)) else batch
      x = x.to(DEVICE)
      p = torch.softmax(model(x), dim=1)
      if flip:
        pflip = torch.softmax(model(torch.flip(x, dims=[3])), dim=1) # dims=[3] = width in (B, C, H, W)
        p = (p + pflip) / 2
      out.append(p.cpu().numpy())
  return np.concatenate(out)

probs = predprob(model, testloader)
preds = probs.argmax(axis=1)
```

* Use the flip only if the training augmentation used it, and check on validation that it helps.
* Yes/no output: torch.sigmoid(model(x))[:, 0], then tune the threshold on validation (validation.md).
* model.eval() matters: BatchNorm and Dropout behave differently in training.

## TASK TYPES!!

### T.1: Several outputs from one model (class, box, numbers)

One network, one last layer with all outputs side by side; each part gets its own loss. Box [x1, y1, x2, y2] scaled to [0, 1].

```python
model = torchvision.models.resnet18(weights=None)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))
model.fc = nn.Linear(model.fc.in_features, 1+4) # output 0: is there an object; 1..4: its box
model = model.to(DEVICE)

bce = nn.BCEWithLogitsLoss()
l1 = nn.L1Loss()

def loss_ln(model, batch):
  x, has, box = batch
  x = x.to(DEVICE)
  has = has.float().to(DEVICE)
  box = box.float().to(DEVICE)
  out = model(x)
  loss = bce(out[:, 0], has)
  rows = has > 0.5
  if rows.sum() > 0:
    loss += 5 * l1(torch.sigmoid(out[rows, 1:5]), box[rows])
  return loss 
```

* sigmoid keeps the box inside [0, 1]. The weight 5 balances the two losses; print both once and adjust.
* The Dataset returns (x, has, box); its augmentation must flip the box with the image (1.D).
* Flipped copy at test time: flip the predicted box back, [1 - b[2], b[1], 1 - b[0], b[3]], before averaging.
* Several objects per image: image-processing.md (components + boxes), or crops classified with this model.


### T.2: segmentation (a label per pixel)

U-Net: shrink the image to see context, grow it back, and join every level with the same size level on the way down, to keep the details.

```python
def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

class TinyUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, w=16):
        super().__init__()
        self.d1 = block(in_ch, w)
        self.d2 = block(w, 2 * w)
        self.mid = block(2 * w, 4 * w)
        self.up2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, stride=2)
        self.u2 = block(4 * w, 2 * w)
        self.up1 = nn.ConvTranspose2d(2 * w, w, 2, stride=2)
        self.u1 = block(2 * w, w)
        self.out = nn.Conv2d(w, out_ch, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):                           # H and W divisible by 4
        a = self.d1(x)                              # (B, w, H, W)
        b = self.d2(self.pool(a))                   # (B, 2w, H/2, W/2)
        c = self.mid(self.pool(b))                  # (B, 4w, H/4, W/4)
        u = self.u2(torch.cat([self.up2(c), b], dim=1))    # grow, join with b
        u = self.u1(torch.cat([self.up1(u), a], dim=1))    # grow, join with a
        return self.out(u)                          # (B, out_ch, H, W) raw scores per pixel

def dice(pred, mask):                               # pred, mask: (B, 1, H, W) in [0, 1]
    inter = (pred * mask).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + mask.sum(dim=(1, 2, 3))
    return ((2 * inter + 1) / (total + 1)).mean()   # 1 = perfect overlap

bce = nn.BCEWithLogitsLoss()

def loss_fn(model, batch):
    x, mask = batch
    x = x.to(DEVICE)
    mask = mask.float().to(DEVICE)                  # (B, 1, H, W) 0/1
    out = model(x)
    return bce(out, mask) + (1 - dice(torch.sigmoid(out), mask))

def score_fn(model, loader):
    model.eval()
    scores = []
    with torch.no_grad():
        for x, mask in loader:
            x = x.to(DEVICE)
            mask = mask.float().to(DEVICE)
            pred = (torch.sigmoid(model(x)) > 0.5).float()
            scores.append(dice(pred, mask).item())
    return float(np.mean(scores))
```
* ConvTranspose2d(a, b, 2, stride=2) doubles height and width.
* torch.cat([.., ..], dim=1) joins along the channels; that is why u2 takes 4w channels in.
* Several classes per pixel: out_ch=K, nn.CrossEntropyLoss()(out, mask) with mask (B, H, W) class numbers.
* Masks are often just thresholds: try image-processing.md first.

### T.3: Removing noise (image to image)

The network predicts the noise, which is then subtracted; easier to learn than the clean image.

```python
class Denoiser(nn.Module):
    def __init__(self, ch=1, w=32, depth=5):
        super().__init__()
        layers = [nn.Conv2d(ch, w, 3, padding=1), nn.ReLU()]
        for k in range(depth - 2):
            layers += [nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU()]
        layers.append(nn.Conv2d(w, ch, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x - self.net(x)                      # noisy minus predicted noise

mse = nn.MSELoss()

def loss_fn(model, batch):
    noisy, clean = batch
    return mse(model(noisy.to(DEVICE)), clean.to(DEVICE))
```

Baseline to beat: the error of the noisy image itself, and a simple blur (image-processing.md 2.F).

### T.4: CLIP style!!

Zero shot (no training): similarity.md 1e and 3c. With labeled pairs, fine tune: the score of every (image, text) pair should be high for the right texts.

```python
from transformers import CLIPModel, CLIPProcessor

clip = CLIPModel.from_pretrained(MODEL_PATH).to(DEVICE)
proc = CLIPProcessor.from_pretrained(MODEL_PATH)
words = ['a photo of a ' + c for c in class_names]
text_in = proc.tokenizer(words, padding=True, return_tensors='pt').to(DEVICE)

opt = torch.optim.AdamW(clip.parameters(), lr=1e-6)     # very small: large steps destroy what CLIP knows
bce = nn.BCEWithLogitsLoss()
clip.train()
for epoch in range(3):
    for pix, target in loader:                      # pix: (B, 3, 224, 224) from proc; target: (B, K) 0/1
        out = clip(pixel_values=pix.to(DEVICE), **text_in)
        loss = bce(out.logits_per_image, target.float().to(DEVICE))     # (B, K) scores
        opt.zero_grad()
        loss.backward()
        opt.step()
clip.eval()
```

* Images through proc(images=..., return_tensors='pt')['pixel_values'], not load_image: CLIP has its own mean and spread.
* One right class per image: nn.CrossEntropyLoss() with class numbers instead of BCE.
* Compare with zero shot on validation before and after.

### T.5: images from new sources

Train on some scanners or cameras, test on others:
* Validate one source at a time: GroupKFold by source (1.C), print the score per source.
* Normalize each image on its own (image-processing.md 1.D) in load_image.
* Stronger brightness and contrast augmentation (1.D), and blur.

### T.6: Video

Sample a few frames, run the image model on each, average.

```python
import cv2

def video_frames(path, n=8, size=224):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * total / n))
        ok, frame = cap.read()                      # (H, W, 3) uint8, BGR order
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (size, size)).astype(np.float32) / 255.0
        x = frame.transpose(2, 0, 1)
        for c in range(3):
            x[c] = (x[c] - MEAN[c]) / STD[c]
        frames.append(x)
    cap.release()
    return torch.tensor(np.array(frames))           # (n, 3, size, size)

def video_features(path):                           # model: features only (2.D)
    with torch.no_grad():
        f = model(video_frames(path).to(DEVICE))    # (n, d)
    return torch.cat([f.mean(dim=0), f.std(dim=0)]).cpu().numpy()       # (2d,): average and change over time
```

Then LogisticRegression on video_features. Motion matters (an action, a direction): add the difference between consecutive frame features.

How `video_frames` works:
- `n` = how many frames to take, `k` = which of them (0 to n-1), `total` = frames in the video. `k * total / n` spreads the picks evenly: 300 frames, n = 8 -> frames 0, 37, 75, 112, 150, 187, 225, 262. `int` because frame numbers are whole.
- `cv2.VideoCapture(path)`: opens the video and gives a reader (`cap`); frames are read one at a time, not loaded all at once.
- `cap.get(cv2.CAP_PROP_FRAME_COUNT)`: asks the reader a property of the video, here the number of frames (a float, so `int`). Others: `CAP_PROP_FPS`, `CAP_PROP_FRAME_WIDTH`.
- `cap.set(cv2.CAP_PROP_POS_FRAMES, p)`: moves the reader to frame p.
- `ok, frame = cap.read()`: reads the current frame and moves one forward. `ok` is False at the end or on a broken frame (skipped); `frame` is `(H, W, 3)` uint8.
- `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`: OpenCV stores blue, green, red; models expect red, green, blue.
- `cv2.resize(frame, (size, size))`: the size the model expects; takes (width, height), the opposite of numpy. Non-square frames get stretched.
- `cap.release()`: closes the file; without it, files stay open across many videos.
- Fewer frames than n, or the same frame repeated: the format does not support jumping; read all frames in order and keep every step-th one instead.


## VALIDATION

* One score function per task (accuracy, Dice, mean IoU from image-processing.md), the same one fit uses.
* Split by source when test comes from new sources (1.C).
* Baselines first: the most common class, then 2.D. A fine tuned model that does not beat 2.D is broken or overfitting.

!! Look at the worst images (Wrong labels, near duplicates and one confusing class usually show up here.):

```python
import matplotlib.pyplot as plt

probs = predprob(model, val_loader, flip=False)
conf_true = probs[np.arange(len(val_labels)), val_labels]           # probability given to the right class
worst = np.argsort(conf_true)[:12]
fig, axes = plt.subplots(2, 6, figsize=(16, 6))
axes = axes.flatten()
for k in range(12):
    i = worst[k]
    axes[k].imshow(Image.open(val_paths[i]))
    axes[k].set_title(f'true {val_labels[i]} pred {probs[i].argmax()}')
    axes[k].axis('off')
plt.show()
```

## TRAPS

- `(H, W, 3)` numpy order given to torch, which wants `(3, H, W)`.
- A pretrained model fed images without its mean and spread, or with a different size than it was trained on.
- `weights='DEFAULT'` or `from_pretrained('model-name')`: downloads, fails offline. Load from the given path.
- `model.eval()` forgotten before predicting.
- Augmentation applied to validation or test.
- A flip that changes the label (text, digits, left/right classes), or a box not flipped with the image.
- Near duplicate images (frames of one video, crops of one photo) on both sides of the split: use `GroupKFold`.
- CLIP fine tuned with a normal learning rate: it forgets everything in one epoch.
- Batch too large for the GPU memory: halve `batch_size`.
- Validation stuck at chance for several epochs while the training loss falls: on small data the BatchNorm averages used in `eval()` lag behind. Train a few more epochs before deciding the model is broken.

## CODE EXAMPLES

### template 1: fine tune a pretrained classifier

```python
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold

# paths, labels (ints 0..K-1), test_paths; load_image, ImageDataset, augment, predprob from above
K = len(set(labels))
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(paths, labels):
    break
fit_ds = ImageDataset([paths[i] for i in fit_rows], [labels[i] for i in fit_rows], size=224, augment=True)
val_ds = ImageDataset([paths[i] for i in val_rows], [labels[i] for i in val_rows], size=224)
fit_loader = DataLoader(fit_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
test_loader = DataLoader(ImageDataset(test_paths, size=224), batch_size=64, shuffle=False, num_workers=0)

model = torchvision.models.resnet18(weights=None)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location='cpu'))
model.fc = nn.Linear(model.fc.in_features, K)
model = model.to(DEVICE)

ce = nn.CrossEntropyLoss()

def loss_fn(model, batch):
    x, y = batch
    return ce(model(x.to(DEVICE)), y.to(DEVICE))

def score_fn(model, loader):
    p = predprob(model, loader, flip=False)
    y = np.array(loader.dataset.labels)
    return float((p.argmax(axis=1) == y).mean())

model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=6, lr=1e-4)
print('val, flipped copies:', (predprob(model, val_loader).argmax(axis=1) == np.array(val_ds.labels)).mean())
pred = predprob(model, test_loader).argmax(axis=1)
```

### template 2: small CNN under a parameter limit

```python
# X (N, H, W) images in memory, y (N,) ints; X_test; LIMIT = allowed parameters
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(X, y):
    break
fit_loader = DataLoader(ArrayDataset(X[fit_rows], y[fit_rows], augment=True), batch_size=64, shuffle=True)
val_loader = DataLoader(ArrayDataset(X[val_rows], y[val_rows]), batch_size=256, shuffle=False)
test_loader = DataLoader(ArrayDataset(X_test), batch_size=256, shuffle=False)

w = 4
while countparams(SmallCNN(in_ch=1, K=K, w=w + 2)) <= LIMIT:
    w += 2
model = SmallCNN(in_ch=1, K=K, w=w).to(DEVICE)
print('width', w, 'parameters', countparams(model))

def score_fn(model, loader):
    p = predprob(model, loader, flip=False)
    return float((p.argmax(axis=1) == loader.dataset.labels).mean())

model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=15, lr=1e-3)     # loss_fn as in template 1
pred = predprob(model, test_loader, flip=False).argmax(axis=1)
```

### template 3: segmentation

```python
class MaskDataset(Dataset):                         # X (N, H, W, 3) uint8, M (N, H, W) 0/1
    def __init__(self, X, M=None, augment=False):
        self.X = torch.tensor(X.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
        self.M = None if M is None else torch.tensor(M[:, None, :, :].astype(np.float32))
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i]
        if self.M is None:
            return x
        m = self.M[i]
        if self.augment and torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
            m = torch.flip(m, dims=[2])             # the mask moves with the image
        return x, m

from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(X):
    break
fit_loader = DataLoader(MaskDataset(X[fit_rows], M[fit_rows], augment=True), batch_size=16, shuffle=True)
val_loader = DataLoader(MaskDataset(X[val_rows], M[val_rows]), batch_size=32, shuffle=False)

model = TinyUNet(in_ch=3, out_ch=1, w=16).to(DEVICE)
model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=20, lr=1e-3)      # loss_fn, score_fn: segmentation section

model.eval()
masks = []
with torch.no_grad():
    for x in DataLoader(MaskDataset(X_test), batch_size=32):
        masks.append((torch.sigmoid(model(x.to(DEVICE))) > 0.5).cpu().numpy()[:, 0])
masks = np.concatenate(masks)                       # (N_test, H, W) 0/1
```


