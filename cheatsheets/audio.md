# AUDIO!!

Use this when the input is sound: classify clips (word, sound, speaker), transcribe speech, or clean a signal. Frequency features, windows, DTW, shifts between signals: timeseries.md. A small CNN: cv.md. Text after transcription: nlp.md. Grouping speakers: unsupervised.md.

## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. LOAD | file to float array, one channel, one sample rate, one length | `x` |
| 2. REPRESENT | spectrum, spectrogram, log-mel, MFCC | `(n_mels, frames)` images |
| 3. CLIP FEATURES | one row of numbers per clip | `X` `(N, d)` |
| 4. MODEL | classifier on `X`, CNN on log-mel, or a pretrained speech model | trained model |
| 5. PREDICT | same loading and features for test, predict, write the file | submission |

## STEP 1: LOAD

```python
import numpy as np
from scipy.io import wavfile

def loadwav(path):
  sr, x = wavfile.read(path)
  if (x.dtype == np.int16):
    x = x.astype(np.float32) / (2**15)
  if (x.dtype == np.int32):
    x = x.astype(np.float32) / (2**31)
  if (x.dtype == np.uint8):
    x = (x.astype(np.float32) - (2**7)) / (2**15)
  if x.ndim == 2:
    x = x.mean(axis=1)
  return sr, x
```

Same sample rate for every clip (a model trained at 16000 gets wrong frequencies at 44100):

```python
import torch
import torchaudio

TGTSR = 16000

def resample(x, sr):
  if sr == TGTSR:
    return x
  t = torch.tensor(x).unsqueeze(0)
  return torchaudio.functional.resample(t, sr, TGT)[0].numpy()
```

Same length for every clip (needed for CNN batches and fixed size features):

```python
def fixlength(x, n):
  if (len(x) >= n):
    return x[:n]
  out = np.zeros(n, dtype=np.float32)
  out[:len(x)] = x
  return out
```

Choose n from the clip lengths: np.percentile([len(w) for w in waves], 95).

Look and listen:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(14, 3))
plt.plot(np.arange(len(x))/sr, x)
plt.show()
```

## STEP 2: represent

### 2.1: spectrum of a whole clip, filters

Which frequencies are present overall; removing a band. The rest of FFT features: timeseries.md 3.C.

```python
X = np.fft.rfft(x)
freqs = np.fft.rfftfreq(len(x), d=1.0/sr)
plt.plot(freqs, np.abs(X))
plt.show()

def lowpass(x, sr, cutoff):
  X = np.fft.rfft(x)
  freqs = np.fft.rfftfreq(len(x), d=1.0/sr)
  for i in range(len(freqs)):
    if freqs[i] > cutoff:
      X[i] = 0
  return np.fft.irfft(X, len(x)).astype(np.float32)
```

High pass: zero the frequencies below the cutoff. Noise at one known frequency (hum at 50 Hz): zero a narrow band around it.

### 2.2: spectrogram, log-mel, MFCC

A spectrogram is the spectrum of many short overlapping pieces, so frequencies are seen over time. Mel bins are spaced like human hearing; log makes quiet and loud parts comparable. MFCC compresses the log-mel into a few numbers per frame.

```python
N_FFT = 400                                         # 25 ms pieces at 16000
HOP = 160                                           # a new piece every 10 ms

mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=TARGET_SR, n_fft=N_FFT, hop_length=HOP, n_mels=64)
mfcc_tf = torchaudio.transforms.MFCC(sample_rate=TARGET_SR, n_mfcc=20,
                                     melkwargs={'n_fft': N_FFT, 'hop_length': HOP, 'n_mels': 64})

def log_mel(x):
    m = mel_tf(torch.tensor(x))                     # (64, frames)
    return torch.log(m + 1e-6).numpy()

def mfcc(x):
    return mfcc_tf(torch.tensor(x)).numpy()         # (20, frames)

plt.imshow(log_mel(x), aspect='auto', origin='lower')   # low frequencies at the bottom
plt.show()
```

Frames = 1 + samples // HOP: one second at 16000 is about 100 frames.

## STEP 3: CLIP FEATURES

One row per clip: for each MFCC (or log-mel) row, its mean and spread over time.

```python
def clip_features(x):
    m = mfcc(x)                                     # (20, frames)
    d = np.diff(m, axis=1)                          # change from frame to frame
    return np.concatenate([m.mean(axis=1), m.std(axis=1), d.std(axis=1),
                           [np.sqrt(np.mean(x ** 2)), len(x) / TARGET_SR]])    # loudness, duration

X = np.array([clip_features(w) for w in waves])    # (N, 62)
```

Signals with one repeating pattern (machines, heartbeats): add the band energies of timeseries.md 3.C on x.

## STEP 4: model

### 4.1: classifier on clip features

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

lr_model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000))
gb_model = make_pipeline(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05))
```

Validate both with evaluate and grouped folds (Validation section). Smaller steps with more trees usually give a slightly better and more stable model, at the cost of time. 300 trees at 0.05 learns a bit more in total than the default 100 at 0.1, in smaller steps. On a few thousand rows it still runs in seconds.

### 4.2: small CNN on log mel

The log-mel is a one channel image (1, 64, frames); the SmallCNN of cv.md 2.B works unchanged with in_ch=1.

```python
from torch.utils.data import Dataset, DataLoader

class MelDataset(Dataset):
    def __init__(self, waves, labels=None, n=TARGET_SR, augment=False):
        self.M = []
        for w in waves:
            self.M.append(log_mel(fix_length(w, n)))
        self.M = np.array(self.M)                   # (N, 64, frames)
        self.mean = self.M.mean()
        self.std = self.M.std()
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.M)

    def __getitem__(self, i):
        m = torch.tensor((self.M[i] - self.mean) / self.std, dtype=torch.float32).unsqueeze(0)    # (1, 64, frames)
        if self.augment:
            MAX_SHIFT = 10                                  # frames; 10 frames = 0.1 s with HOP 160 at 16000
            shift = int(torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (1,)).item())    # upper bound excluded
            m = torch.roll(m, shifts=shift, dims=2)         # move in time
            BAND = 8                                        # mel rows hidden, out of 64
            f0 = int(torch.randint(0, 64 - BAND + 1, (1,)).item())                # band stays inside the 64 rows
            m[:, f0:f0 + BAND, :] = 0                       # 0 = the average value after normalization
        if self.labels is None:
            return m
        return m, int(self.labels[i])
```
The test set should use the mean and spread of the training set: pass them in, or normalize every clip by itself.

Augmentation: shifts in time and hidden frequency bands keep the label; flipping in time does not (speech backwards is not the same word).

### 4.3: pretrained speech models (from the given folder)

One vector per clip from an encoder (wav2vec2, HuBERT, WavLM), then 4.A on the vectors

```python
from transformers import AutoFeatureExtractor, AutoModel

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
fe = AutoFeatureExtractor.from_pretrained(MODEL_PATH)
enc = AutoModel.from_pretrained(MODEL_PATH).to(DEVICE).eval()

def clip_embedding(x):                              # x at fe.sampling_rate (usually 16000)
    inp = fe(x, sampling_rate=fe.sampling_rate, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        h = enc(**inp).last_hidden_state[0]         # (frames, d): one vector per 20 ms
    return torch.cat([h.mean(dim=0), h.std(dim=0)]).cpu().numpy()

E = np.array([clip_embedding(w) for w in waves])   # (N, 2d)
```
Speaker identity: these vectors often separate speakers well; middle layers sometimes better than the last (enc(**inp, output_hidden_states=True).hidden_states[k]).

Speech to text (Whisper):

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration

proc = WhisperProcessor.from_pretrained(MODEL_PATH)
asr = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(DEVICE).eval()

def transcribe(waves, bs=8):                        # every x at 16000, at most 30 seconds
    texts = []
    for s in range(0, len(waves), bs):
        inp = proc(waves[s:s + bs], sampling_rate=16000, return_tensors='pt')
        with torch.no_grad():
            ids = asr.generate(inp['input_features'].to(DEVICE), max_new_tokens=100)
        texts += proc.batch_decode(ids, skip_special_tokens=True)
    return [t.strip() for t in texts]
```
* The transcripts become a text task: nlp.md (classify), similarity.md (match), edit distance (similarity.md 2c).
* Language known: asr.generate(..., language='en', task='transcribe') avoids wrong language guesses.
* Longer than 30 seconds: cut into 30 second pieces and join the texts.

## STEP 5: predict

The test clips go through exactly the same steps as train: same loading, same sample rate, same length, same features, same scaler.

```python
import pandas as pd

def prepare(paths, n=None):
    out = []
    for p in paths:
        sr, x = load_wav(p)
        x = resample(x, sr)
        if n is not None:
            x = fix_length(x, n)
        out.append(x)
    return out

test_waves = prepare(test['path'])
X_test = np.array([clip_features(w) for w in test_waves])
model.fit(X, y)                                     # final model on all training clips
pred = model.predict(X_test)
sub = pd.DataFrame({'id': test['id'], 'label': pred})
print(sub['label'].value_counts(normalize=True))   # compare with the training shares
sub.to_csv('submission.csv', index=False)
```

CNN (4.B): MelDataset(test_waves) with the training mean and spread, then the predict_probs of cv.md 4.A without the flip.

## VALIDATION

* Split by speaker or recording (GroupKFold), never by random clips: clips of one voice on both sides give a score that collapses on new speakers.
* Test from new microphones or rooms: one group per microphone or room, like cv.md new sources.
* Baselines: most common class, then 4.A on MFCC features. A CNN or pretrained model must beat that.
* Listen to 5 wrong clips: silence, clipping, a different language or two speakers explain most errors.

## TRAPS

* int16 values not divided by 2 ** 15: features 30000 times too large, models still "work" but badly.
* Clips at different sample rates: the same sound lands on different mel bins.
* Stereo files: x.ndim == 2, average the channels.
* Clips cut to a length shorter than the sound: the end is lost; pad instead.
* librosa is not installed at the contest: torchaudio and numpy only.
* Normalizing test with its own mean and spread when train used another.
* Random folds with one speaker on both sides.
* Whisper given audio not at 16000: it does not check, it just transcribes badly.
* CNN on very few clips (under ~100): good in training, near chance on validation, because BatchNorm statistics in eval() are unreliable. Use template 1 there.

## CODE EXAMPLES

### Template 1: MFCC features + classifier (5 minutes)

```python
import numpy as np
import pandas as pd

waves = prepare(train['path'])                      # load, mono, 16000
X = pd.DataFrame([clip_features(w) for w in waves])
y = pd.Series(train['label'].values)
groups = train['speaker'].values                    # or recording id; no groups: StratifiedKFold

evaluate(lr_model, X, y, GroupedKF(5, groups), accuracy)
evaluate(gb_model, X, y, GroupedKF(5, groups), accuracy)

model = gb_model                                    # the better one
model.fit(X, y)
X_test = pd.DataFrame([clip_features(w) for w in prepare(test['path'])])
pred = model.predict(X_test)
pd.DataFrame({'id': test['id'], 'label': pred}).to_csv('submission.csv', index=False)
```

### log-mel + small CNN

```python
from sklearn.model_selection import GroupKFold

classes = sorted(set(train['label']))
y_id = np.array([classes.index(c) for c in train['label']])
N_SAMPLES = int(np.percentile([len(w) for w in waves], 95))

for fit_rows, val_rows in GroupKFold(n_splits=5).split(waves, y_id, groups=groups):
    break
fit_ds = MelDataset([waves[i] for i in fit_rows], y_id[fit_rows], n=N_SAMPLES, augment=True)
val_ds = MelDataset([waves[i] for i in val_rows], y_id[val_rows], n=N_SAMPLES)
val_ds.mean = fit_ds.mean                           # training statistics everywhere
val_ds.std = fit_ds.std
fit_loader = DataLoader(fit_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

model = SmallCNN(in_ch=1, K=len(classes), w=32).to(DEVICE)     # cv.md 2.B
ce = torch.nn.CrossEntropyLoss()

def loss_fn(model, batch):
    m, yb = batch
    return ce(model(m.to(DEVICE)), yb.to(DEVICE))

def score_fn(model, loader):
    p = predict_probs(model, loader, flip=False)                # cv.md 4.A
    truth = np.array([loader.dataset.labels[i] for i in range(len(loader.dataset))])
    return float((p.argmax(axis=1) == truth).mean())

model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=15, lr=1e-3)

test_ds = MelDataset(prepare(test['path']), n=N_SAMPLES)
test_ds.mean = fit_ds.mean
test_ds.std = fit_ds.std
pred = predict_probs(model, DataLoader(test_ds, batch_size=64), flip=False).argmax(axis=1)
pd.DataFrame({'id': test['id'], 'label': [classes[p] for p in pred]}).to_csv('submission.csv', index=False)
```


