# NLP!!

Use this when the input is text and train has labels: classify texts, predict a number, label every word, or rewrite text. Search, matching, labels from descriptions: similarity.md. Clustering texts: unsupervised.md. Prompting or adapting a given chat model: llm.md.


## Pipeline
 
| step | what happens | result |
|---|---|---|
| 1. LOOK | lengths, classes, duplicates, odd tokens | what kind of text task this is |
| 2. CLEAN | fix missing texts, normalize what hides the signal | `texts` |
| 3. VECTORS | every text becomes numbers | `X` sparse `(N, V)` or dense `(N, d)` |
| 4. MODEL | a classifier or regressor on `X`, or a fine tuned encoder | predictions |
| 5. OUTPUT | labels back to names, submission | the file |
 
The baseline is almost always TF-IDF with LogisticRegression (template 1). It takes minutes and is hard to beat by much.

## STEP 1: LOOK

```python
import pandas as pd
import numpy as np

train['text'] = train['text'].fillna('').astype('str')
test['text'] = test['text'].fillna('').astype('str')

print(train['label'].value_counts())

# cuvinte pe text
print(train['text'].str.split().str.len().describe())

for c in train['label'].unique():
  rows = train['text'][train['label']==c]
  for i in range(min(3, len(rows))):
    print(c, rows.iloc[i][:200])

trainwords = set()
for t in train['text']:
  words = t.split()
  for w in words:
    trainwords.add(w)

testwords = set()
for t in test['text']:
  words = t.split()
  for w in words:
    testwords.add(w)

seen = 0
total = 0
for t in test['text']:
  for w in t.split():
    total += 1
    if w in trainwords:
      seen += 1

print('test words seen in train:', round(seen / max(total, 1), 3))   # low = new vocabulary, use characters
```

What to read from it:
- The label depends on what the text says (topic, sentiment, intent) or on how it is written (author, dialect, human vs AI, native vs not).
- Words are real, or invented, scrambled, coded (few test words seen in train).
- Short texts (tweets, titles) or long documents (over 512 tokens for an encoder).

Transformam din labels in numere si inapoi:
```python
classes = sorted(train['label'].unique())
cid = {}
for i in range(len(classes)):
  cid[classes[i]] = i
y = np.array([cid[c] for c in train['label']]) # (N, )
# back: classes[pred_id]
```

## STEP 2: CLEAN

TF-IDF on words already lowercases and drops punctuation, so cleaning changes little there. Clean only what hides the signal:

```python
import re

def clean(t):
    t = t.lower()
    t = re.sub(r'https?://\S+', ' URL ', t)          # every link becomes one token
    t = re.sub(r'\d+', ' NUM ', t)                  # every number becomes one token
    t = re.sub(r'\s+', ' ', t)
    return t.strip()
```

Style tasks: do not clean. Capitals, punctuation, spelling and digits are the signal.

Special tokens in the data ($NE$, <user>): keep them whole; check that the tokenizer does not split them.

## STEP 3: vectors

### 3.1: TF-IDF on words <-- what the text says

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_train = vec.fit_transform(train['text'])
X_test = vec.transform(test['text'])
words = vec.get_feature_names_out()
```

### 3.2: TF-IDF on characters (how the text is written, invented words)

```python
vec_ch = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False)
```

Pieces of 2 to 5 letters inside words. Catches spelling, endings, punctuation habits, and words never seen in train.

### 3.3: Word2Vec trained on the given text

For invented or coded words that no pretrained model knows. Fit on all text, train and test (no labels used).

```python
from gensim.models import Word2Vec

sentences = [t for t in list(train['text']) + list(test['text'])]
w2v = Word2Vec(sentences, vector_size=100, window=3, sg=0, min_count=2, epochs=30, seed=0, workers=1)

def textvec(t):
  vecs = []
  for w in t.split():
    if w in w2v.wv:
      vecs.append(w2v.wv[w])
  if len(vecs)==0:
      vecs = np.zeros(w2v.vector_size)
  return np.mean(vecs, axis=0)

E_train = np.array([textvec(t) for t in train['text']])
```

w2v.wv.most_similar('word') shows whether the vectors make sense.
- sg=1 (skip-gram): every word predicts its neighbors. Better for rare words, slower. Default choice for small contest data and invented words.
- sg=0 (CBOW, the default): the neighbors, averaged, predict the word. Faster, but rare words get lost in the average. For large text with common words.


### 3.4: embeddings from a given model

Sentence model or plain encoder: similarity.md step 1 (blocks 1b and 1c). Then LogisticRegression on them. Usually below TF-IDF on topic tasks with enough data, above it with few labels.

### 3.5: style features

```python
def textfeats(t):
  words = t.split()
  nrcuv = len(words)
  nrdigits = 0
  nrsemne = 0
  nrcaps = 0
  for ch in t:
    if ch.isupper():
      nrcaps += 1
    if ch.isdigit():
      nrdigits += 1
    if ch in '?!/,:;':
      nrsemne += 1
  return len(t), len(t) / max(nrcuv, 1), nrcuv, nrdigits, nrsemne, nrcaps

Ftrain = np.array([textfeats(t) for t in train['text']])
```

Dupa aceea dam average la probs de la 2 modele, unul pt tfidf celallat pt style:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

F_train = np.array([textfeats(t) for t in train['text']])     # (N, 7)
F_test = np.array([textfeats(t) for t in test['text']])

m_text = LogisticRegression(C=10, max_iter=2000).fit(X_train, y)   # X_train: TF-IDF from 3.A
m_feat = HistGradientBoostingClassifier().fit(F_train, y)          # trees: no scaling needed
p = 0.5 * m_text.predict_proba(X_test) + 0.5 * m_feat.predict_proba(F_test)
pred = p.argmax(axis=1)
```

## STEP 4: MODEL

### 4.1: logistic regression on tf idf 

```python
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

def macrof1(preds, refs):
  return f1_score(preds, refs, average='macro')

kf = StratifiedKFold(n_splits=5, random_state=0, shuffle=True)
for C in [1, 10, 100]:
  model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(C=C, max_iter=2000))
  print('C = ')
  evaluate(model, train['text'], pd.Series(y), kf, macrof1)
```

A Pipeline fits the vectorizer inside every fold, so evaluate works unchanged.

Sparse TF-IDF needs a larger C (C=10) than dense features (C=1).

Unbalanced classes: class_weight='balanced'.

### 4.2: averaging 2 models

Words and characters see different things; averaging their probabilities usually adds a little.

```python
mwords = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(C=10, max_iter=2000)).fit(train['text'], y)
mchars = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                      LogisticRegression(C=10, max_iter=2000)).fit(train['text'], y)
p = 0.5 * mwords.predict_proba(test['text']) + 0.5 * mchars.predict_proba(test['text'])
pred = p.argmax(axis=1)
```

Choose the weight on validation: the same evaluate with a small class whose predict averages the two.

### 4.3: a number from text (ex varsta, rating, and so on)

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

kf = KFold(n_splits=5, shuffle=True, random_state=0)
for alpha in [0.3, 1, 3, 10]:
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), Ridge(alpha=alpha))
    print('alpha =', alpha)
    evaluate(model, train['text'], train['target'], kf, mean_absolute_error)
```

Style features (3.E) often matter more here (length for reading time, for example): try them with HistGradientBoostingRegressor too.

larger alpha means smaller weights, a simpler model, less memorising, while smaller alpha means the model follows train more closely

### 4.4: finetune a given encoder

Usually the strongest model with a few thousand labeled texts, if the time limit allows. Try tfidf+logistic regression first.

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MAXLEN = 128
DEVICE = 'mps'
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=K, ignore_mismatched_sizes=True).to(DEVICE)

def makeloader(texts, pairs, shuffle, bs=16):
  pairs = [(texts[i], int(labels[i])) for i in range(len(texts))]
  return DataLoader(pairs, batch_size=bs, shuffle=shuffle)

def lossfn(model, batch):
  texts, labels = batch
  labels = labels.to(DEVICE)
  enc = tok(list(texts), padding=True, truncation=True, max_length=MAXLEN, return_tensors='pt').to(DEVICE)
  return model(**enc, labels=labels).loss

def predlogits(model, texts, bs=64):
  model.eval()
  out = []
  with torch.no_grad():
    for s in range(0, len(texts), bs):
      enc = tok(list(texts[s:s+bs]), padding=True, truncation=True, max_length=MAXLEN, return_tensors='pt').to(DEVICE)
      out.append(model(**enc).logits.float().cpu().numpy())
  return np.concatenate(out)

def scorefn(model, loader):
  texts = []
  labels = []
  for pair in loader.dataset:
    texts.append(pair[0])
    labels.append(pair[1])
  preds = predlogits(model, texts, bs=64).argmax(axis=1)
  return f1_score(labels, preds, average='macro')

fit_loader = make_loader(fit_texts, fit_y, shuffle=True)
val_loader = make_loader(val_texts, val_y, shuffle=False)

model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=3, lr=2e-5)
pred = predict_logits(model, list(test['text'])).argmax(axis=1)
```

* ignore_mismatched_sizes=True: the folder may already have a last layer for another number of classes; it gets replaced.
* lr=2e-5: encoders forget what they know with larger steps.
* MAXLEN: look at the token lengths of 100 texts; 128 covers most short texts. Longer texts: keep the start, or the start and the end.
* Time one epoch on a T4 before running three.

## PECULIAR TASK TYPES

### PC.1: A label per word (names, places, error spans)

Data: sentences = list of word lists, tags = list of label lists of the same lengths.

collate_fn=lambda b: b keeps the batch as a plain list, since word lists have different lengths. Score per word on validation with predict_tags.

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

tagset = set()
for st in tags:
  for t in st:
    tagset.add(t)
tagnames = sorted(tagset)
tag2id = {t:s for s, t in enumerate(tagnames)}

model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH, num_labels=len(tagnames), ignore_mismatched_sizes=True).to(DEVICE)
tok = AutoTokenizer.from_pretrained(MODEL_PATH)


def align(sentwords, senttags):
  enc = tok(sentwords, is_split_into_words=True, truncation=True, max_length=MAXLEN)
  labels = []
  prev = None
  for wid in enc.word_ids():
    if wid is None:
      labels.append(-100)
    elif wid != prev:
      labels.append(tag2id[senttags[wid]])
    else:
      labels.append(-100)
    prev = wid
  return enc['input_ids'], labels

def taglossfn(model, batch):
  idslist = []
  lablist = []
  for sentwords, senttags in batch:
    ids, labs = align(sentwords, senttags)
    idslist.append(ids)
    lablist.append(labs)
  L = max(len(ids) for ids in idslist)
  idst = torch.full((len(batch), L), tok.pad_token_id)
  labt = torch.full((len(batch), L), -100)
  attt = torch.zeros((len(batch), L))
  for i in range(len(batch)):
    n = len(idslist[i])
    idst[i, :n] = torch.tensor(idslist[i])
    labt[i, :n] = torch.tensor(lablist[i])
    attt[i, :n] = 1
  idst = idst.to(DEVICE)
  labt = labt.to(DEVICE)
  attt = attt.to(DEVICE)
  return model(input_ids=idst, attention_mask=attt, labels=labt).loss

def predtags(model, sentwords):
  model.eval()
  enc = tok(sentwords, is_split_into_words=True, truncation=True, max_length=MAXLEN, return_tensors='pt').to(DEVICE) # punem to device cand e transmis pt model
  with torch.no_grad():
    pred = model(**enc).logits[0].argmax(dim=-1).cpu().numpy() # logits[0] pentru ca modelul lucreaza cu batchuri
  out = ['O'] * len(words_s)
  prev = None
  for k, w in enc.word_ids():
    if wid is not None and wid != prev:
      out[wid] = tagnames[pred[k]]
    prev = wid
  return out

loader = DataLoader(list(zip(fitsents, fittags)), batch_size=16, shuffle=True, collate_fn = lambda b: b)
```

### PT.2: Text to text (correction, translation, simplification)

A given seq2seq model (T5, BART). Baseline to beat: return the input unchanged.

```python
from transformers import AutoModelForSeq2SeqLM

model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(DEVICE)
tok = AutoTokenizer.from_pretrained(MODEL_PATH)

PROMPT = 'grammar: '

def rewrite(texts, bs=16, beams=4):
  outs = []
  model.eval()
  for s in range(0, len(texts), bs):
    textin = [PROMPT + t for t in texts[s:s+bs]]
    enc = tok(textin, max_length=MAXLEN, truncation=True, padding=True, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
      ids = model.generate(**enc, max_new_tokens=128, num_beams=beams)
    outs += tok.batch_decode(ids, skip_special_tokens=True)
  return outs

def s2slossfn(model, batch):
  src, tgt = batch
  enc = tok([PROMPT + s for s in src], padding=True, max_length=MAXLEN, truncation=True, return_tensors='pt').to(DEVICE)
  lab = tok(list(tgt), padding=True, truncation=True, max_length=MAXLEN, return_tensors='pt')['input_ids'].to(DEVICE)
  lab[lab == tok.pad_token_id] = -100
  return model(**enc, labels=lab).loss
```

Fine tune with fit(..., s2s_loss_fn, score_fn, lr=3e-4); score_fn runs rewrite on validation and applies the task metric.

Keep the input when the model changes it too much (the model sometimes rewrites correct sentences):

```python
from difflib import SequenceMatcher

final = []
for original, new in zip(testtexts, rewritten):
  if SequenceMatcher(None, original, new).ratio() < 0.6:  # 1.0 = identical; 0.6 chosen on validation
    final.append(original)
  else:
    final.append(new)
```

## STEP 5: OUTPUT

```python
sub = pd.DataFrame({
  "id": test['id'],
  "label": [classes[p] for p in pred]
})
print(sub['label'].value_counts(normalize=True))   # compare with the train shares
sub.to_csv('submission.csv', index=False)
```

## VALIDATION

* StratifiedKFold for classes, KFold for numbers, GroupKFold when several texts share an author, document, speaker or sentence.
* The vectorizer is fit inside every fold: a Pipeline does it for you.
* Allowed: fitting steps that use no labels (TF-IDF vocabulary, Word2Vec) on train + test. Then do the same inside the folds, so validation matches the final run.
* The metric exactly as in the statement: f1_score defaults to binary; pass average='macro' or 'weighted'.
* Encoders: one split (the first fold), not five; too slow otherwise.
* Look at the errors: 20 wrong validation texts with their true and predicted class. Wrong labels and one confused pair of classes show up quickly.

## TRAPS
* Missing texts become the string 'nan' after astype(str): fillna('') first.
* Lowercasing or removing punctuation on a style task.
* LogisticRegression with the default C=1 on TF-IDF: too weak; try 10.
* TF-IDF fit on all texts before splitting, then evaluated: leakage only if labels were used; but fit it the same way in validation and in the final model.
* Encoder with a large learning rate (1e-3): loss stuck, predictions all one class.
* max_length too short: long texts lose the part with the answer.
* Word labels compared per piece instead of per word.
* Texts with no known Word2Vec words become zero vectors: count them.

## CODE EXAMPLES

### template 1: TF-IDF baseline (5 minutes)

```python
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

train['text'] = train['text'].fillna('').astype(str)
test['text'] = test['text'].fillna('').astype(str)
classes = sorted(train['label'].unique())
class_to_id = {c: i for i, c in enumerate(classes)}
y = pd.Series([class_to_id[c] for c in train['label']])

def macro_f1(preds, truth):
    return f1_score(truth, preds, average='macro')

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
words_model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                            LogisticRegression(C=10, max_iter=2000))
chars_model = make_pipeline(TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                            LogisticRegression(C=10, max_iter=2000))
evaluate(words_model, train['text'], y, kf, macro_f1)
evaluate(chars_model, train['text'], y, kf, macro_f1)

best = words_model                                  # the better of the two
best.fit(train['text'], y)
pred = best.predict(test['text'])
sub = pd.DataFrame({'id': test['id'], 'label': [classes[p] for p in pred]})
sub.to_csv('submission.csv', index=False)
```

### template 2: fine tune an encoder, compared with the baseline

```python
from sklearn.model_selection import StratifiedKFold

texts = list(train['text'])
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
for fit_rows, val_rows in kf.split(texts, y):
    break
fit_texts = [texts[i] for i in fit_rows]
val_texts = [texts[i] for i in val_rows]
fit_y = np.array(y)[fit_rows]
val_y = np.array(y)[val_rows]

baseline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=10, max_iter=2000)).fit(fit_texts, fit_y)
print('baseline:', round(f1_score(val_y, baseline.predict(val_texts), average='macro'), 4))

# 4.D: tok, model, make_loader, loss_fn, predict_logits, score_fn
fit_loader = make_loader(fit_texts, fit_y, shuffle=True)
val_loader = make_loader(val_texts, val_y, shuffle=False)
model = fit(model, fit_loader, val_loader, loss_fn, score_fn, epochs=3, lr=2e-5)

logits = predict_logits(model, list(test['text']))
pred = logits.argmax(axis=1)
```

Not clearly better than the baseline: submit the baseline, or average both (softmax of logits with predict_proba).

### template 3: a label per word

```python
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction import DictVectorizer

# sentences, tags: lists of lists; test_sentences
def word_rows(sents):
    rows = []
    for s in sents:
        for i in range(len(s)):
            rows.append(word_features(s, i))        # task block above
    return rows

def flat(tag_lists):
    out = []
    for s in tag_lists:
        out += s
    return out

kf = GroupKFold(n_splits=5)
sent_ids = np.arange(len(sentences))
scores = []
for fit_s, val_s in kf.split(sent_ids, groups=sent_ids):
    dv = DictVectorizer()
    Xf = dv.fit_transform(word_rows([sentences[i] for i in fit_s]))
    Xv = dv.transform(word_rows([sentences[i] for i in val_s]))
    clf = LogisticRegression(C=1, max_iter=2000).fit(Xf, flat([tags[i] for i in fit_s]))
    truth = flat([tags[i] for i in val_s])
    scores.append(f1_score(truth, clf.predict(Xv), average='macro'))
print('folds:', [round(s, 3) for s in scores], 'mean:', round(np.mean(scores), 4))

dv = DictVectorizer()
clf = LogisticRegression(C=1, max_iter=2000).fit(dv.fit_transform(word_rows(sentences)), flat(tags))
pred_flat = clf.predict(dv.transform(word_rows(test_sentences)))
pred_tags = []
k = 0
for s in test_sentences:                            # cut the flat predictions back into sentences
    pred_tags.append([str(x) for x in pred_flat[k:k + len(s)]])
    k += len(s)
```





