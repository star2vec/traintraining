# PATHS

Pipelines that work, written as chains of steps. Each chain says when to use it and where the code is (file and section). The problems in brackets are the ones in this repo that used the path.

## Reading a task in 2 minutes

| question | answer decides |
|---|---|
| what is predicted? | class, several labels, number, mask, box, match, text, action |
| what is the input? | table, text, image, audio, sequence, environment |
| how much labeled data? | none → clustering paths; few → features + simple model; many → fine tune |
| how does test differ from train? | new sources or groups → GroupKFold; later period → time split; mixed dates → KFold |
| what is submitted and with which limits? | submission.md |

## CV, step by step

### STEP 0: read

* What is predicted: one class, several labels, a count, a mask, a box, a match, a clean image.
* The metric, the submission format (csv, PNG masks in a zip, a model with a parameter limit) and the limits (time, given weights).

### STEP 1: look (cv.md STEP 1, image-processing.md STEP 1)

* Sizes, mode (L, RGB, RGBA), value range; are all images the same size?
* A grid of examples per class, and the class counts.
* Test images too: the same look as train? A new scanner, camera or lighting means STEP 3 splits by source.
* Masks: `np.unique` of the values, and the mask drawn over its image to check they line up.

### STEP 2: choose the path

| situation | path (Images below) |
|---|---|
| fixed symbols, rotations, clean background | a rule: I.11, I.12 |
| a few hundred images | I.1 first, then I.2 |
| many images, or nothing like photos | I.2 |
| tiny images, or a parameter limit | I.3 |
| images with words or captions | I.14 |

### STEP 3: data (cv.md 1.1 to 1.4)

* Loading: RGB or L, resize, /255, mean and std (the ImageNet numbers with a pretrained model), transpose to (C, H, W).
* Split like the test: StratifiedKFold for classes, GroupKFold by source.
* Augment only when the label stays the same: flips (never for digits, letters, arrows), small shifts, brightness. Masks get the same change as their image.

### STEP 4: baseline

The most common class, the mean count or the given baseline, submitted. Then I.1 (features + LogisticRegression): a few minutes, often strong.

### STEP 5: the last layer (cv.md STEP 2, T.1)

| predicted | last layer | loss |
|---|---|---|
| one of K classes | Linear(K) | CrossEntropyLoss |
| yes or no, or several labels | Linear(n) | BCEWithLogitsLoss |
| a count | Linear(1), rounded at the end | L1Loss (or one class per count) |
| a box | Linear(4), coordinates scaled to 0 to 1 | L1Loss |
| a mask | U-Net | BCEWithLogitsLoss + Dice |
| several of these | one head each | the losses added |

### STEP 6: train (cv.md STEP 3, deep-learning.md STEP 4)

* AdamW; lr 1e-4 for a pretrained network, 1e-3 from scratch; 5 to 15 epochs.
* One batch overfitted first (deep-learning.md 5.1), so a broken pipeline shows in a minute.
* The best epoch is kept, judged by the statement's metric; a time limit on the loop.

### STEP 7: improve, most gain per minute first

1. The cutoff tuned on validation (masks, yes or no).
2. Augmentation.
3. Larger input size.
4. More layers unfrozen, more epochs (only while validation still rises).
5. Prediction averaged over the image and its mirror, when mirroring keeps the label.
6. Fold models averaged.
7. Post-processing: counts rounded, NMS on boxes, tiny blobs removed from masks.

### STEP 8: predict (cv.md STEP 4, submission.md)

`model.eval()` and `torch.no_grad()`, the same loading as in training, `shuffle=False`, masks back to the original size with NEAREST, the submission checks.

## Tables

| # | path | when | code |
|---|---|---|---|
| T.1 | clean → encode categories → HistGradientBoosting | the default for any table | tabular.md 5.A |
| T.2 | clean → CatBoost with the text columns as categories | many text categories | tabular.md 5.B |
| T.3 | one hot + StandardScaler → LogisticRegression or Ridge | few rows, or a second model to average | tabular.md 5.E |
| T.4 | log1p(y) → model → expm1 | a skewed target (prices, counts) | tabular.md template 2 |
| T.5 | HistGradientBoosting with loss='absolute_error' | the metric is MAE (steam, fantoma) | tabular.md template 2 |
| T.6 | class_weight='balanced' → cutoff tuned | rare positives, F1 (fantoma) | tabular.md 5.F |
| T.7 | an easier target: a difference or a ratio → model → back | the target is a known value plus a change (gold) | |
| T.8 | text columns → word counts or keywords → table model | logs, titles inside the table (fantoma) | nlp.md 3.1, then tabular.md 5.A |

## Text

| # | path | when | code |
|---|---|---|---|
| X.1 | TF-IDF on words (1 and 2 grams) → LogisticRegression, grid over C | topics, sentiment: the first baseline (mickey_donald, om_ai) | nlp.md template 1 |
| X.2 | TF-IDF on characters (char_wb, 2 to 5) → LogisticRegression | style, dialects, authors, made-up words | nlp.md 3.2 |
| X.3 | X.1 and X.2 averaged | when both work | nlp.md 4.2 |
| X.4 | a given sentence model → normalize → LogisticRegression | meaning matters, little data | nlp.md 3.4 |
| X.5 | fine tune a given encoder | enough data, GPU, time | nlp.md template 2 |
| X.6 | Word2Vec on all the given text → mean vector per text → classifier | an extra file of unlabeled text (fox) | nlp.md 3.3 |
| X.7 | TF-IDF → Ridge | a number from text | nlp.md 4.3 |
| X.8 | token classification | a label per word | nlp.md template 3 |
| X.9 | text to text model → generate → keep the original if it changed too much | correction, rewriting (corectare) | nlp.md PT.2 |
| X.10 | TF-IDF → TruncatedSVD (100) → normalize → KMeans | topics without labels | unsupervized.md 1.3 A |
| X.11 | sentence model → normalize → KMeans, K by silhouette | topics without labels, meaning matters (false-friends) | unsupervized.md 1.3 B, 4.2 |

## Images

| # | path | when | code |
|---|---|---|---|
| I.1 | resize 224 → ImageNet mean and std → pretrained resnet with fc = Identity → 512 features → LogisticRegression | the first strong baseline, few images | cv.md 2.3 |
| I.2 | pretrained resnet → new last layer → fine tune at lr 1e-4 with augmentation | the main path for classes | cv.md template 1 |
| I.3 | small CNN from scratch | tiny images, parameter limit (panda-mnist) | cv.md 2.1, 2.4, template 2 |
| I.4 | pixels flattened → PCA → LogisticRegression or KNN | tiny clean images, a quick check | unsupervized.md 1.4 |
| I.5 | pretrained → 1 output, L1 loss → rounded; or one class per count | counting (emoji, salvarea) | cv.md T.1 |
| I.6 | one network, several heads (class, box, number), losses added | several answers per image (find_ducks) | cv.md T.1 |
| I.7 | small U-Net → BCE + Dice → cutoff tuned → NEAREST back to size | masks (segmentare, vanatorul) | cv.md template 3 |
| I.8 | gray → threshold → connected components | masks or counts with a clear background, no training | image-processing.md 3.1 |
| I.9 | mask → box | boxes when a mask is easier | image-processing.md EXTRA |
| I.10 | given boxes → NMS → classifier on box features to keep or drop | repeated boxes (box-avalanche) | image-processing.md NMS |
| I.11 | gray → threshold → components → crop and center → classify each symbol → combine | rows of symbols (bizantin, music) | image-processing.md template 1 |
| I.12 | every rotation or shift tried → pixel difference to references → the best | rotated or shifted known shapes (tastatura) | image-processing.md template 2 |
| I.13 | small CNN predicting the noise → subtracted | cleaning images; baseline: a blur | cv.md T.3 |
| I.14 | CLIP: image and candidate texts encoded → cosine → ranked → fine tune at a tiny lr if labels exist | images with words (magia-cuvintelor) | cv.md T.4, similarity.md 1.E |
| I.15 | GroupKFold by source + augmentation that imitates the change | test from new scanners or cameras (panda-mnist) | cv.md T.5 |
| I.16 | every k-th frame → image features → mean and max over time → classifier | video | cv.md T.6 |
| I.17 | border costs between pieces → beam search over positions | jigsaw puzzles (problem 278) | beamsearch.md |

## Audio

| # | path | when | code |
|---|---|---|---|
| A.1 | wavfile → mono → resample → MFCC → mean, std, std of the changes → HistGradientBoosting or LogisticRegression | the first baseline for any clip task | audio.md template 1 |
| A.2 | log-mel (64 × frames) → small CNN | when A.1 is not enough | audio.md 4.2 |
| A.3 | a given pretrained audio model → mean over time → LogisticRegression; or a grown last layer | a model is given (nightwatch) | audio.md 4.3 |
| A.4 | Whisper → transcripts → text paths | what is said matters (roboti T1) | audio.md 4.3 |
| A.5 | FFT → noise band set to zero → back | noise at known frequencies (67) | audio.md 2.1 |
| A.6 | one band of the spectrogram → slots → classifier per slot → closest word in the list | hidden messages (mesaje-ascunse) | audio.md 2.2 (spectrogram) |
| A.7 | given frame vectors → model per frame → smoothing over time → cutoff → starts and ends | events in time (peisaje, ecouri) | timeseries.md, audio.md |
| A.8 | MFCC statistics → LDA on known speakers → KMeans | speakers never heard (voci-petrica) | unsupervized.md template 3 |
| A.9 | log-spectrogram mean and std per clip → cosine | matching clips | similarity.md 1.G |

## Sequences and time series

| # | path | when | code |
|---|---|---|---|
| S.1 | one row of statistics per sequence (mean, std, min, max, slope, length) → HistGradientBoosting | one label per sequence (skeletons) | timeseries.md template 1 |
| S.2 | lags, rolling means, calendar → HistGradientBoosting, validated on the last period | forecasting the future | timeseries.md template 2 |
| S.3 | raw sequence → GRU | statistics are not enough | timeseries.md STEP 4 |
| S.4 | train and test sorted together → neighbour rows as features → model on the change | test rows between train rows (gold) | timeseries.md STEP 3 |
| S.5 | correlation of each series with candidates → best match | recovering a hidden order (seismic) | similarity.md |

## Few labels or none

| # | path | when | code |
|---|---|---|---|
| U.1 | all rows (train and test) → scaled → KMeans or DBSCAN → each cluster named by its known rows | a few labeled rows (Antique) | unsupervized.md template 2, 5.1 |
| U.2 | labels built from a rule → classifier | a physical or logical rule exists (oroborous) | |
| U.3 | X.10 or X.11 → clusters named from their top words | text topics (om_ai, algorel) | unsupervized.md template 1 |
| U.4 | LDA on the known groups → KMeans on the new ones | new groups of a known kind | unsupervized.md template 3 |
| U.5 | several methods → vote decided by each one's margin | the methods disagree (algorel) | |

Checked with ARI on held-out groups, or by leaving one known row out (unsupervized.md VALIDATION).

## Anomalies

| # | path | when | code |
|---|---|---|---|
| N.1 | scaled → distance to the k nearest normal rows | small tables | anomaly-detection.md 2.1 |
| N.2 | IsolationForest | larger tables, mixed columns | anomaly-detection.md 2.3 |
| N.3 | PCA or autoencoder fitted on normal rows → rebuild error | images, many columns (popoluske) | anomaly-detection.md 2.4 |
| N.4 | a model predicting one column → its error | rows follow a relation | anomaly-detection.md 2.5 |

Then the cutoff: the known share of anomalies, the histogram, or a few labeled ones (anomaly-detection.md STEP 3).

## Matching and ranking

| # | path | when | code |
|---|---|---|---|
| M.1 | vectors (TF-IDF, sentence model, CLIP, resnet, clip vectors) → normalize → S = Q @ C.T → argmax or top k | the default (chameleon) | similarity.md pipeline |
| M.2 | two different models → anchors → relrepr → S | the two sides come from different models (polyglot) | similarity.md 2.4 |
| M.3 | edit distance | strings with typos | similarity.md 2.3 |
| M.4 | S → linear_sum_assignment or greedy | every item has exactly one partner (Restroom) | similarity.md 3.4 |
| M.5 | mutual best pairs → new anchors → again | iterative matching (polyglot) | similarity.md 3.5 |
| M.6 | several queries vote; class centers as candidates | several examples per answer | similarity.md 3.2, 3.3 |
| M.7 | difference of group centers subtracted or added | remove or switch an attribute (gender-bias, Restroom) | |

## Language models

| # | path | when | code |
|---|---|---|---|
| L.1 | chat template → scores of the option tokens | one word answers: yes or no, A to D (examen) | llm.md template 1 |
| L.2 | similar train examples (TF-IDF) → put in the prompt | labeled examples exist (examen: 0.44 → 0.52) | llm.md 2.2 |
| L.3 | log probability of each full option | long options | llm.md 3.3 |
| L.4 | generate → parse → force the format | free answers | llm.md 3.4, 4.1 |
| L.5 | retrieve passages → answer → check | answers live in documents | llm.md template 2 |
| L.6 | LoRA on (prompt, answer) pairs | enough pairs and GPU time | llm.md template 3 |
| L.7 | next token log probabilities → beam search | rebuilding or ordering text (interleaved-lines) | beamsearch.md |
| L.8 | vote over several sampled answers | unstable answers | llm.md 4.3 |

## Agents and games

| # | path | when | code |
|---|---|---|---|
| R.1 | rules (given, or counted from a log) → value iteration → policy | rules known (stochastic-rift) | rl.md 3.2 |
| R.2 | Q-learning or SARSA with epsilon greedy | few discrete states, a fast simulator | rl.md 3.3 |
| R.3 | binner → Q table; or DQN | continuous states | rl.md 3.3, 3.4 |
| R.4 | expert episodes → cross entropy on the expert action, symmetric augmentation | demonstrations given (academia, curier) | rl.md 3.7 |
| R.5 | learn the rules from episodes → plan | the simulator is slow | rl.md 3.8 |
| R.6 | UCB | one situation, K options (bandits) | rl.md 3.1 |
| R.7 | minimax with alpha-beta | two players, known rules | not in the cheatsheets yet |

## Search and puzzles

| # | path | when | code |
|---|---|---|---|
| P.1 | BFS from every stop → orders tried | grid deliveries (robocourier) | search----UNFINISHED.md (bfs) |
| P.2 | Dijkstra or A* | weighted paths | search----UNFINISHED.md 2.2 |
| P.3 | beam search with a score per step | building an answer step by step | beamsearch.md |
| P.4 | at every node the question that splits the candidates most evenly | finding a hidden item (wilkins, transmitatoare) | adaptive-questioning.md |

## Improving any path

* The cutoff tuned on validation instead of 0.5.
* The loss matched to the metric; class weights for rare classes.
* The task's structure used after prediction: smoothing, one to one matching, closest valid answer, clipping, rounding.
* Steps without labels (vocabulary, PCA, clustering, Word2Vec) fitted on train and test together.
* Two or three different models averaged, or the fold models.
* A bigger model or more epochs only while validation still rises.

## Traps on every path

* Scaler, PCA, vocabulary fitted once, then the same object used everywhere.
* The same loading for train and test; `shuffle=False` when extracting features.
* `model.eval()` and `torch.no_grad()` when predicting.
* `uint8` subtraction wraps around: float first.
* Shapes: (B, 1) against (B,); (H, W) against (H, W, 1).
* NaN before sklearn; ids in the right order; whole numbers written as 3, not 3.0.
