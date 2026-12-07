# traintraining

Practice for ICAIC 2026: cheatsheets and solved problems.

| folder | what is inside |
|---|---|
| `cheatsheets/` | one cheatsheet per topic |
| `probleme/ml-compete/` | problems from platform.olimpiada-ai.ro |
| `probleme/nitro/` | problems from judge.nitro-ai.org |
| `probleme/kaggle/` | Kaggle course exercises |
| `walkthroughs/` | tutorials followed step by step |

## Cheatsheets

| file | use when |
|---|---|
| [data-types](cheatsheets/data-types.md) | shapes, axes, conversions between lists, numpy, pandas, torch |
| [visualisations](cheatsheets/visualisations.md) | a plot is needed to understand the data or the errors |
| [validation](cheatsheets/validation.md) | choosing the split and scoring a model locally |
| [submission](cheatsheets/submission.md) | start and end of every task: format, limits, checks |
| [tabular](cheatsheets/tabular.md) | rows and columns, mixed types |
| [similarity](cheatsheets/similarity.md) | matching, ranking, retrieval |
| [unsupervized](cheatsheets/unsupervized.md) | groups without labels, or with very few |
| [anomaly-detection](cheatsheets/anomaly-detection.md) | finding the unusual rows |
| [deep-learning](cheatsheets/deep-learning.md) | the training loop, MLP, GRU, transformer, autoencoder |
| [cv](cheatsheets/cv.md) | images with a network: classes, masks, boxes, CLIP |
| [image-processing](cheatsheets/image-processing.md) | images with rules: rotate, crop, components, templates |
| [nlp](cheatsheets/nlp.md) | text classification, a label per word, text to text |
| [audio](cheatsheets/audio.md) | sound: features, CNN, pretrained speech models |
| [llm](cheatsheets/llm.md) | a given language model: prompts, scores, generation, LoRA |
| [rl](cheatsheets/rl.md) | an agent that acts and gets rewards |
| [search](cheatsheets/search----UNFINISHED.md) | known rules: paths, games, puzzles, plans |
| [adaptive-questioning](cheatsheets/adaptive-questioning.md) | finding a hidden item with few questions |
| [beamsearch](cheatsheets/beamsearch.md) | building an answer step by step, keeping the best few |
| [timeseries](cheatsheets/timeseries.md) | sensor sequences and forecasting |

## Problems by type

Every problem appears once, under its main type. S1, S2 are subtasks. Scores are local validation scores from the notebook.
† = no statement link, so the task is described from the code.

### Tabular

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [iepuri](probleme/ml-compete/iepuri.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/51) | Rabbit show table. S1: count the rows that pass a filter. S2: group the rabbits into 3 breeds (ARI). S3: predict the jury score (MSE). | Encoded categories, KMeans with 3 groups, HistGradientBoosting regressor on 5 folds. | tabular, unsupervized |
| [fantoma-masinarie](probleme/ml-compete/fantoma-masinarie.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/242) | Server monitoring rows with alert titles and logs, 40% of the labels missing, test from a later period. A: failure yes or no (F1). B: anomaly score (MAE). | Features from the alert title and the log text, HistGradientBoosting with `class_weight='balanced'`, GroupKFold. Absolute error loss for B. F1 0.65. | tabular |
| [steam_predict](probleme/nitro/nitro-warmup/steam_predict_nitro_warmup.ipynb) · [statement](https://judge.nitro-ai.org/competitions/nitro-2025/nitro-warmup-round/1/view) | Steam games table. S1: middle of the owners range. S2: price (MAE). | Cleaning of genres, owners and dates, then HistGradientBoosting with absolute error loss. | tabular |
| [credit](probleme/nitro/sim-ojia-1/credit_sim_ojia_1%20%282%29.ipynb) · [statement](https://judge.nitro-ai.org/competitions/roai-2025/simulare-ojia/2/view) | Bank customers with dirty values. S1 to S4: counts and means from the table. S5: credit score class. | A long cleaning function (placeholders, numbers stored as text, one hot), HistGradientBoosting. Accuracy 0.73. | tabular |
| [pachete](probleme/nitro/sim-ojia-1/pachete_sim_ojia_1.ipynb) · [statement](https://judge.nitro-ai.org/competitions/roai-2025/simulare-ojia/1/view) | Delivery table. S1, S2: mean and standard deviation of one column. S3: on time yes or no. | HistGradientBoosting classifier, stratified folds. | tabular |
| [eye-tracking](probleme/nitro/5th-hackathon/FAIL-MID_eye-tracking.ipynb) · [statement](https://judge.nitro-ai.org/competitions/nitro/nitro-nlp-hackathon-2026/1/view) | Reading time per word for readers who are not in train. Baseline 36. | Word features and means, CatBoost, GroupKFold. Local score 31.5, under the baseline. | tabular, validation |
| [points](probleme/nitro/2024-qualifier/points_2024-qualifier.ipynb) † | 2D points with a yes or no label, three subtasks with different shapes. | Classifiers written by hand (`Rectangle`, `BalancedBox`) with `fit` and `predict`. 1.0 on all three. | tabular |
| [kaggle intro](probleme/kaggle/kaggle_ml_intro.ipynb), [intermediate](probleme/kaggle/kaggle_ml_intermediate.ipynb) | Course exercises on the Melbourne housing table. | RandomForest, XGBoost, a single train and validation split. | tabular |

### Few labels or none

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [Antique_dbscan](probleme/ml-compete/Antique_dbscan.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/71) | Paintings with six features, authentic or replica, almost all train labels unknown (accuracy). | DBSCAN on train, validation and test together. Each cluster is named by the 4 known rows, noise rows join the nearest cluster. | unsupervized |
| [oroborous](probleme/ml-compete/oroborous.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/180) | Train has no labels but has sensor coordinates; test has only an energy value and a string. Canonical or Echo (MCC). | Train labels built from a physical rule (energy against distance squared). Then two rules on the string that separate the groups: noise words, and a prime length. MCC 0.93 on the built labels. | unsupervized, tabular |
| [false-friends](probleme/nitro/camp-qualifier-2026/false-friends.ipynb) · [statement](https://judge.nitro-ai.org/competitions/roai-2025/baraj-nationala-2026/2/view) | News texts mixed with noise, no labels. S1: noise or news (MCC). S2: group the news, number of groups unknown (AMI). | Embeddings from the suggested bge model, KMeans, silhouette over a range of K, PCA plot. | unsupervized |
| [algorel](probleme/ml-compete/algorel.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/266) | Codeforces statements into 5 categories with no labels (macro F1). | Keyword scores, KMeans on TF-IDF and on sentence embeddings, clusters named by hand, then a vote decided by the margin of each method. | unsupervized, nlp |
| [om_ai](probleme/nitro/onia-2025/om_ai_onia_2025.ipynb) · [statement](https://judge.nitro-ai.org/competitions/roai-2025/onia/1/view) | S1: human or AI text (macro F1). S2: four topics with no topic labels. | S1: TF-IDF settings compared on folds, LogisticRegression. S2: KMeans on TF-IDF, groups named from their top words. | nlp, unsupervized |
| [popoluske](probleme/nitro/slovak-oai-2026/popoluske.ipynb) · [statement](https://judge.nitro-ai.org/competitions/slovenska-olympiada/slovak-aoi-2026/3/view) | 10,000 images of digits and letters, a given variational autoencoder. Digit or letter, count the letters, name each letter. | Reconstruction error with a cutoff separates digits from letters, KMeans on the codes groups the letters. S5 is copied, as noted in the notebook. | anomaly-detection, unsupervized |

### Text

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [mickey_donald](probleme/nitro/4th-hackathon/mickey_donald_4th_hackathon.ipynb) · [statement](https://judge.nitro-ai.org/competitions/nitro-2025/nitro-nlp/2/view) | Texts with shuffled words and hidden names. S1: Romanian or Moldovan (F1). S2: six topics (weighted F1). | TF-IDF variants compared on folds (words, pairs, characters), LogisticRegression, grid over C. | nlp |
| [fox](probleme/nitro/onia-2026/fox_onia-2026.ipynb) † | Text classification into 4 balanced classes, with an extra file of unlabeled texts. | TF-IDF and LogisticRegression, plus Word2Vec trained on all the given text. | nlp |
| [chameleon](probleme/ml-compete/chameleon.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/282) | A sequence of hint icons with text descriptions; rank 10 candidate terms. | Sentence embeddings of hints and candidates, ranking by cosine. Answer in the top 10 for 0.60 of the cases. | similarity |
| [polyglot](probleme/nitro/roai-selection-2026/polyglot.ipynb) † | The same items embedded by different models (384 and 768 numbers); find which rows match. | Each vector rewritten as its similarities to a few known anchor pairs, then matching; reliable pairs become new anchors over several rounds. | similarity |
| [corectare](probleme/ml-compete/corectare.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/46) | Correct the grammar of English sentences (cosine similarity plus edit distance). | flan-t5-small trained on the pairs, `generate`, and a rule that keeps the original when the model changed too much. 0.96. | nlp |

### Language models

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [examen-rezidentiat](probleme/ml-compete/examen-rezidentiat.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/43) | Medical questions with 4 options (accuracy). | Qwen with the chat template, the answer read from the scores of the option letters. Similar train questions found with TF-IDF and added as examples: 0.44 to 0.52. | llm |
| [interleaved-lines](probleme/nitro/euroai-day2/interleaved-lines.ipynb) · [statement](https://judge.nitro-ai.org/competitions/ceoai/ceoai-2026-day-2/2/view) | Two paragraphs mixed token by token; say which paragraph each token belongs to. Pythia 14M given. | Next token log probabilities, beam search over the assignments, then a short fine tune: 0.58 to 0.61. | llm, beamsearch |
| [wilkins-llm](probleme/ml-compete/wilkins-llm_nu-a-fost-trimis.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/308) | Find a hidden animal with yes or no questions answered by a Qwen oracle. | Not finished and not submitted. | llm, adaptive-questioning |
| [forget-me-not](probleme/ml-compete/forget-me-not_stable-sentiment-unlearning.zip) · [statement](https://platform.olimpiada-ai.ro/ro/problems/288) | Make a linear sentiment model forget a set of phrases. `solution.py` with an `unlearn` function is submitted. | All phrases built from the given grammar; their feature weights set to zero and frozen. | llm (forgetting) |
| [newsroom-expansion](probleme/ml-compete/idk-dc-0_newsroom-expansion.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/286) | A linear softmax model knows 2 classes; add 2 new ones from new data only, without losing the old ones. `solution.py` with `adapt` and `predict` is submitted. | Cross entropy and gradient descent written by hand in numpy, 2000 steps. | deep-learning (forgetting), submission |

### Images: classes and counts

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [emoji](probleme/ml-compete/emoji.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/37) | Count the emoji in an image. | Pretrained resnet18 with one output, L1 loss. | cv |
| [salvarea-craciunului](probleme/ml-compete/salvarea-craciunului.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/66) | Count the Santas in an image. | Pretrained resnet34 with one class per count, augmentation, stratified folds. | cv |
| [panda-mnist](probleme/nitro/euroai-practice/incomplete-score_panda-mnist.ipynb) · [statement](https://judge.nitro-ai.org/competitions/ceoai/ceoai-2026-practice-2/1/view) | Digits from different scanners; the score drops with the number of parameters. Two TorchScript models are submitted. | Small CNNs of about 9,000 parameters, shift augmentation. Score marked incomplete: 0.93 and 0.74 accuracy. | cv, submission |
| [find_ducks](probleme/nitro/4th-hackathon/find_ducks_4th_hackathon.ipynb) · [statement](https://judge.nitro-ai.org/competitions/nitro-2025/nitro-nlp/3/view) | Is the duck in the image, how many pixels, and its box. | One resnet34 with 6 outputs (present, pixel count, 4 box numbers), BCE plus L1, early stopping. Accuracy 0.996, box overlap 0.89. | cv |

### Images: masks and boxes

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [segmentare-emoji](probleme/ml-compete/segmentare-emoji.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/40) | A mask of the emoji pixels (IoU). PNG masks in a zip. | Small U-Net, BCE plus Dice, the same flip on image and mask, cutoff tuned. IoU 0.87. | cv |
| [vanatorul-glitchuri](probleme/ml-compete/vanatorul-glitchuri.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/48) | A mask of the corrupted pixels, 200 train images (IoU). | The same small U-Net, 100 epochs, cutoff tuned. IoU 0.88. | cv |
| [box-avalanche](probleme/nitro/camp-qualifier-2026/box-avalanche.ipynb) † | Boxes predicted by a Faster R-CNN, many of them repeated; keep the right ones. | NMS written by hand with the overlap limit tuned on train; then CatBoost on box features to keep or drop each box. | image-processing |

### Images: rules

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [tastatura](probleme/ml-compete/tastatura.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/246) | A keyboard that rotates each character and adds noise. Find the angle and the noise, flag invalid characters, say if a password is letters or digits. | Every angle tried, the one with the smallest pixel error kept; noise as the difference after turning back; distance to the closest clean reference with a cutoff. | image-processing |
| [bizantin](probleme/nitro/onia-2025/bizantin.ipynb) · [statement](https://judge.nitro-ai.org/competitions/roai-2025/onia/2/view) | Train: one music sign per image. Test: a row of 1 to 15 signs; give the running pitch. | Connected components split the row, each crop is centered and classified, then a running sum. 0.96. | image-processing |
| [music](probleme/nitro/onia-2026/music_onia-2026.ipynb) † | Sheet music images; read each note and its length. | Staff lines found and removed, notes split by columns, pitch read from the position between the lines. No training. | image-processing |

### Images with text or embeddings (CLIP)

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [Restroom](probleme/ml-compete/Restroom.ipynb) · [IOAI 2025](https://ioai-official.org/china-2025) | Given a restroom icon, find the icon of the other gender from the same restroom. | CLIP image vectors, a LogisticRegression gender model, a gender direction added before comparing, and each gallery image used once. | similarity |
| [magia-cuvintelor](probleme/ml-compete/magia-cuvintelor.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/50) | An image and 20 candidate words; pick the 5 that fit, best first. | CLIP image and word scores, then a fine tune with BCE at a very small learning rate: 35.5 to 40.0 out of 48. | cv (CLIP), similarity |
| [gender-bias 11/12](probleme/ml-compete/gender-bias.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/250) | Remove gender from CLIP image vectors and keep them useful; test has no gender labels. | Gender guessed from the nearer group center, then each vector moved by the difference of the centers. A classifier finds gender 0.99 before and 0.63 after; cosine to the original 0.98. | similarity |
| [gender-bias 9/10](probleme/ml-compete/gender-bias_9-10.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/248) | The same task with labels on train. | The mean difference between the two groups subtracted from one group, checked on PCA plots. | similarity |

### Audio

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [67](probleme/ml-compete/67.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/354) | "Six" or "seven" under a loud noise near 350 Hz. | High frequencies set to zero in the FFT, the loudest window cropped, spectrogram features, LogisticRegression. 0.94. The model part is not own code, as noted in the notebook. | audio |
| [mesaje-ascunse](probleme/ml-compete/mesaje-ascunse.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/362) | A letter or a five letter word hidden in a clip. | The message sits between 3700 and 6000 Hz: that band of the spectrogram is cut into letter slots, LogisticRegression per slot, the word chosen from the word list by its summed letter scores. 94. | audio |
| [roboti-vorbareti](probleme/ml-compete/roboti-vorbareti.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/274) | T1: group 300 clips into triplets with the same sentence. T2: which of 3 factions speaks. | T1: Whisper transcripts compared with TF-IDF. T2: MFCC mean and spread per clip, HistGradientBoosting. Uses librosa. | audio, similarity |
| [voci-petrica](probleme/ml-compete/voci-petrica.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/352) | Group 300 clips by speaker, 10 speakers never heard in train (ARI). | MFCC statistics, LDA fitted on the 20 train speakers, KMeans on test. Validated on whole speakers left out: 0.65. Uses librosa. | audio, unsupervized |
| [nightwatch](probleme/ml-compete/nightwatch.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/300) | A given AST model knows 16 sounds; add 13 new ones without losing the old ones. | The network stays frozen, the last layer grows from 16 to 29 outputs and only it is trained. Old 0.917, new 0.912. | audio, deep-learning (forgetting) |
| [peisaje-sonore](probleme/ml-compete/peisaje-sonore-noapte.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/310) | Given vectors for 24 frames per scene; 29 sounds that can overlap, some of them new. A `.npy` in a zip is submitted. | HistGradientBoosting per sound, vectors normalised per scene, one recording source left out for validation, smoothing over time, cutoff moved to 0.5. 70.6. | audio, validation |
| [ecouri-in-schimbare](probleme/ml-compete/ecouri-in-schimbare.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/316) | Given vectors for 32 frames; 12 known events, unknown events, start and end of each event, several recording sources. | Ridge regression per frame, starts and ends derived from where the predicted event changes, cutoff tuned, score checked per source. 96.6. | audio, validation |

### Time series and signals

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [skeletons-dont-lie](probleme/ml-compete/skeletons-dont-lie.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/26) | 3D positions of 25 joints per frame. S1: number of frames. S2: the action. S3: the camera. | One row of statistics per sequence, HistGradientBoosting. Action 0.98, camera 0.87. | timeseries |
| [seismic-signals](probleme/ml-compete/seismic-signals.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/360) | Seismic wave images, 16 frames of 256×256 per earthquake. Each frame arrives as 65,536 values in an unknown fixed order, some of them lost (0). Rebuild the 24 test series, submitted as an npz (correlation, gradient and time error, 0 to 100). | Each input position matched to the target pixel whose 128 values (8 train cases, 16 frames) correlate best with it. Lost pixels filled with the mean of their known neighbours until none are left, then 4 smoothing passes. 88.7 on the train cases the order was learned from. The matching is not one to one: 45,035 of the 65,536 pixels are used. | timeseries, similarity, image-processing |
| [predictie-aur](probleme/ml-compete/predictie-aur.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/55) | Daily gold prices from 2010 to 2024 with market data (stock indices, rates, other metals), test days mixed between the train days. Predict the gold close (RMSE, 100 points at 0.5 or less). | Train and test sorted together by date, gaps filled forward then backward, the date split into year, month and day, the next day's open and the previous close added as features. HistGradientBoosting predicts close minus open. RMSE 0.65 on 5 folds, against 0.97 for close = open. | timeseries, tabular |

### Agents and policies

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [stochastic-rift](probleme/nitro/ceoai-practice/stochastic-rift.ipynb) · [statement](https://judge.nitro-ai.org/competitions/ceoai/ceoai-2026-practice-1/1/view) | About 6,000 logged steps of a random environment; give the best possible value of some states. | Transitions and rewards counted from the log, then value iteration. | rl |
| [RL selection task](probleme/nitro/roai-selection-2026/solution_rl-task.py) † | Write the TD, Q-learning and SARSA updates, then train an agent. A Python file is submitted. | The three update formulas, a Q table trained with epsilon greedy, `select_action`. | rl, submission |
| [academia-livrari](probleme/ml-compete/academia-livrari-robotizate.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/304) | Delivery robot on an 8×8 grid, 400 expert episodes; give the actions for new episodes. | Imitation: a small CNN on the grid plus the 13 numbers, cross entropy on the expert action, augmentation. | rl (imitation) |
| [curier-rezilient](probleme/ml-compete/curier-rezilient.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/312) | The same kind of grid. The weights of a fixed MLP (397, 48, 32, 6) are submitted as `.npz`. | Imitation, with rotated and mirrored maps and the actions turned the same way. Success 0.71 in the local simulator. | rl (imitation), submission |
| [grid-forget](probleme/ml-compete/grid-forget.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/290) | A linear Q function (4×19) has to forget some environments and stay forgotten after more training. | TD updates written by hand on the data to keep, with a local copy of the scoring. | rl (forgetting) |

Tutorials: [torch.nn](walkthroughs/torch.nn-walkthrough.ipynb), [DQN](walkthroughs/dqn-pytorch-tutorial.ipynb), [Mario](walkthroughs/mario-rl.ipynb).

### Paths, plans and questions

| problem | task | solution | cheatsheet |
|---|---|---|---|
| [robocourier](probleme/ml-compete/robocourier.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/280) | Deliver packages on a grid with energy, chargers, deadlines and, in two subtasks, random slips. | BFS from every stop, the order of the packages tried, a charger visit added when needed. Not own code, as noted in the notebook. | search |
| [wilkins-determinist](probleme/ml-compete/wilkins-determinist.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/306) | Find one of 250 animals with yes or no questions; the full table of answers is given. A tree is submitted. | At every node the question that splits the remaining animals most evenly, then guesses. | adaptive-questioning |
| [transmitatoare-silentoase](probleme/ml-compete/transmitatoare-silentoase.ipynb) · [statement](https://platform.olimpiada-ai.ro/ro/problems/314) | Find the active one of 512 transmitters with at most 15 probes; a `strategy.json` is submitted. | A table of how likely each transmitter answers yes to each probe, the same even split tree on weighted candidates, then an ordered list of guesses. 2047 nodes. | adaptive-questioning, submission |

## The same idea in several problems

| idea | problems |
|---|---|
| new classes without losing the old ones, or forgetting on purpose | nightwatch, newsroom-expansion, peisaje-sonore, grid-forget, forget-me-not |
| test data from a new source (speaker, scanner, reader, room) | voci-petrica, panda-mnist, eye-tracking, peisaje-sonore, ecouri-in-schimbare |
| a hard limit (parameters, fixed network, nodes, calls) | panda-mnist, curier-rezilient, wilkins, transmitatoare-silentoase |
| something other than a csv is submitted | newsroom-expansion, forget-me-not, RL selection task (code); curier-rezilient, panda-mnist (weights); peisaje-sonore, ecouri-in-schimbare, segmentare-emoji, vanatorul-glitchuri, seismic-signals (arrays or images in a zip or npz); wilkins, transmitatoare-silentoase (tree) |
| a given model used without training it | examen-rezidentiat, Restroom, chameleon, false-friends, roboti-vorbareti |

## Syllabus topics with no solved problem yet

* two player games and constraint puzzles (`search`)
* bandits and policy gradient (`rl`)
* GRU, transformer and autoencoder written from scratch (`deep-learning`)
* retrieval with a language model, tools, LoRA (`llm`)
* a label per word (`nlp`)
* video (`cv`)
* forecasting past the last training date (`timeseries`)
