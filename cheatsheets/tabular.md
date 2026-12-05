# Tabular data

Use this when the data is a table: one row per item, columns of numbers and categories, a target to predict (a class or a number).
The default model is gradient boosting (HistGradientBoosting, CatBoost). Linear models are rarely better on tables; only as a quick extra to average in.

Names used in every block:
- `train_data`, `test_data`: the tables as read; `target`: the name of the target column
- `X`, `y`: training features and target after cleaning; `X_test`: test features, same columns as `X`
- `evaluate(model, X, y, kf, metric)` from `validation.md`

## Pipeline

| step | what happens | result |
|---|---|---|
| 1. LOOK | shapes, target, missing and dirty values, train vs test | what to clean |
| 2. CLEAN | one function, the same on train and test | `X`, `X_test` |
| 3. FEATURES | ratios, dates, counts, group statistics | more columns |
| 4. VALIDATE | the right folds, a dummy baseline | the score to beat |
| 5. MODEL | HistGradientBoosting, CatBoost, tuning, averaging | the best model |
| 6. PREDICT | final fit on all rows, checks, submission | the file |

-----

## STEP 1: look

```python
import numpy as np
import pandas as pd

print(train_data.shape, test_data.shape)
print(set(train_data.columns) - set(test_data.columns))    # the target, and anything else missing in test
train_data.info()                                   # a number column with type object/str = dirty values inside
print(train_data[target].describe())
print(train_data[target].value_counts().head(10))   # classes, or spikes in a number (9.99, 14.99)
print(train_data.isna().sum().sort_values(ascending=False).head(15))
print('duplicate rows:', train_data.duplicated().sum())
print(train_data.nunique().sort_values().head(10))  # 1 = constant column, drop it
```

Dirty values hidden in number columns (`'23_'`, `'_'`, `'!@9#%8'`):
```python
for col in train_data.columns:
    if train_data[col].dtype.kind in 'biuf':        # already numbers
        continue
    as_num = pd.to_numeric(train_data[col], errors='coerce')
    bad = train_data[col][as_num.isna() & train_data[col].notna()]
    print(col, '| not numbers:', len(bad), 'of', len(train_data), '|', bad.value_counts().head(5).to_dict())
```
Almost all bad: a real text column. A few bad: dirt to clean in step 2.

Train vs test:
```python
for col in test_data.columns:
    if col not in train_data.columns:
        continue
    if test_data[col].dtype.kind in 'biuf':
        outside = ((test_data[col] > train_data[col].max()) | (test_data[col] < train_data[col].min())).mean()
        if outside > 0:
            print(col, '| test rows outside the train range:', round(outside, 3))
    else:
        known = set(train_data[col].dropna())
        unseen = 0
        for v in test_data[col].dropna():
            if v not in known:
                unseen += 1
        if unseen > 0:
            print(col, '| test values never seen in train:', round(unseen / len(test_data), 3))
```
Groups (a customer, a patient, a store with several rows):
```python
print(train_data['Customer_ID'].value_counts().head())
print('test groups also in train:', test_data['Customer_ID'].isin(train_data['Customer_ID']).mean())
```
Close to 0: test has new groups, use GroupKFold (step 4). Close to 1: normal folds, and per group features help (step 3).

Which columns matter (number columns against a number or 0/1 target, quick):
```python
num = train_data.select_dtypes('number')
for col in num.columns:
    print(col, round(num[col].corr(num[target], method='spearman'), 2))
```
Close to 0 does not mean useless (U shapes, interactions); trees find those anyway.

-----

## STEP 2: clean

Two kinds of cleaning:
- row by row (fix values, convert types, drop columns): inside one function, applied the same way to train and test.
- learned from data (category lists, medians, counts): computed from train before the function, never from test.

Answers for subtasks about the raw data (counts, means) come from the raw table, before cleaning.

```python
constant = [c for c in train_data.columns if train_data[c].nunique() == 1]
ORDER = {'Bad': 0, 'Standard': 1, 'Good': 2}       # categories with a natural order

def clean(data):
    data = data.copy()
    data = data.drop(columns=['ID', 'Name'] + constant, errors='ignore')

    for col in ['Age', 'Annual_Income']:            # numbers with dirt around them
        data[col] = pd.to_numeric(data[col].astype(str).str.strip('_ '), errors='coerce')
    data.loc[(data['Age'] < 0) | (data['Age'] > 100), 'Age'] = np.nan     # impossible values -> missing
    data['Occupation'] = data['Occupation'].replace('_______', np.nan)    # placeholders -> missing

    mix = []                                        # ordered categories -> numbers in that order
    for v in data['Credit_Mix']:
        mix.append(ORDER.get(v, np.nan))
    data['Credit_Mix'] = mix

    years = []                                      # dates -> numbers
    for d in pd.to_datetime(data['Date'], errors='coerce'):
        years.append(d.year if not pd.isna(d) else np.nan)
    data['Year'] = years
    data = data.drop(columns=['Date'])
    return data

X = clean(train_data.drop(columns=[target]))
X_test = clean(test_data)
y = train_data[target]
```
Ranges written as text (`'20000-50000'`): split on `-`, keep the middle. Lists in a cell (`'Action,Indie'`): one 0/1 column for each common item, see step 3.

### 2.A: categories (unordered text columns)
Three options, by model:
```python
cat_cols = [c for c in X.columns if X[c].dtype.kind not in 'biuf']
print(cat_cols)
```
- CatBoost: leave them as text; it handles them itself (5.B).
- HistGradientBoosting: turn them into codes and tell the model they are categories (5.A).
- Few values (under ~10): one 0/1 column per value also works for any model:
```python
def onehot(data, col, values):                     # values: from train, e.g. list(X[col].dropna().unique())
    data = data.copy()
    for v in values:
        column = []
        for x in data[col]:
            column.append(1 if x == v else 0)
        data[col + '_' + str(v)] = column
    return data.drop(columns=[col])
```
Many values (cities, products): replace each value by how often it appears (frequency), learned on train:
```python
counts = X['City'].value_counts()
X['City_count'] = X['City'].map(counts).fillna(0)
X_test['City_count'] = X_test['City'].map(counts).fillna(0)     # unseen in train -> 0
```

### 2.B: missing values
- HistGradientBoosting and CatBoost accept `NaN` in number columns: leave them.
- Models that crash on `NaN` (RandomForest, KNN, linear): fill with the train median and keep a flag, since "was missing" is often informative.
```python
from sklearn.impute import SimpleImputer

num_cols = [c for c in X.columns if X[c].dtype.kind in 'biuf']
for col in num_cols:
    if X[col].isna().sum() > 0 or X_test[col].isna().sum() > 0:
        X[col + '_missing'] = X[col].isna().astype(int)
        X_test[col + '_missing'] = X_test[col].isna().astype(int)

imp = SimpleImputer(strategy='median')             # 'most_frequent' for codes, 'constant' with fill_value=0 for counts
X_filled = X.copy()
X_test_filled = X_test.copy()
X_filled[num_cols] = imp.fit_transform(X[num_cols])         # medians learned on train only
X_test_filled[num_cols] = imp.transform(X_test[num_cols])
```
Text categories with missing values: `X[col] = X[col].fillna('missing')` (CatBoost needs this; a missing category becomes its own value).
A column missing in most rows (over ~70%): keep only its `_missing` flag, or drop it.

### 2.C: checks after cleaning
```python
print([c for c in X.columns if X[c].dtype.kind not in 'biuf'])  # text columns left (fine for CatBoost only)
print(list(X.columns) == list(X_test.columns))      # same columns, same order
print(X.isna().sum().sum(), X_test.isna().sum().sum())
print(X.describe().T[['min', 'max']])               # anything still impossible
```

-----

## STEP 3: features

Trees find most interactions themselves; features help when they encode something a tree finds hard: ratios, differences, counts per group, time since an event.
```python
def add_features(data):
    data = data.copy()
    data['Total'] = data['Positive'] + data['Negative']
    data['Share'] = (data['Positive'] + 1) / (data['Total'] + 2)       # +1/+2: no division by 0, small counts pulled to 0.5
    data['Debt_per_income'] = data['Debt'] / (data['Annual_Income'] + 1)
    data['n_genres'] = data['Genres'].fillna('').str.count(',') + (data['Genres'].fillna('') != '').astype(int)
    return data
```

List columns: one 0/1 column per common item (items learned on train):
```python
item_counts = {}
for cell in X['Genres'].dropna():
    for g in cell.split(','):
        item_counts[g] = item_counts.get(g, 0) + 1
common = [g for g in item_counts if item_counts[g] >= 20]

def add_items(data):
    data = data.copy()
    for g in common:
        column = []
        for cell in data['Genres']:
            column.append(1 if g in str(cell).split(',') else 0)
        data['Genre_' + g] = column
    return data.drop(columns=['Genres'])
```

Group statistics (each row compared with its group). Built from features only, never from the target, so train and test can be pooled:
```python
both = pd.concat([X, X_test], ignore_index=True)
stats = both.groupby('Customer_ID')['Amount'].agg(['mean', 'std', 'count'])
for data in [X, X_test]:
    data['cust_mean'] = data['Customer_ID'].map(stats['mean'])
    data['cust_count'] = data['Customer_ID'].map(stats['count'])
    data['amount_vs_cust'] = data['Amount'] - data['cust_mean']        # unusual for this customer?
```
Statistics of the target per group (target encoding): only inside the folds, or leave it to CatBoost, which does it safely itself.

Keep a feature only if `evaluate` improves on most folds (step 4, wins).

-----

## STEP 4: validate

```python
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)    # classes
# kf = KFold(n_splits=5, shuffle=True, random_state=0)            # numbers

def macro_f1(preds, truth):
    return f1_score(truth, preds, average='macro')

base = evaluate(DummyClassifier(strategy='most_frequent'), X, y, kf, macro_f1)
# regression: DummyRegressor(strategy='median') with mean_absolute_error
```

| situation | folds |
|---|---|
| classes | `StratifiedKFold` |
| numbers | `KFold(shuffle=True)` |
| several rows per customer, test has new customers | `GroupKFold` (wrapper below) |
| test comes later in time | time split (`timeseries.md` validation) |

`evaluate` calls `kf.split(X, y)`; groups go in through a small wrapper:
```python
class GroupedKF:
    def __init__(self, n, groups):
        self.kf = GroupKFold(n_splits=n)
        self.groups = groups

    def split(self, X, y):
        return self.kf.split(X, y, groups=self.groups)

kf = GroupedKF(5, train_data['Customer_ID'].values)
```

Metrics that need probabilities (AUC, log loss): `evaluate` uses `predict`, so a variant with `predict_proba`:
```python
from sklearn.metrics import roc_auc_score, log_loss

def evaluate_proba(model, X, y, kf, metric):
    scores = []
    for fit_rows, val_rows in kf.split(X, y):
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        p = model.predict_proba(X.iloc[val_rows])
        if p.shape[1] == 2:
            p = p[:, 1]                             # binary: probability of class 1
        scores.append(metric(y.iloc[val_rows], p))
    print('folds:', [round(float(s), 3) for s in scores], ' mean:', round(float(np.mean(scores)), 4))
    return scores
```
Note the order: sklearn metrics take `(truth, prediction)`; `evaluate` passes `(preds, truth)`, which is fine for accuracy, macro F1 and MAE but not for AUC or log loss.

Comparing two models fold by fold:
```python
wins = 0
for i in range(len(s1)):
    if s1[i] > s0[i]:                               # errors (MAE): <
        wins += 1
print('wins:', wins, 'of', len(s1))
```
A difference smaller than the spread between folds, or 3 wins of 5, is noise.

-----

## STEP 5: model

### 5.A: HistGradientBoosting
Fast, handles `NaN`, no scaling needed. The first model to run.
It needs numbers only: text categories become codes, and the model is told which columns are categories.
```python
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

X_num = X.copy()
X_test_num = X_test.copy()
cat_mask = []
for col in X.columns:
    if X[col].dtype.kind not in 'biuf':
        values = sorted(X[col].dropna().astype(str).unique())
        code = {v: i for i, v in enumerate(values)}             # learned on train
        X_num[col] = X[col].astype(str).map(code)               # missing and unseen values -> NaN
        X_test_num[col] = X_test[col].astype(str).map(code)
        cat_mask.append(True)
    else:
        cat_mask.append(False)

hgb = HistGradientBoostingClassifier(categorical_features=cat_mask, learning_rate=0.05, max_iter=500,
                                     early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
                                     random_state=0)
s1 = evaluate(hgb, X_num, y, kf, macro_f1)
```
- Settings: `learning_rate` (0.05 to 0.2), `max_iter` (more trees with a smaller rate), `max_leaf_nodes` (15 to 63), `min_samples_leaf` (20 default; larger for noisy data), `l2_regularization` (0 to 1).
- `early_stopping=True` keeps adding trees only while a held out 10% improves: `max_iter` becomes a ceiling.
- Regression: `HistGradientBoostingRegressor(loss='absolute_error')` when scored by MAE; default squared error for RMSE.
- Rare classes: `class_weight='balanced'`.
- A category column with more than 255 values: codes as a normal number column (leave it out of `cat_mask`), or its frequency (2.A).

### 5.B: CatBoost
Strongest out of the box with text categories: pass them as they are.
```python
from catboost import CatBoostClassifier, CatBoostRegressor

cat_cols = [c for c in X.columns if X[c].dtype.kind not in 'biuf']
X_cb = X.copy()
X_test_cb = X_test.copy()
for col in cat_cols:
    X_cb[col] = X_cb[col].fillna('missing').astype(str)
    X_test_cb[col] = X_test_cb[col].fillna('missing').astype(str)

cb = CatBoostClassifier(iterations=1000, learning_rate=0.05, depth=6,
                        cat_features=cat_cols, verbose=0, random_seed=0, thread_count=-1)
s2 = evaluate(cb, X_cb, y, kf, macro_f1)
```
- Regression: `CatBoostRegressor(loss_function='MAE')` for MAE, default RMSE.
- Rare classes: `auto_class_weights='Balanced'`.
- `predict` of a multi class CatBoost returns shape `(N, 1)`; `.ravel()` before writing the submission.
- Slower than HistGradientBoosting: time one fold first (`iterations=300` while exploring).
- Early stopping with a held out part: `cb.fit(X_fit, y_fit, eval_set=(X_val, y_val), early_stopping_rounds=100)`; `cb.get_best_iteration()` gives the number of trees to use for the final fit.

### 5.C: RandomForest (a different second model)
Needs the filled table (2.B). Weaker alone than boosting, but makes different mistakes, so it helps in an average.
```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=0)
s3 = evaluate(rf, X_filled_num, y, kf, macro_f1)    # X_filled_num: filled and with codes, no text
```
LightGBM and XGBoost are installed too and behave like HistGradientBoosting; worth trying only with time left.

### 5.D: tuning
One setting at a time, the others fixed; the best by mean fold score:
```python
results = {}
for lr in [0.03, 0.1, 0.2]:
    model = HistGradientBoostingClassifier(learning_rate=lr, max_iter=500, early_stopping=True, random_state=0)
    results[lr] = np.mean(evaluate(model, X_num, y, kf, macro_f1))
best = max(results, key=results.get)               # min for errors
print('best learning_rate:', best, round(results[best], 4))
```
Order for HistGradientBoosting: `learning_rate` with `max_iter`, then `max_leaf_nodes`, then `min_samples_leaf`, then `l2_regularization`. CatBoost: `depth` (4 to 8), then `learning_rate`, then `l2_leaf_reg` (1 to 10).
Cost: every value costs 5 trainings; time one before a loop.

### 5.E: averaging two models
Predictions for every training row from a model that never saw it (out of fold), so the weights and thresholds are chosen honestly:
```python
def oof_proba(model, X, y, kf):
    oof = np.zeros((len(X), len(np.unique(y))))
    for fit_rows, val_rows in kf.split(X, y):
        model.fit(X.iloc[fit_rows], y.iloc[fit_rows])
        oof[val_rows] = model.predict_proba(X.iloc[val_rows])
    return oof

p_hgb = oof_proba(hgb, X_num, y, kf)
p_cb = oof_proba(cb, X_cb, y, kf)
classes = np.sort(np.unique(y))
for w in [0, 0.3, 0.5, 0.7, 1]:
    p = w * p_hgb + (1 - w) * p_cb
    print(w, round(macro_f1(classes[p.argmax(axis=1)], y), 4))
```
Regression: the same with `predict` and a weighted average of the predictions.

### 5.F: threshold (yes/no with rare positives)
The default cut is 0.5; the best cut for F1 is often lower.
```python
p = p_hgb[:, 1]                                     # out of fold probability of class 1
best_t = 0.5
best_f1 = 0
for t in np.arange(0.05, 0.95, 0.01):
    f = f1_score(y, (p > t).astype(int))
    if f > best_f1:
        best_f1 = f
        best_t = t
print('threshold:', round(best_t, 2), 'f1:', round(best_f1, 4))
```

### 5.G: which features matter
```python
from sklearn.inspection import permutation_importance

hgb.fit(X_num.iloc[fit_rows], y.iloc[fit_rows])
r = permutation_importance(hgb, X_num.iloc[val_rows], y.iloc[val_rows], n_repeats=5, random_state=0)
order = np.argsort(-r.importances_mean)
for i in order[:15]:
    print(X_num.columns[i], round(r.importances_mean[i], 4))
```
How much the validation score drops when one column is shuffled. A column far above all others: check it is not a leak (an ID that encodes the target, a value only known after the outcome).

-----

## STEP 6: predict

```python
model = HistGradientBoostingClassifier(learning_rate=best, max_iter=500, early_stopping=True, random_state=0)
model.fit(X_num, y)                                 # final fit on all training rows
pred = model.predict(X_test_num)

sub = pd.DataFrame({'ID': test_data['ID'], target: pred})
print(sub.shape, len(test_data))                    # one row per test row
print(sub[target].value_counts(normalize=True).head())     # close to the train shares?
print(sub.isna().sum().sum())
sub.to_csv('submission.csv', index=False)
```
- Labels turned into numbers for training: map them back before writing.
- Average of two models (5.E) or a threshold (5.F): fit each model on all rows, then the same weight or cut.

-----

## Traps

- Fitting the imputer, scaler, category list or counts on train + test, or on all of train inside a fold evaluation of something target dependent.
- `select_dtypes(include='object')`: with pandas 3 text columns have type `str`, not `object`, and are missed. Use the number check (`dtype.kind in 'biuf'`) as above.
- Text categories passed to HistGradientBoosting or RandomForest: crash. Codes first (5.A).
- CatBoost with `NaN` in a category column: crash. `fillna('missing')` first.
- Category codes learned separately on train and test: the same city gets different numbers.
- Rows of one customer on both sides of the split while test has new customers: a score far above the leaderboard.
- Metric argument order: sklearn wants `(truth, prediction)`; AUC on hard 0/1 predictions instead of probabilities.
- A target column with a different name or type in the submission than in the statement.
- Subtask answers computed after cleaning changed the values.

-----

## Full templates

### Template 1: classification
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier

target = 'label'
X = clean(train_data.drop(columns=[target]))        # step 2, written for this data
X_test = clean(test_data)
classes = sorted(train_data[target].unique())
y = pd.Series([classes.index(c) for c in train_data[target]])

cat_cols = [c for c in X.columns if X[c].dtype.kind not in 'biuf']
X_num = X.copy()
X_test_num = X_test.copy()
for col in cat_cols:                                # codes for HistGradientBoosting
    code = {v: i for i, v in enumerate(sorted(X[col].dropna().astype(str).unique()))}
    X_num[col] = X[col].astype(str).map(code)
    X_test_num[col] = X_test[col].astype(str).map(code)
cat_mask = [c in cat_cols for c in X.columns]
X_cb = X.copy()
X_test_cb = X_test.copy()
for col in cat_cols:                                # text for CatBoost
    X_cb[col] = X[col].fillna('missing').astype(str)
    X_test_cb[col] = X_test[col].fillna('missing').astype(str)

def macro_f1(preds, truth):
    return f1_score(truth, preds, average='macro')

kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
s0 = evaluate(DummyClassifier(strategy='most_frequent'), X_num, y, kf, macro_f1)
hgb = HistGradientBoostingClassifier(categorical_features=cat_mask, learning_rate=0.05, max_iter=500,
                                     early_stopping=True, random_state=0)
s1 = evaluate(hgb, X_num, y, kf, macro_f1)
cb = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, cat_features=cat_cols,
                        verbose=0, random_seed=0)
s2 = evaluate(cb, X_cb, y, kf, macro_f1)

p_hgb = oof_proba(hgb, X_num, y, kf)                # 5.E
p_cb = oof_proba(cb, X_cb, y, kf)
best_w = None
best_s = -1
for w in [0, 0.3, 0.5, 0.7, 1]:
    s = macro_f1((w * p_hgb + (1 - w) * p_cb).argmax(axis=1), y)
    if s > best_s:
        best_s = s
        best_w = w
print('weight on hgb:', best_w, 'score:', round(best_s, 4))

hgb.fit(X_num, y)
cb.fit(X_cb, y)
p = best_w * hgb.predict_proba(X_test_num) + (1 - best_w) * cb.predict_proba(X_test_cb)
sub = pd.DataFrame({'ID': test_data['ID'], target: [classes[i] for i in p.argmax(axis=1)]})
sub.to_csv('submission.csv', index=False)
```

### Template 2: regression, scored by MAE
```python
from sklearn.model_selection import KFold
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor

y = train_data[target]
# X_num, X_test_num, X_cb, X_test_cb, cat_cols, cat_mask: built as in template 1
kf = KFold(n_splits=5, shuffle=True, random_state=0)
s0 = evaluate(DummyRegressor(strategy='median'), X_num, y, kf, mean_absolute_error)
hgb = HistGradientBoostingRegressor(loss='absolute_error', categorical_features=cat_mask,
                                    learning_rate=0.05, max_iter=500, early_stopping=True, random_state=0)
s1 = evaluate(hgb, X_num, y, kf, mean_absolute_error)
cb = CatBoostRegressor(loss_function='MAE', iterations=500, learning_rate=0.05, depth=6,
                       cat_features=cat_cols, verbose=0, random_seed=0)
s2 = evaluate(cb, X_cb, y, kf, mean_absolute_error)

hgb.fit(X_num, y)
cb.fit(X_cb, y)
pred = 0.5 * hgb.predict(X_test_num) + 0.5 * cb.predict(X_test_cb)     # or only the better one
pd.DataFrame({'ID': test_data['ID'], target: pred}).to_csv('submission.csv', index=False)
```
Long tailed target (prices, counts) scored by RMSE or relative error: train on `np.log1p(y)`, predict, then `np.expm1`.
