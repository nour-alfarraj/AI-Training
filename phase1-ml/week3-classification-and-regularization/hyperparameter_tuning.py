import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("IMDB Dataset.csv")

# التنظيف موجود بـ preprocessing.py (مشترك بين الأربع ملفات)
# تفاصيل ليش اخترنا هاد التنظيف بالذات وأدلته موجودة هناك وبـ preprocessing_experiment.py


data['clean_review'] = data['review'].apply(preprocess)
data['label'] = data['sentiment'].map({'positive': 1, 'negative': 0})


def word_frequency(tokens):
    word_freq = {}
    for word in tokens:
        word_freq[word] = word_freq.get(word, 0) + 1
    return word_freq


def build_filtered_vocabulary(all_words, min_count=5):
    word_freq = word_frequency(all_words)
    return sorted([word for word, count in word_freq.items() if count >= min_count])


def vectorize_dataset(reviews, vocab_index):
    n_docs = len(reviews)
    n_words = len(vocab_index)
    matrix = lil_matrix((n_docs, n_words), dtype=np.float32)
    for row, review in enumerate(reviews):
        freq = word_frequency(review.split())
        for word, count in freq.items():
            col = vocab_index.get(word)
            if col is not None:
                matrix[row, col] = count
    return matrix.tocsr()


def compute_confusion_counts(y_true, y_pred, positive_class=1):
    y_true = list(y_true)
    y_pred = list(y_pred)
    tp = fp = tn = fn = 0
    for true_label, pred_label in zip(y_true, y_pred):
        if pred_label == positive_class and true_label == positive_class:
            tp += 1
        elif pred_label == positive_class and true_label != positive_class:
            fp += 1
        elif pred_label != positive_class and true_label != positive_class:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def accuracy_manual(y_true, y_pred):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred)
    return (tp + tn) / (tp + fp + tn + fn)


def precision_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    return 0.0 if tp + fp == 0 else tp / (tp + fp)


def recall_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    return 0.0 if tp + fn == 0 else tp / (tp + fn)


def f1_manual(y_true, y_pred, positive_class=1):
    p = precision_manual(y_true, y_pred, positive_class)
    r = recall_manual(y_true, y_pred, positive_class)
    return 0.0 if p + r == 0 else 2 * (p * r) / (p + r)


def report_metrics(y_true, y_pred, label=""):
    print(f"\n---- Metrics {label} ----")
    print("Accuracy :", accuracy_manual(y_true, y_pred))
    print("Precision (positive=1):", precision_manual(y_true, y_pred, positive_class=1))
    print("Recall    (positive=1):", recall_manual(y_true, y_pred, positive_class=1))
    print("F1-score  (positive=1):", f1_manual(y_true, y_pred, positive_class=1))

# ---------------- 1. Why a Separate Validation Set ----------------
"""
Why do we need a separate validation set?

A hyperparameter (like C) is a setting WE choose before training -- the
model can't learn it by itself (unlike the weights, which it learns in fit).

If we used the test set to choose hyperparameters (like C), it becomes
indirectly "known" — our choices are influenced by it, and the final
evaluation looks more optimistic than reality.

The fix: use a validation set to try hyperparameters and pick the best
one, keeping the test set completely untouched for one final evaluation.
That's why we split into train / validation / test:
- Training: the model learns from it.
- Validation: we test different choices (like a practice quiz).
- Test: the real final evaluation, used only once.
"""


# ---------------- 2. Hyperparameter Tuning Methods ----------------
"""
List 2 hyperparameter tuning methods:

1. Grid Search:
   Tries every possible combination of predefined hyperparameter values.
   For example, if C has [0.1, 1, 10] and l1_ratio has [0.3, 0.5, 0.7],
   Grid Search tries all combinations (3x3 = 9 runs) and picks the best
   one based on validation set performance.

2. Random Search:
   Instead of trying every combination, it tries a random sample of
   combinations. Much faster than Grid Search when there are many
   hyperparameters or a wide range of values, and in practice it often
   reaches results close to Grid Search in much less time.

Key difference: Grid Search is exhaustive and systematic (but slow for
large search spaces -- e.g. 5 hyperparameters x 10 values = 100,000 runs),
while Random Search is faster but not guaranteed to try every possibility.

In this file we use a Grid Search over one hyperparameter (C), written
manually as a loop.
"""

# ---------------- 3. Train/Validation/Test Split + Hyperparameter Search ----------------
"""
Metric chosen: F1-score.

We use F1 instead of plain accuracy because accuracy can be misleading
when the data is imbalanced (as we saw in the class-reduction experiment
in classification_metrics.py). F1 balances precision and recall, giving
a fairer picture of the model's real performance.
"""

# --------------------------------------------------------------------------------------------

# ---- Step 1: split into train (60%) / validation (20%) / test (20%) ----

X_temp, X_test, y_temp, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,   # 0.25 of the remaining 80% = 20% of the total data
    random_state=42,
    stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ---- Step 2: build the vocabulary from the training data only ----

train_words = []
for review in X_train:
    train_words.extend(review.split())

filtered_vocabulary = build_filtered_vocabulary(train_words, min_count=5)
vocab_index = {word: i for i, word in enumerate(filtered_vocabulary)}

X_train_vectors = vectorize_dataset(X_train.tolist(), vocab_index)
X_val_vectors = vectorize_dataset(X_val.tolist(), vocab_index)
X_test_vectors = vectorize_dataset(X_test.tolist(), vocab_index)


# ---- Step 3: hyperparameter search on the VALIDATION set only ----

# values grow x10 each step (log scale): C's effect shows on a wide range,
# so this covers small to large values with only a few runs
candidate_C_values = [0.01, 0.1, 1, 10, 100]

best_C = None
best_val_f1 = -1   # F1 is always >= 0, so the first result is guaranteed to replace it

for C_value in candidate_C_values:
    candidate_model = LogisticRegression(C=C_value, max_iter=1000)
    candidate_model.fit(X_train_vectors, y_train)

    val_predictions = candidate_model.predict(X_val_vectors)
    val_f1 = f1_manual(y_val, val_predictions, positive_class=1)

    print(f"C = {C_value:<6} -> validation F1 = {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_C = C_value

print(f"\nBest C found on validation set: {best_C} (F1 = {best_val_f1:.4f})")


# ---- Step 4: final evaluation on the TEST set, only once ----

final_model = LogisticRegression(C=best_C, max_iter=1000)
final_model.fit(X_train_vectors, y_train)

test_predictions = final_model.predict(X_test_vectors)

report_metrics(y_test, test_predictions, label=f"(final model, C={best_C}, on TEST set)")

"""
Note on the results above:

Performance vs. C rises to a peak, then drops -- not a straight line up
or down. This reflects the bias-variance trade-off:

- Small C (0.01): too constrained -> close to underfitting (high bias)
  -> slightly lower score
- C=0.1: best balance -> highest F1
- Large C (10-100): too free -> starts memorizing training data
  (high variance) -> score drops again

Bottom line: there's an optimal middle point, found experimentally
through hyperparameter search -- not by always increasing or
decreasing C. Also, the default C=1 was not the best value: tuning
improved validation F1 from 0.8915 to 0.9002.

The validation F1 (0.9002) and test F1 (0.9051) are very close, which
means the chosen C was not a lucky fit to the validation set -- the
model generalizes well to unseen data.
"""

# ---------------- 4. K-Fold Cross-Validation ----------------
"""
K-Fold Cross-Validation:

k is the number of parts we divide the training data into.

For example, if k = 5:
- We divide the data into 5 equal parts.
- We train the model on 4 parts.
- We test it on the fifth part.
- We repeat this process 5 times, changing the test part each time.

At the end, we calculate the average of the results from all the trials.

The benefit of K-Fold:
Instead of depending on one fixed validation split,
we test the model on different parts of the data.
This gives us a more stable and reliable evaluation of the model.

We take the best hyperparameter found earlier (C = 0.1)
and evaluate it using K-Fold Cross-Validation.

We try different values of k, such as:
k = 3, 5, 10

This helps us see how the value of k affects the results
and the training time.
"""

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score

# combine train + validation data (cross-validation replaces the need
# for a separate fixed validation set -- it uses the training pool itself)
# the test set is still untouched
X_cv_raw = pd.concat([X_train, X_val])
y_cv = pd.concat([y_train, y_val])

"""
Limitation: best_C was chosen on X_val, and X_val is now part of the
cross-validation data. So the K-Fold scores may be slightly optimistic.
The honest final estimate is still the test set result (F1 = 0.9051).
"""

X_cv_vectors = vectorize_dataset(X_cv_raw.tolist(), vocab_index)

best_model = LogisticRegression(C=best_C, max_iter=1000)

# cross_val_score needs a scorer in sklearn's format, so here we use
# sklearn's f1_score (same formula as our f1_manual)
f1_scorer = make_scorer(f1_score, pos_label=1)

k_values = [3, 5, 10]

print("\n---- K-Fold Cross-Validation Results ----")
for k in k_values:
    # Stratified: every fold keeps the same positive/negative ratio
    kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    scores = cross_val_score(
        best_model, X_cv_vectors, y_cv,
        cv=kfold, scoring=f1_scorer
    )
    print(f"k = {k:<3} -> F1 scores per fold: {np.round(scores, 4)}")
    print(f"        mean F1 = {scores.mean():.4f}, std = {scores.std():.4f}")

"""
Observations:

- The best value of C is 0.1 because it gives the highest validation
  F1-score (0.9002).

- When C increases above 0.1, the validation F1-score decreases.
  For example, it drops from 0.9002 at C=0.1 to 0.8800 at C=100.

- The final model with C=0.1 achieves an F1-score of 0.9051
  on the test set, which is close to the validation F1-score.

- For K-Fold Cross-Validation, the mean F1-score is:
  k=3  -> 0.8972
  k=5  -> 0.8999
  k=10 -> 0.9024

- The mean F1-score is slightly higher when k increases, because each
  model trains on more data (k=3 → ~67% of the data, k=10 → 90%).

- However, the standard deviation also increases:
  k=3  -> 0.0021
  k=5  -> 0.0024
  k=10 -> 0.0034
  because with a larger k each validation fold is smaller, and a small
  fold's score is more affected by chance.

- This shows that increasing k does not always make the results
  more stable. It also increases the training time because the
  model is trained k times.

- Therefore, choosing k is a trade-off between evaluation results,
  stability, and training time (k = 5 or 10 are common choices).
"""
"""
Training samples: 30000
Validation samples: 10000
Testing samples: 10000

C = 0.01 -> validation F1 = 0.8943
C = 0.1  -> validation F1 = 0.9002
C = 1    -> validation F1 = 0.8915
C = 10   -> validation F1 = 0.8823
C = 100  -> validation F1 = 0.8800

Best C found on validation set: 0.1

Accuracy : 0.9047
Precision: 0.9014
Recall   : 0.9088
F1-score : 0.9051

k = 3  -> mean F1 = 0.8972, std = 0.0021
k = 5  -> mean F1 = 0.8999, std = 0.0024
k = 10 -> mean F1 = 0.9024, std = 0.0034

(Before the new preprocessing: best C = 0.1, test F1 = 0.8869)
"""