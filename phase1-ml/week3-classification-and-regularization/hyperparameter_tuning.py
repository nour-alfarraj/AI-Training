import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("IMDB Dataset.csv")

# cleaning is shared across this folder's scripts -- see preprocessing.py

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

# ---------------- Train/Validation/Test Split + Hyperparameter Search ----------------
# Metric: F1-score (more robust to imbalance than plain accuracy).
# See NOTES.md for why a separate validation set is needed and a
# comparison of Grid Search vs. Random Search. This file implements a
# manual Grid Search over one hyperparameter (C).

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


# ---------------- K-Fold Cross-Validation ----------------
# Take the best hyperparameter found above and re-evaluate it with
# K-Fold CV at a few values of k, to see how k affects stability and
# training time. See NOTES.md for what K-Fold CV is and the results.

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score

# combine train + validation data (cross-validation replaces the need
# for a separate fixed validation set -- it uses the training pool itself)
# the test set is still untouched
X_cv_raw = pd.concat([X_train, X_val])
y_cv = pd.concat([y_train, y_val])

# Limitation: best_C was chosen on X_val, which is now part of the CV
# data, so these K-Fold scores may be slightly optimistic. The test-set
# result above (F1 = 0.9051) remains the honest final estimate.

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