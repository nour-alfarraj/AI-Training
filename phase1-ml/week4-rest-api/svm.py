import pandas as pd
import time
import numpy as np

from scipy.sparse import lil_matrix  # vectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from preprocessing import preprocess


# ---------------- SVM: How it works, and how it differs from Logistic Regression ----------------
"""
How does SVM work, and why is it different from Logistic Regression?

Logistic Regression computes a probability for each point using ALL the
data. SVM finds the line that maximizes the margin between classes,
based only on the closest points (support vectors) -- far points have
zero influence.

Hard margin assumes perfect separation (rarely realistic for real data
like IMDB reviews). Soft margin allows some mistakes near the boundary,
with a penalty for each.

C controls the tolerance for mistakes: large C = strict, narrower
margin, closer to hard margin (risk of overfitting). Small C =
tolerant, wider margin, closer to soft margin.

Note: sklearn has no literal "hard margin" mode -- it's approximated
below with a very large C (C=1e6). LinearSVC is used instead of
SVC(kernel='linear') because it scales much better to this many
samples/features.
"""


# ---------------- Data Preprocessing ----------------

data = pd.read_csv("IMDB Dataset.csv")

data['clean_review'] = data['review'].apply(preprocess)

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})


# ---------------- Vectorization ----------------

def word_frequency(tokens):
    freq = {}

    for word in tokens:
        freq[word] = freq.get(word, 0) + 1

    return freq


def build_vocabulary(words, min_count=5):
    freq = word_frequency(words)

    return sorted([
        word for word, count in freq.items()
        if count >= min_count
    ])


def vectorize_dataset(reviews, vocab_index): # text to  numerical features
    matrix = lil_matrix(
        (len(reviews), len(vocab_index)),
        dtype=np.float32
    )

    for row, review in enumerate(reviews):
        freq = word_frequency(review.split())

        for word, count in freq.items():
            col = vocab_index.get(word)

            if col is not None:
                matrix[row, col] = count

    return matrix.tocsr()


# ---------------- Metrics ----------------

def confusion_counts(y_true, y_pred, positive_class=1):
    tp = fp = tn = fn = 0

    for true, pred in zip(y_true, y_pred):

        if pred == positive_class and true == positive_class:
            tp += 1
        elif pred == positive_class and true != positive_class:
            fp += 1
        elif pred != positive_class and true != positive_class:
            tn += 1
        else:
            fn += 1

    return tp, fp, tn, fn


def precision(y_true, y_pred, positive_class=1):
    tp, fp, _, _ = confusion_counts(
        y_true, y_pred, positive_class
    )

    return 0 if tp + fp == 0 else tp / (tp + fp)


def recall(y_true, y_pred, positive_class=1):
    tp, _, _, fn = confusion_counts(
        y_true, y_pred, positive_class
    )

    return 0 if tp + fn == 0 else tp / (tp + fn)


def f1_score(y_true, y_pred, positive_class=1):
    p = precision(y_true, y_pred, positive_class)
    r = recall(y_true, y_pred, positive_class)

    return 0 if p + r == 0 else 2 * p * r / (p + r)


def accuracy(y_true, y_pred):
    tp, fp, tn, fn = confusion_counts(y_true, y_pred)

    return (tp + tn) / (tp + fp + tn + fn)


def report_metrics(y_true, y_pred, name):
    print(f"\n--- {name} ---")

    print("Accuracy:", accuracy(y_true, y_pred))

    print(
        "Positive - Precision:",
        precision(y_true, y_pred, 1)
    )
    print(
        "Positive - Recall:",
        recall(y_true, y_pred, 1)
    )
    print(
        "Positive - F1:",
        f1_score(y_true, y_pred, 1)
    )

    print(
        "Negative - Precision:",
        precision(y_true, y_pred, 0)
    )
    print(
        "Negative - Recall:",
        recall(y_true, y_pred, 0)
    )
    print(
        "Negative - F1:",
        f1_score(y_true, y_pred, 0)
    )


# ---------------- Train / Validation / Test ----------------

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
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ---------------- Vocabulary + Vectorization ----------------

train_words = []

for review in X_train:
    train_words.extend(review.split())

vocabulary = build_vocabulary(train_words)

vocab_index = {
    word: i
    for i, word in enumerate(vocabulary)
}

print("Vocabulary size:", len(vocab_index))

X_train_vec = vectorize_dataset(
    X_train.tolist(),
    vocab_index
)

X_val_vec = vectorize_dataset(
    X_val.tolist(),
    vocab_index
)

X_test_vec = vectorize_dataset(
    X_test.tolist(),
    vocab_index
)


# ---------------- Hard Margin SVM ----------------

start = time.time()

hard_model = LinearSVC(
    C=1e6,  # a very large C, so we heavily penalize mistakes and approximate hard margin.
    max_iter=5000
)

hard_model.fit(X_train_vec, y_train)

print(
    f"\nHard margin training time: "
    f"{time.time() - start:.1f}s"
)

hard_train_pred = hard_model.predict(X_train_vec)
hard_val_pred = hard_model.predict(X_val_vec)

report_metrics(
    y_train,
    hard_train_pred,
    "Hard Margin - Training"
)

report_metrics(
    y_val,
    hard_val_pred,
    "Hard Margin - Validation"
)

"""
Training Accuracy = 99.99%
Validation Accuracy = 86.55%

This is clear evidence of overfitting.
"""


# ---------------- Soft Margin + Tuning C ----------------

C_values = [0.001, 0.01, 0.1, 1, 10]

best_C = None
best_f1 = -1

for C in C_values:

    model = LinearSVC(
        C=C,
        max_iter=5000
    )

    model.fit(X_train_vec, y_train)

    val_pred = model.predict(X_val_vec)

    val_f1 = f1_score(
        y_val,
        val_pred,
        positive_class=1
    )

    print(
        f"C={C:<6} Validation F1={val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_C = C


print(
    f"\nBest C: {best_C}"
    f" | Validation F1: {best_f1:.4f}"
)

"""
C = 0.001 -> F1 = 0.8960
C = 0.01  -> F1 = 0.9004  <- best
C = 0.1   -> F1 = 0.8823
C = 1     -> F1 = 0.8727
C = 10    -> F1 = 0.8667

So:

best_C = 0.01
"""


# ---------------- Final Model ----------------

final_model = LinearSVC(
    C=best_C,
    max_iter=5000
)

final_model.fit(X_train_vec, y_train)

test_pred = final_model.predict(X_test_vec)

report_metrics(
    y_test,
    test_pred,
    f"Soft Margin - Test (C={best_C})"
)

"""
Soft Margin with:

C = 0.01

gave:

Accuracy = 90.32%
F1 = 90.37%

Compared to Hard Margin:

Training Accuracy = 99.99%
Validation Accuracy = 86.55%

So hard margin was too strict on the training data, while soft margin
allowed some mistakes and performed better on unseen data.
"""


# ---------------- Observations ----------------

"""
Observations:

- Hard margin:
  Training Accuracy = 99.99%
  Validation Accuracy = 86.55%
  This indicates overfitting.

- Soft margin validation F1:
  C=0.001 -> 0.8960
  C=0.01  -> 0.9004  (best)
  C=0.1   -> 0.8823
  C=1     -> 0.8727
  C=10    -> 0.8667

- Best C = 0.01.

- Final test results:
  Accuracy = 0.9032
  F1-score = 0.9037

- Smaller C performed better in this experiment.
"""