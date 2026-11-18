import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# l1_ratio-only regularization selection needs scikit-learn 1.8+ (older
# versions ignore l1_ratio unless penalty is set explicitly) -- see NOTES.md
print("scikit-learn version:", sklearn.__version__)


data = pd.read_csv("IMDB Dataset.csv")

# cleaning is shared across this folder's scripts -- see preprocessing.py

data['clean_review'] = data['review'].apply(preprocess)

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})

# ---------------- Applying Ridge, Lasso, Elastic Net ----------------
# See NOTES.md for the theory behind this file: interpolation vs.
# extrapolation, error types, local/global optima, hypothesis space,
# bias-variance trade-off, and what regularization does.

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)


# Create a vocabulary from the training data
word_frequency = {}

for review in X_train:
    for word in review.split():
        word_frequency[word] = word_frequency.get(word, 0) + 1


# Keep words that appear at least 5 times
vocabulary = {
    word for word, count in word_frequency.items()
    if count >= 5
}

vocabulary = sorted(vocabulary)

word_to_index = {
    word: i for i, word in enumerate(vocabulary)
}


# Create Count Vectors
def count_vectorize(reviews, word_to_index):
    vectors = lil_matrix((len(reviews), len(word_to_index)))

    for row, review in enumerate(reviews):
        for word in review.split():
            if word in word_to_index:
                vectors[row, word_to_index[word]] += 1

    return vectors.tocsr()


X_train_vectors = count_vectorize(X_train, word_to_index)
X_test_vectors = count_vectorize(X_test, word_to_index)


print("Training samples:", X_train_vectors.shape[0])
print("Testing samples:", X_test_vectors.shape[0])
print("Vocabulary size:", len(vocabulary))

# l1_ratio: 0 = all L2 (Ridge), 1 = all L1 (Lasso), 0.5 = half/half (Elastic Net)

# ---------------- Ridge ----------------

ridge_model = LogisticRegression(
    l1_ratio=0,
    C=1.0,
    max_iter=1000
)

ridge_model.fit(X_train_vectors, y_train)

ridge_predictions = ridge_model.predict(X_test_vectors)

ridge_accuracy = accuracy_score(y_test, ridge_predictions)

print("\nRidge (L2)")
print("Accuracy:", ridge_accuracy)
print(classification_report(y_test, ridge_predictions))


# ---------------- Lasso ----------------

lasso_model = LogisticRegression(
    l1_ratio=1,
    solver='liblinear',   # not every solver supports L1
    C=1.0,
    max_iter=1000
)

lasso_model.fit(X_train_vectors, y_train)

lasso_predictions = lasso_model.predict(X_test_vectors)

lasso_accuracy = accuracy_score(y_test, lasso_predictions)

print("\nLasso (L1)")
print("Accuracy:", lasso_accuracy)
print(classification_report(y_test, lasso_predictions))


# ---------------- Elastic Net ----------------

elastic_model = LogisticRegression(
    solver='saga',        # the solver that supports Elastic Net
    l1_ratio=0.5,
    C=1.0,
    max_iter=100,
    tol=1e-2,
    random_state=42
)
# saga is much slower here, so max_iter/tol were loosened to keep
# training time reasonable -- Elastic Net may not have fully converged,
# so this comparison isn't 100% fair to it.

elastic_model.fit(X_train_vectors, y_train)

elastic_predictions = elastic_model.predict(X_test_vectors)

elastic_accuracy = accuracy_score(y_test, elastic_predictions)

print("\nElastic Net (L1 + L2)")
print("Accuracy:", elastic_accuracy)
print(classification_report(y_test, elastic_predictions))

# C controls regularization strength: large C = weaker regularization
# (can overfit), small C = stronger (can underfit) -- a validation set
# is how you'd find the best value rather than guessing it.

# ---------------- Compare Results ----------------

print("\nAccuracy Comparison:")

print("Ridge:", ridge_accuracy)
print("Lasso:", lasso_accuracy)
print("Elastic Net:", elastic_accuracy)


# ---------------- Feature Selection Check ----------------
# Lasso (L1) can zero out weights entirely (feature selection); Ridge
# keeps almost all of them. Count non-zero weights per model to check.
total_features = len(vocabulary)

for name, m in [("Ridge", ridge_model), ("Lasso", lasso_model), ("Elastic Net", elastic_model)]:
    non_zero = (m.coef_ != 0).sum()
    print(f"{name}: {non_zero} non-zero weights out of {total_features}")