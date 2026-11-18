import pandas as pd
import numpy as np
import joblib

from scipy.sparse import lil_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from preprocessing import preprocess


# ---------------- Load Data ----------------

data = pd.read_csv("IMDB Dataset.csv")

data['clean_review'] = data['review'].apply(preprocess)

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})


# ---------------- Helper Functions ----------------

def word_frequency(tokens):
    word_freq = {}

    for word in tokens:
        word_freq[word] = word_freq.get(word, 0) + 1

    return word_freq


def build_filtered_vocabulary(all_words, min_count=5):
    word_freq = word_frequency(all_words)

    return sorted([
        word
        for word, count in word_freq.items()
        if count >= min_count
    ])


def vectorize_dataset(reviews, vocab_index):
    n_docs = len(reviews)
    n_words = len(vocab_index)

    matrix = lil_matrix(
        (n_docs, n_words),
        dtype=np.float32
    )

    for row, review in enumerate(reviews):
        freq = word_frequency(review.split())

        for word, count in freq.items():
            col = vocab_index.get(word)

            if col is not None:
                matrix[row, col] = count

    return matrix.tocsr()


# ---------------- Train / Test Split ----------------

X_train, X_test, y_train, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)


# ---------------- Build Vocabulary ----------------

train_words = []

for review in X_train:
    train_words.extend(review.split())

filtered_vocabulary = build_filtered_vocabulary(
    train_words,
    min_count=5
)

vocab_index = {
    word: i
    for i, word in enumerate(filtered_vocabulary)
}


# ---------------- Vectorization ----------------

X_train_vectors = vectorize_dataset(
    X_train.tolist(),
    vocab_index
)

X_test_vectors = vectorize_dataset(
    X_test.tolist(),
    vocab_index
)


# ---------------- Train Final Model ----------------

final_model = LogisticRegression(
    C=0.1,
    max_iter=1000
)

final_model.fit(
    X_train_vectors,
    y_train
)


# ---------------- Save Model + Vocabulary ----------------

joblib.dump(
    final_model,
    "model.pkl"
)

joblib.dump(
    vocab_index,
    "vocab_index.pkl"
)

print("Model saved successfully as model.pkl")
print("Vocabulary saved successfully as vocab_index.pkl")
print("Vocabulary size:", len(vocab_index))
