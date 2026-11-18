"""
An autoencoder is a neural network that learns to reconstruct
its input through a compressed representation.

It consists of three main parts:
- Encoder: Compresses the input.
- Bottleneck: Stores the compressed representation.
- Decoder: Reconstructs the original input.

The model is trained by minimizing reconstruction loss.
"""

# 1.---------------- Imports ----------------

import re
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from collections import Counter
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# 2.---------------- Configuration ----------------

SEED = 42
VOCAB_SIZE = 5000
EMBEDDING_DIM = 64
WINDOW_SIZE = 2
BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# 3.---------------- Load and Split the Dataset ----------------

df = pd.read_csv("IMDB Dataset.csv")

df = df.dropna(subset=["review", "sentiment"])
df = df[df["sentiment"].isin(["positive", "negative"])].copy()

df["sentiment"] = df["sentiment"].map({
    "negative": 0,
    "positive": 1
})

train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=SEED,
    stratify=df["sentiment"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=SEED,
    stratify=temp_df["sentiment"]
)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))


# 4.---------------- Tokenization ----------------

def tokenize(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    return re.findall(r"\b\w+\b", text)


train_tokens = train_df["review"].apply(tokenize)
val_tokens = val_df["review"].apply(tokenize)
test_tokens = test_df["review"].apply(tokenize)


# 5.---------------- Build the Vocabulary ----------------

word_counts = Counter(
    word
    for review in train_tokens
    for word in review
)

vocabulary = [
    word for word, count in word_counts.most_common(VOCAB_SIZE)
]

word_to_index = {
    word: index
    for index, word in enumerate(vocabulary)
}

print("Vocabulary size:", len(word_to_index))


# 6.---------------- Build Co-occurrence Matrices ----------------

def build_cooccurrence_matrix(tokenized_reviews, word_to_index):
    vocab_size = len(word_to_index)
    matrix = np.zeros((vocab_size, vocab_size), dtype=np.float32)

    for tokens in tokenized_reviews:
        indices = [
            word_to_index[word]
            for word in tokens
            if word in word_to_index
        ]

        for i, center_index in enumerate(indices):
            start = max(0, i - WINDOW_SIZE)
            end = min(len(indices), i + WINDOW_SIZE + 1)

            for j in range(start, end):
                if i != j:
                    context_index = indices[j]
                    matrix[center_index, context_index] += 1

    return np.log1p(matrix)


train_cooccurrence = build_cooccurrence_matrix(
    train_tokens,
    word_to_index
)

val_cooccurrence = build_cooccurrence_matrix(
    val_tokens,
    word_to_index
)

print("Co-occurrence matrix shape:", train_cooccurrence.shape)


# 7.---------------- Create DataLoaders ----------------

train_tensor = torch.tensor(train_cooccurrence, dtype=torch.float32)
val_tensor = torch.tensor(val_cooccurrence, dtype=torch.float32)

train_loader = DataLoader(
    TensorDataset(train_tensor),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(val_tensor),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# 8.---------------- Build the Autoencoder ----------------

class Autoencoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=64):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


model = Autoencoder(
    input_dim=len(word_to_index),
    embedding_dim=EMBEDDING_DIM
).to(device)


# 9.---------------- Loss Function and Optimizer ----------------

def weighted_mse_loss(output, target):
    weights = torch.where(
        target > 0,
        10.0,
        1.0
    )

    return torch.mean(weights * (output - target) ** 2)


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# 10.---------------- Train the Autoencoder ----------------

best_val_loss = float("inf")
best_model_state = None

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for (batch,) in train_loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        output = model(batch)
        loss = weighted_mse_loss(output, batch)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * batch.size(0)

    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for (batch,) in val_loader:
            batch = batch.to(device)

            output = model(batch)
            loss = weighted_mse_loss(output, batch)

            val_loss += loss.item() * batch.size(0)

    val_loss /= len(val_loader.dataset)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Train Loss: {train_loss:.4f} "
        f"- Validation Loss: {val_loss:.4f}"
    )


# 11.---------------- Restore the Best Model ----------------

model.load_state_dict(best_model_state)
model.to(device)
model.eval()

print("Best validation loss:", best_val_loss)


# 12.---------------- Extract Word Embeddings ----------------

word_embeddings_list = []

with torch.no_grad():
    for start in range(0, len(train_tensor), BATCH_SIZE):
        batch = train_tensor[start:start + BATCH_SIZE].to(device)
        embeddings = model.encoder(batch)
        word_embeddings_list.append(embeddings.cpu().numpy())

word_embeddings = np.vstack(word_embeddings_list)

print("Word embeddings shape:", word_embeddings.shape)


# 13.---------------- Convert Reviews into Vectors ----------------

def review_to_vector(tokens, word_to_index, word_embeddings):
    indices = [
        word_to_index[word]
        for word in tokens
        if word in word_to_index
    ]

    if not indices:
        return np.zeros(word_embeddings.shape[1], dtype=np.float32)

    return word_embeddings[indices].mean(axis=0)


def transform_reviews(tokenized_reviews, word_to_index, word_embeddings):
    return np.vstack([
        review_to_vector(review, word_to_index, word_embeddings)
        for review in tokenized_reviews
    ])


X_train = transform_reviews(
    train_tokens,
    word_to_index,
    word_embeddings
)

X_val = transform_reviews(
    val_tokens,
    word_to_index,
    word_embeddings
)

X_test = transform_reviews(
    test_tokens,
    word_to_index,
    word_embeddings
)

y_train = train_df["sentiment"].to_numpy()
y_val = val_df["sentiment"].to_numpy()
y_test = test_df["sentiment"].to_numpy()

print("Training review vectors:", X_train.shape)
print("Validation review vectors:", X_val.shape)
print("Test review vectors:", X_test.shape)


# 14.---------------- Train the Classification Model ----------------

classifier = LogisticRegression(
    max_iter=1000,
    random_state=SEED
)

classifier.fit(X_train, y_train)


# 15.---------------- Evaluate the Model ----------------

val_predictions = classifier.predict(X_val)
test_predictions = classifier.predict(X_test)

print(
    "Validation Accuracy:",
    accuracy_score(y_val, val_predictions)
)

print(
    "Test Accuracy:",
    accuracy_score(y_test, test_predictions)
)

print("\nTest Classification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# 16.---------------- Save the Models ----------------

torch.save(model.state_dict(), "autoencoder_model.pth")

joblib.dump(
    {
        "classifier": classifier,
        "word_to_index": word_to_index,
        "word_embeddings": word_embeddings,
        "embedding_dim": EMBEDDING_DIM
    },
    "imdb_word_embedding_classifier.pkl"
)

print("Models saved successfully.")