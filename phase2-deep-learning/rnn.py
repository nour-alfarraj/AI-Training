# 1.---------------- Theory ----------------

"""
Q1. What is a recurrent unit and a hidden state?

A recurrent unit processes one element of a sequence at a time.
At each time step, it uses the current input and the previous
hidden state to calculate a new hidden state.

The hidden state is an internal representation that carries
information from previous time steps and is updated as new
elements are processed.


Q2. What type of data does an RNN process?

RNNs are designed for sequential data, where the order of
elements matters. Examples include text, time-series data,
audio signals, and sequences of events.


Q3. Why is using a vanilla RNN not a good idea?
What are LSTMs and GRUs, and why are they better?

Vanilla RNNs can suffer from the vanishing gradient problem,
which makes learning long-term dependencies difficult.

LSTM (Long Short-Term Memory) uses gates and a separate cell
state to control information flow and help preserve useful
information over longer sequences.

GRU (Gated Recurrent Unit) also uses gates to control
information flow, but it does not have a separate cell state.

LSTMs and GRUs are designed to learn long-term dependencies
better than vanilla RNNs, although performance depends on
the task and dataset.
"""


# 2.---------------- Import Libraries ----------------

import copy
import random
import re
import time

from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from sklearn.model_selection import train_test_split

from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


# 3.---------------- Configuration ----------------

SEED = 42

DATA_PATH = "IMDB Dataset.csv"

MAX_VOCAB_SIZE = 30_000
MAX_LENGTH = 300

EMBEDDING_DIM = 100
HIDDEN_DIM = 128

BATCH_SIZE = 64

EPOCHS = 10
LEARNING_RATE = 1e-3
PATIENCE = 3

# Set to True to run only one epoch for an initial test.
# Change to False for the complete experiment.

QUICK_TEST = False

if QUICK_TEST:
    EPOCHS = 1

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

PAD_ID = 0
UNK_ID = 1

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")
print(f"Epochs: {EPOCHS}")
print(f"Quick test mode: {QUICK_TEST}")


# 4.---------------- Reproducibility ----------------

def set_seed(seed=SEED):
    """
    Set random seeds to make experiments more reproducible.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# 5.---------------- Load Dataset ----------------

def load_data(path):
    """
    Load the IMDB dataset and validate required columns.
    """

    data = pd.read_csv(path)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(data.columns):

        raise ValueError(
            "The CSV file must contain 'review' and 'sentiment' columns."
        )

    data = data[
        ["review", "sentiment"]
    ].dropna().copy()

    data["review"] = data["review"].astype(str)

    data["sentiment"] = (
        data["sentiment"]
        .str.lower()
        .str.strip()
    )

    # Negative = 0, Positive = 1.

    label_mapping = {
        "negative": 0,
        "positive": 1,
    }

    data = data[
        data["sentiment"].isin(label_mapping)
    ].copy()

    data["label"] = (
        data["sentiment"]
        .map(label_mapping)
        .astype(int)
    )

    return data.reset_index(drop=True)


load_start_time = time.time()

data = load_data(DATA_PATH)

print(f"\nTotal samples: {len(data)}")

print("\nClass distribution:")
print(data["sentiment"].value_counts())

print(
    f"Dataset loading time: "
    f"{time.time() - load_start_time:.2f} seconds"
)


# 6.---------------- Train / Validation / Test Split ----------------

# Split the dataset into 80% training and 20% temporary data.

train_df, temporary_df = train_test_split(
    data,
    test_size=0.20,
    random_state=SEED,
    stratify=data["label"],
)

# Split the remaining 20% equally:
# 10% validation and 10% testing.

validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temporary_df["label"],
)

print("\nDataset split:")

print(f"Training samples:   {len(train_df)}")
print(f"Validation samples: {len(validation_df)}")
print(f"Test samples:       {len(test_df)}")


# 7.---------------- Tokenization and Vocabulary ----------------

def tokenize(text):
    """
    Convert text into lowercase word-like tokens.
    """

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# Build the vocabulary using training reviews only.

vocabulary_start_time = time.time()

word_counts = Counter()

for review in train_df["review"]:

    word_counts.update(
        tokenize(review)
    )


most_common_words = word_counts.most_common(
    MAX_VOCAB_SIZE - 2
)


# Reserve IDs for padding and unknown words.

vocab = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID,
}

for word, _ in most_common_words:

    if word not in vocab:

        vocab[word] = len(vocab)


print(f"\nVocabulary size: {len(vocab)}")

print(
    f"Vocabulary building time: "
    f"{time.time() - vocabulary_start_time:.2f} seconds"
)


# 8.---------------- Encode Reviews ----------------

def encode_review(review):
    """
    Convert a review into token IDs.

    Unknown words receive UNK_ID.
    Long reviews are truncated.
    Short reviews are padded.
    """

    tokens = tokenize(review)

    token_ids = [
        vocab.get(token, UNK_ID)
        for token in tokens
    ]

    # Avoid empty sequences.

    if not token_ids:

        token_ids = [UNK_ID]

    # Truncate long reviews.

    token_ids = token_ids[:MAX_LENGTH]

    sequence_length = len(token_ids)

    # Pad shorter reviews.

    if sequence_length < MAX_LENGTH:

        token_ids += (
            [PAD_ID]
            * (MAX_LENGTH - sequence_length)
        )

    return token_ids, sequence_length


# 9.---------------- PyTorch Dataset ----------------

class IMDBDataset(Dataset):
    """
    Store encoded reviews and labels for PyTorch.
    """

    def __init__(self, dataframe):

        self.reviews = []
        self.lengths = []

        self.labels = dataframe["label"].to_numpy(
            dtype=np.float32
        )

        for review in dataframe["review"]:

            token_ids, length = encode_review(review)

            self.reviews.append(token_ids)
            self.lengths.append(length)

        self.reviews = torch.tensor(
            self.reviews,
            dtype=torch.long,
        )

        self.lengths = torch.tensor(
            self.lengths,
            dtype=torch.long,
        )

        self.labels = torch.tensor(
            self.labels,
            dtype=torch.float32,
        )

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.reviews[index],
            self.lengths[index],
            self.labels[index],
        )


# 10.---------------- Prepare Datasets ----------------

data_preparation_start_time = time.time()

print("\nPreparing training dataset...")

train_dataset = IMDBDataset(train_df)

print("Preparing validation dataset...")

validation_dataset = IMDBDataset(validation_df)

print("Preparing test dataset...")

test_dataset = IMDBDataset(test_df)

print(
    f"\nData preparation time: "
    f"{time.time() - data_preparation_start_time:.2f} seconds"
)


# 11.---------------- DataLoaders ----------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

print("\nDataLoaders created successfully.")


# 12.---------------- Build LSTM Model ----------------

class LSTMClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        hidden_dim,
        padding_idx=PAD_ID,
    ):

        super().__init__()

        # Convert token IDs into trainable word embeddings.

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        # Process sequential word embeddings.

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.dropout = nn.Dropout(0.3)

        # Produce one logit for binary classification.

        self.classifier = nn.Linear(
            hidden_dim,
            1,
        )

    def forward(self, input_ids, lengths):

        # Shape:
        # [batch_size, sequence_length, embedding_dim]

        embedded = self.embedding(input_ids)

        # Ignore padded positions when processing sequences.

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        # hidden_state shape:
        # [1, batch_size, hidden_dim]

        _, (hidden_state, _) = self.lstm(packed)

        # Select the final layer's final hidden state.

        final_hidden = hidden_state[-1]

        final_hidden = self.dropout(final_hidden)

        # Return raw logits for BCEWithLogitsLoss.

        logits = self.classifier(
            final_hidden
        ).squeeze(1)

        return logits


model = LSTMClassifier(
    vocab_size=len(vocab),
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

print("\nModel created successfully.")
print(model)


# 13.---------------- Training Function ----------------

def train_one_epoch(
    model,
    data_loader,
    criterion,
    optimizer,
):

    model.train()

    total_loss = 0.0

    for input_ids, lengths, labels in data_loader:

        input_ids = input_ids.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear gradients from the previous batch.

        optimizer.zero_grad()

        # Forward pass.

        logits = model(
            input_ids,
            lengths,
        )

        # Calculate prediction error.

        loss = criterion(
            logits,
            labels,
        )

        # Backpropagation.

        loss.backward()

        # Reduce the risk of exploding gradients.

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        # Update model parameters.

        optimizer.step()

        total_loss += (
            loss.item() * labels.size(0)
        )

    return total_loss / len(data_loader.dataset)


# 14.---------------- Evaluation Function ----------------

def evaluate_loss(
    model,
    data_loader,
    criterion,
):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for input_ids, lengths, labels in data_loader:

            input_ids = input_ids.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(
                input_ids,
                lengths,
            )

            loss = criterion(
                logits,
                labels,
            )

            total_loss += (
                loss.item() * labels.size(0)
            )

    return total_loss / len(data_loader.dataset)


# 15.---------------- Model Training and Selection ----------------

training_start_time = time.time()

best_validation_loss = float("inf")

best_model_state = None

epochs_without_improvement = 0

for epoch in range(EPOCHS):

    epoch_start_time = time.time()

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
    )

    validation_loss = evaluate_loss(
        model,
        validation_loader,
        criterion,
    )

    epoch_time = time.time() - epoch_start_time

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Validation Loss: {validation_loss:.4f} | "
        f"Time: {epoch_time:.2f} seconds"
    )

    # Select the model with the lowest validation loss.

    if validation_loss < best_validation_loss:

        best_validation_loss = validation_loss

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    # Stop early if validation loss does not improve.

    if epochs_without_improvement >= PATIENCE:

        print(
            "Early stopping: validation loss did not improve."
        )

        break


total_training_time = time.time() - training_start_time

if best_model_state is None:

    raise RuntimeError(
        "Training did not produce a valid model."
    )

# Restore the best checkpoint.

model.load_state_dict(best_model_state)

print(
    f"\nTotal training time: "
    f"{total_training_time:.2f} seconds"
)

print(
    f"Best validation loss: {best_validation_loss:.4f}"
)


# 16.---------------- Save Model ----------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "max_length": MAX_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
    },
    "best_lstm_imdb.pt",
)

print("\nSaved model to best_lstm_imdb.pt")


# 17.---------------- Prediction Function ----------------

def predict_dataset(model, data_loader):

    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for input_ids, lengths, labels in data_loader:

            input_ids = input_ids.to(DEVICE)

            logits = model(
                input_ids,
                lengths,
            )

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= 0.5
            ).long()

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_labels.extend(
                labels.long().numpy().tolist()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
    )


# 18.---------------- Final Test Evaluation ----------------

# Evaluate on the test set after model selection.

y_true, y_pred = predict_dataset(
    model,
    test_loader,
)

accuracy = accuracy_score(
    y_true,
    y_pred,
)

precision, recall, f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    average="binary",
    zero_division=0,
)

print("\nTest Results")
print("------------------------------")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        zero_division=0,
    )
)

print(
    "Confusion Matrix (rows=true, columns=predicted):"
)

print(
    confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )
)


# 19.---------------- Results and Conclusion ----------------

"""
The LSTM classifies IMDB reviews as positive or negative.

The best checkpoint is selected using validation loss.
The test set is used for final evaluation.

Record the actual metrics after completing the full experiment.

Quick-test mode runs only one epoch to check that the pipeline
works. Its results should not be treated as final model results.
"""