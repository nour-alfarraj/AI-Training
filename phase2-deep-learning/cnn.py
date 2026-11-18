import re
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# 1.---------------- CNN Theory ----------------

"""
Convolution:
A kernel moves across the input and calculates values to detect patterns.
In a 1D CNN for text, it detects patterns in neighboring word embeddings.

Kernel size:
The number of positions covered by the kernel at each step.

Stride:
The number of positions the kernel moves at each step.

Padding:
Extra values added around the input, often zeros, to control output size.

Pooling:
Reduces a feature map by summarizing values in a region.
Max pooling selects the largest value.

Receptive field:
The part of the original input that can affect one feature map value.

1D vs. 2D CNN:
A 1D CNN moves along one dimension, commonly used for text and time series.
A 2D CNN moves along two dimensions, commonly used for images.

Dilated convolution:
Adds spaces between kernel elements to cover a wider input region.
Dilation rate 1 uses adjacent positions; rate 2 skips one position.

Receptive field calculation:

Conv 3x3, stride 1 -> Max Pool 2x2, stride 2
-> Conv 3x3, stride 1

Initial receptive field (RF) = 1
Initial jump = 1

Layer 1:
RF = 1 + (3 - 1) * 1 = 3
Jump = 1

Layer 2:
RF = 3 + (2 - 1) * 1 = 4
Jump = 1 * 2 = 2

Layer 3:
RF = 4 + (3 - 1) * 2 = 8

Final receptive field = 8x8 pixels.

Note: This calculation is for the theoretical 2D CNN example.
The implemented model uses a 1D CNN for text.
"""


# 2.---------------- Configuration ----------------

SEED = 42
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 100
NUM_FILTERS = 100
KERNEL_SIZE = 3
BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

print(f"Using device: {device}")


# 3.---------------- Load the Dataset ----------------

data = pd.read_csv("IMDB Dataset.csv")

data = data.dropna(subset=["review", "sentiment"]).copy()
data["review"] = data["review"].astype(str)
data["sentiment"] = data["sentiment"].str.lower().str.strip()

# Keep only positive and negative reviews.
data = data[data["sentiment"].isin(["positive", "negative"])].copy()

data["label"] = data["sentiment"].map({
    "negative": 0,
    "positive": 1
})

print("\nDataset shape:", data.shape)
print("\nSentiment distribution:")
print(data["sentiment"].value_counts())


# 4.---------------- Text Preprocessing ----------------

def tokenize(text):
    # Convert text to lowercase and extract words.
    return re.findall(r"\b\w+\b", text.lower())


data["tokens"] = data["review"].apply(tokenize)

# Split the data into training (80%) and temporary data (20%).
X_train, X_temp, y_train, y_temp = train_test_split(
    data["tokens"],
    data["label"],
    test_size=0.2,
    random_state=SEED,
    stratify=data["label"]
)

# Split the temporary data into validation (10%) and test (10%).
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=SEED,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))


# 5.---------------- Build the Vocabulary ----------------

# Count words using training data only.
word_counts = Counter(
    word
    for review in X_train
    for word in review
)

word_to_index = {
    "<PAD>": 0,  # Padding token
    "<UNK>": 1   # Unknown word token
}

# Add the most common words to the vocabulary.
for word, count in word_counts.most_common(MAX_VOCAB_SIZE - 2):
    word_to_index[word] = len(word_to_index)

vocab_size = len(word_to_index)

print("\nVocabulary size:", vocab_size)


# 6.---------------- Convert Text to Sequences ----------------

def encode_review(tokens):
    # Convert words to their corresponding indices.
    sequence = [
        word_to_index.get(word, word_to_index["<UNK>"])
        for word in tokens
    ]

    # Truncate long reviews.
    sequence = sequence[:MAX_SEQUENCE_LENGTH]

    # Pad short reviews to the required length.
    padding_length = MAX_SEQUENCE_LENGTH - len(sequence)
    sequence += [word_to_index["<PAD>"]] * padding_length

    return sequence


# 7.---------------- Create the PyTorch Dataset ----------------

class IMDBDataset(Dataset):

    def __init__(self, reviews, labels):
        self.reviews = []
        self.labels = labels.tolist()

        # Convert each review into a fixed-length sequence.
        for review in reviews:
            self.reviews.append(encode_review(review))

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, index):
        # Return the review and its label.
        review = torch.tensor(
            self.reviews[index],
            dtype=torch.long
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return review, label


# Create the datasets.
train_dataset = IMDBDataset(X_train, y_train)
val_dataset = IMDBDataset(X_val, y_val)
test_dataset = IMDBDataset(X_test, y_test)


# Group the data into batches.
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE
)


# 8.---------------- Build the 1D CNN Model ----------------

class CNNClassifier(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Convert word indices into trainable word vectors.
        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_DIM,
            padding_idx=0
        )

        # Detect patterns in neighboring word embeddings.
        self.conv = nn.Conv1d(
            in_channels=EMBEDDING_DIM,
            out_channels=NUM_FILTERS,
            kernel_size=KERNEL_SIZE,
            padding=1
        )

        self.relu = nn.ReLU()

        # Keep the strongest feature detected by each filter.
        self.pool = nn.AdaptiveMaxPool1d(1)

        # Reduce overfitting during training.
        self.dropout = nn.Dropout(0.5)

        # Produce one logit for sentiment classification.
        self.fc = nn.Linear(NUM_FILTERS, 1)

    def forward(self, x):
        x = self.embedding(x)
        # Shape: (batch_size, sequence_length, embedding_dim)

        # Rearrange dimensions for Conv1d.
        x = x.transpose(1, 2)
        # Shape: (batch_size, embedding_dim, sequence_length)

        x = self.conv(x)
        x = self.relu(x)

        x = self.pool(x)
        x = x.squeeze(-1)

        x = self.dropout(x)
        x = self.fc(x)

        return x.squeeze(1)


model = CNNClassifier(vocab_size).to(device)

print("\nCNN model:")
print(model)


# 9.---------------- Define Loss and Optimizer ----------------

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Training order:
# 1. optimizer.zero_grad() - Clear old gradients.
# 2. logits = model(reviews) - Get model outputs.
# 3. loss = criterion(logits, labels) - Calculate prediction error.
# 4. loss.backward() - Calculate gradients.
# 5. optimizer.step() - Update model weights.


# 10.---------------- Training and Evaluation ----------------

def evaluate(model, loader):
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    # Disable gradient calculations during evaluation.
    with torch.no_grad():
        for reviews, labels in loader:
            reviews = reviews.to(device)
            labels = labels.to(device)

            logits = model(reviews)
            loss = criterion(logits, labels)

            # Weight the batch loss by its number of samples.
            total_loss += loss.item() * labels.size(0)

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).long()

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.long().cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_labels, all_predictions)

    return average_loss, accuracy, all_labels, all_predictions


# Train the model.
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0.0

    for reviews, labels in train_loader:
        reviews = reviews.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(reviews)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * labels.size(0)

    train_loss = total_train_loss / len(train_loader.dataset)

    val_loss, val_accuracy, _, _ = evaluate(model, val_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Val Loss: {val_loss:.4f} "
        f"| Val Accuracy: {val_accuracy:.4f}"
    )


# 11.---------------- Test the Final Model ----------------

test_loss, test_accuracy, y_true, y_pred = evaluate(
    model,
    test_loader
)

print("\nTest Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# 12.---------------- Save the Model ----------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "word_to_index": word_to_index,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "num_filters": NUM_FILTERS,
        "kernel_size": KERNEL_SIZE
    },
    "cnn_model.pth"
)

print("\nModel saved to cnn_model.pth")

"""
PyTorch Conv1d expects the input shape to be:
(batch_size, channels, sequence_length)


However, before transposing, our input shape is:
(batch_size, sequence_length, embedding_dim)"""