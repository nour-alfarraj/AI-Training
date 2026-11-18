# 1.---------------- Import Libraries ----------------

import copy
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
import joblib


# 2.---------------- Set Random Seeds ----------------

# Use fixed seeds to make the experiment more reproducible.

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# 3.---------------- Select Device ----------------

# Use a GPU when available; otherwise, use the CPU.

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# 4.---------------- Load Data ----------------

data = pd.read_csv("IMDB Dataset.csv")

# Convert sentiment labels into numerical values:
# Positive = 1, Negative = 0.

data["label"] = data["sentiment"].map({
    "positive": 1,
    "negative": 0
})

# Remove rows with missing reviews or labels, if any.

data = data.dropna(subset=["review", "label"])

X = data["review"]
y = data["label"].astype(int)

print(f"Total samples: {len(data)}")


# 5.---------------- Split Data ----------------

# Split the data into 80% training and 20% temporary data.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Divide the temporary data equally into validation and test sets.
# Final distribution: 80% training, 10% validation, 10% testing.

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples: {len(X_test)}")


# 6.---------------- TF-IDF Vectorization ----------------

# Convert reviews into numerical feature vectors.
# Fit only on training data to prevent data leakage.

vectorizer = TfidfVectorizer(max_features=10000)

X_train = vectorizer.fit_transform(X_train)
X_val = vectorizer.transform(X_val)
X_test = vectorizer.transform(X_test)

# Keep the matrices sparse to avoid storing all zero values.

print(f"Training feature shape: {X_train.shape}")
print(f"Validation feature shape: {X_val.shape}")
print(f"Testing feature shape: {X_test.shape}")


# 7.---------------- Create Sparse Dataset ----------------

class SparseTextDataset(Dataset):

    def __init__(self, features, labels):

        # Keep TF-IDF features sparse in memory.
        self.features = features

        # Store labels as a NumPy array.
        self.labels = np.asarray(labels, dtype=np.float32)

    def __len__(self):

        # Return the number of reviews.
        return self.features.shape[0]

    def __getitem__(self, idx):

        # Convert only the requested review into a dense vector.
        # This avoids converting the entire dataset into a dense matrix.

        review = self.features[idx].toarray().ravel()
        review = review.astype(np.float32)

        label = self.labels[idx]

        return (
            torch.from_numpy(review),
            torch.tensor(label, dtype=torch.float32)
        )


# Create separate datasets for training, validation, and testing.

train_dataset = SparseTextDataset(X_train, y_train)
val_dataset = SparseTextDataset(X_val, y_val)
test_dataset = SparseTextDataset(X_test, y_test)


# 8.---------------- Create DataLoaders ----------------

batch_size = 100

# Shuffle training samples to reduce dependence on their original order.

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

# Validation and test data do not need shuffling.

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


# 9.---------------- Define MLP Model ----------------

class MLP(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        # Two hidden layers use ReLU activation.
        # The output layer returns one raw score (logit).

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

        # Initialize weights using methods suitable for the layers.

        for layer in self.model:

            if isinstance(layer, nn.Linear):

                if layer.out_features == 1:

                    # Xavier initialization for the output layer.

                    nn.init.xavier_uniform_(layer.weight)

                else:

                    # He initialization for layers followed by ReLU.

                    nn.init.kaiming_normal_(
                        layer.weight,
                        nonlinearity="relu"
                    )

                # Start biases at zero.

                nn.init.zeros_(layer.bias)

    def forward(self, x):

        return self.model(x)


# 10.---------------- Define Training Function ----------------

def train_one_epoch(model, loader, criterion, optimizer):

    # Enable training mode.

    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for batch_X, batch_y in loader:

        # Move the current batch to the selected device.

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device).unsqueeze(1)

        # Forward pass: calculate logits.

        outputs = model(batch_X)

        # Calculate binary classification loss.

        loss = criterion(outputs, batch_y)

        # Clear gradients from the previous batch.

        optimizer.zero_grad()

        # Backpropagation: calculate gradients.

        loss.backward()

        # Update model weights.

        optimizer.step()

        # Accumulate loss weighted by the number of samples.

        batch_size_actual = batch_X.size(0)

        total_loss += loss.item() * batch_size_actual

        # A logit greater than zero predicts the positive class.

        predictions = (outputs > 0).float()

        correct_predictions += (
            predictions == batch_y
        ).sum().item()

        total_samples += batch_size_actual

    # Calculate average loss and accuracy across the epoch.

    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# 11.---------------- Define Evaluation Function ----------------

def evaluate(model, loader, criterion):

    # Disable training-specific behavior.

    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    # No gradients are needed during evaluation.

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)

            # Calculate logits without updating model weights.

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            batch_size_actual = batch_X.size(0)

            total_loss += loss.item() * batch_size_actual

            predictions = (outputs > 0).float()

            correct_predictions += (
                predictions == batch_y
            ).sum().item()

            total_samples += batch_size_actual

    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# 12.---------------- Create Model and Optimizer ----------------

input_size = X_train.shape[1]

model = MLP(input_size).to(device)

# BCEWithLogitsLoss combines Sigmoid and Binary Cross-Entropy.
# Therefore, the model should return raw logits.

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 13.---------------- Model Selection ----------------

epochs = 100

# Select the best checkpoint using validation accuracy.

best_val_accuracy = -1.0
best_val_loss = float("inf")
best_epoch = 0
best_model_state = None

start_time = time.time()

for epoch in range(epochs):

    # Train for one complete epoch.

    train_loss, train_accuracy = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer
    )

    # Evaluate on validation data after the training epoch.

    val_loss, val_accuracy = evaluate(
        model,
        val_loader,
        criterion
    )

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Save a copy whenever validation accuracy improves.

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        best_epoch = epoch + 1

        best_model_state = copy.deepcopy(
            model.state_dict()
        )


# 14.---------------- Restore Best Model ----------------

# Restore the checkpoint with the highest validation accuracy.

model.load_state_dict(best_model_state)

training_time = time.time() - start_time

print("\nModel Selection Results")
print(f"Best Epoch: {best_epoch}")
print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
print(f"Validation Loss at Best Epoch: {best_val_loss:.4f}")
print(f"Training Time: {training_time:.2f} seconds")


# 15.---------------- Final Test Evaluation ----------------

# Evaluate the selected model on the test set only once.

test_loss, test_accuracy = evaluate(
    model,
    test_loader,
    criterion
)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# 16.---------------- Classification Report ----------------

all_predictions = []
all_labels = []

model.eval()

with torch.no_grad():

    for batch_X, batch_y in test_loader:

        batch_X = batch_X.to(device)

        outputs = model(batch_X)

        predictions = (outputs > 0).int()

        all_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

        all_labels.extend(
            batch_y.numpy().astype(int)
        )

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# 17.---------------- Confusion Matrix ----------------

print("Confusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )
)


# 18.---------------- Save Best Model ----------------

# Save the selected weights and information about the experiment.

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": input_size,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "best_validation_loss": best_val_loss,
        "test_accuracy": test_accuracy
    },
    "imdb_model_selection_best.pth"
)

# Save the TF-IDF vectorizer because new reviews must use
# the same vocabulary and feature transformation.

joblib.dump(
    vectorizer,
    "imdb_tfidf_vectorizer.pkl"
)

print("\nModel and vectorizer saved successfully.")