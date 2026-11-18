# IMDB MLP classifier using techniques to reduce numerical instability
# and overfitting (He/Xavier init, gradient clipping, dropout, weight
# decay, early stopping), compared against the plain original MLP.
# See NOTES.md for the theory (vanishing/exploding gradients, and the
# regularization techniques used here).

import copy  # Creates an independent copy of the model's weights so the best weights can be restored later.
import random

import numpy as np
import pandas as pd

import torch  # Provides tensors, mathematical operations, and tools for training neural networks.
import torch.nn as nn  # Provides neural network components such as Linear, ReLU, and Dropout.

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import TensorDataset, DataLoader


# 1.---------------- Set Random Seeds ----------------
# Makes results reproducible, especially for comparing original vs. regularized.

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# 2.---------------- Load the Data ----------------

data = pd.read_csv("IMDB Dataset.csv")

data["label"] = data["sentiment"].map({
    "positive": 1,
    "negative": 0
})

print(data.head())


# 3.---------------- Split the Data ----------------

X_train, X_test, y_train, y_test = train_test_split(
    data["review"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# Split part of the training data for validation.
# The test set remains untouched until final evaluation.

X_train, X_val, y_train, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.125,
    random_state=42,
    stratify=y_train
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# 4.---------------- Convert Text to Numbers Using TF-IDF ----------------

vectorizer = TfidfVectorizer(
    max_features=10000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

# fit_transform on training only, transform-only on val/test, so the
# vocabulary and IDF values come from training data alone (no leakage).


# 5.---------------- Convert TF-IDF to PyTorch Tensors ----------------

X_train_tensor = torch.tensor(
    X_train_tfidf.toarray(),  # Converts the sparse TF-IDF matrix into a dense NumPy array.
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val_tfidf.toarray(),
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test_tfidf.toarray(),
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.to_numpy(),  # Converts the Pandas Series into a NumPy array.
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val.to_numpy(),
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test.to_numpy(),
    dtype=torch.float32
)


# 6.---------------- Build the Original MLP ----------------

class OriginalMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.model = nn.Sequential(
            # Sequential passes the data through the layers in order.
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),  # Converts 128 input features into 64 output features.
            nn.ReLU(),
            nn.Linear(64, 1)
        )

        # Initialize the weights: Kaiming for ReLU hidden layers, Xavier
        # for the output layer (ReLU itself has no weights/biases to init).

        for layer in self.model:
            if isinstance(layer, nn.Linear):  # Check whether the layer is a Linear layer.

                if layer.out_features == 1:
                    nn.init.xavier_uniform_(layer.weight)

                else:
                    nn.init.kaiming_normal_(
                        layer.weight,
                        nonlinearity="relu"
                    )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.model(x)


# 7.---------------- Build the Regularized MLP ----------------

class RegularizedMLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),  # Randomly disables 30% of activations during training to help reduce overfitting.
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(64, 1)
        )
        # model.train() activates Dropout; model.eval() disables it so
        # evaluation always uses the full network, consistently.

        # Initialize the weights

        for layer in self.model:
            if isinstance(layer, nn.Linear):

                if layer.out_features == 1:
                    nn.init.xavier_uniform_(layer.weight)

                else:
                    nn.init.kaiming_normal_(
                        layer.weight,
                        nonlinearity="relu"
                    )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.model(x)


# 8.---------------- Prepare the Models and Training Settings ----------------

input_size = X_train_tensor.shape[1]

criterion = nn.BCEWithLogitsLoss()
# Measures the difference between the model's predictions and the correct labels.
# It combines Sigmoid and Binary Cross-Entropy in a numerically stable way.

BATCH_SIZE = 64
EPOCHS = 20
PATIENCE = 3
MAX_GRAD_NORM = 1.0

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)  # Pairs each review with its correct label for training.

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True  # Shuffles the order of training samples.
)  # Processes the training data in batches instead of all at once.
# BATCH_SIZE = samples per batch; EPOCHS = max passes over the full dataset.


# 9.---------------- Training Function ----------------

def train_model(model, optimizer, use_gradient_clipping):

    best_val_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0
    # best_val_loss starts at infinity so the first real loss replaces
    # it; best_model_state is a deepcopy snapshot of the weights taken
    # whenever validation loss improves, so later updates don't affect
    # it; training stops early once PATIENCE epochs pass with no
    # improvement to best_val_loss.

    for epoch in range(EPOCHS):

        # Training

        model.train()

        total_train_loss = 0.0  # Starts at 0.0 because no batches have been processed yet. The loss from each batch is added afterward.

        for inputs, labels in train_loader:

            # Forward pass

            outputs = model(inputs).squeeze(-1)

            # Calculate loss

            loss = criterion(outputs, labels)

            # Backpropagation

            optimizer.zero_grad()
            loss.backward()

            # Prevent excessively large gradients

            if use_gradient_clipping:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=MAX_GRAD_NORM
                )

            # Update weights

            optimizer.step()

            total_train_loss += loss.item() * len(labels)  # Multiply the batch loss by the number of samples in the batch to calculate the weighted average loss across all training samples.

        train_loss = total_train_loss / len(train_dataset)

        # Validation

        model.eval()

        with torch.no_grad():

            val_outputs = model(X_val_tensor).squeeze(-1)

            val_loss = criterion(
                val_outputs,
                y_val_tensor
            ).item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "  # +1 is used because Python indexing starts at zero, while we want the first epoch to be displayed as 1.
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        # Save the best model

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            # Reset the counter because validation loss improved.
            epochs_without_improvement = 0

        else:

            # Increase the counter because validation loss did not improve.
            epochs_without_improvement += 1

        # Early stopping

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping triggered.")
            break

    # Restore the best weights

    model.load_state_dict(best_model_state)

    print(f"Best Validation Loss: {best_val_loss:.4f}")

    return model


# 10.---------------- Evaluate the Model ----------------

def evaluate_model(model, model_name):

    model.eval()

    with torch.no_grad():

        outputs = model(X_test_tensor).squeeze(-1)

        # A logit greater than zero corresponds to a probability
        # greater than 0.5 after applying Sigmoid.
        predictions = (outputs > 0).float()

        accuracy = (
            predictions == y_test_tensor
        ).float().mean().item()

    print(f"\n{model_name}")
    print(f"Test Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test_tensor.numpy(),
            predictions.numpy(),
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test_tensor.numpy(),
        predictions.numpy()
    )

    print("Confusion Matrix:")
    print(cm)

    return accuracy


# 11.---------------- Train the Original MLP ----------------

print("\n========== Original MLP ==========")

torch.manual_seed(SEED)

original_model = OriginalMLP(input_size)

original_optimizer = torch.optim.Adam(
    original_model.parameters(),
    lr=0.001
)

original_model = train_model(
    original_model,
    original_optimizer,
    use_gradient_clipping=False
)

original_accuracy = evaluate_model(
    original_model,
    "Original MLP"
)


# 12.---------------- Train the Regularized MLP ----------------

print("\n========== Regularized MLP ==========")

torch.manual_seed(SEED)

regularized_model = RegularizedMLP(input_size)

regularized_optimizer = torch.optim.Adam(
    regularized_model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

regularized_model = train_model(
    regularized_model,
    regularized_optimizer,
    use_gradient_clipping=True
)

regularized_accuracy = evaluate_model(
    regularized_model,
    "Regularized MLP"
)


# 13.---------------- Compare the Results ----------------

print("\n========== Final Comparison ==========")

print(f"Original MLP Test Accuracy: {original_accuracy:.4f}")

print(
    f"Regularized MLP Test Accuracy: "
    f"{regularized_accuracy:.4f}"
)

difference = regularized_accuracy - original_accuracy

print(f"Accuracy Difference: {difference:+.4f}")

if difference > 0:

    print("The regularized MLP achieved higher test accuracy.")

elif difference < 0:

    print("The original MLP achieved higher test accuracy.")

else:

    print("Both models achieved the same test accuracy.")


# 14.---------------- Save the Regularized Model ----------------

torch.save(
    regularized_model.state_dict(),
    "imdb_mlp_regularized.pth"
)

print("\nRegularized model saved successfully.")