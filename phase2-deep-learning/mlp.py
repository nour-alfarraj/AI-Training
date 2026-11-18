"""
Multilayer Perceptron (MLP) for IMDB Sentiment Classification.

1. Why do we need a specific weight initialization method for an activation function?
Different activation functions behave differently. Suitable weight initialization
helps keep activations and gradients stable during training and reduces the risk
of vanishing or exploding gradients.
He initialization is suitable for ReLU, while Xavier initialization is commonly
used with Tanh and can also be used for a linear output layer.

2. Why do we normalize data in a specific way for an activation function?
Normalization helps control feature scales and can make training more stable.
ReLU does not require one specific normalization method.
TfidfVectorizer applies L2 normalization by default, scaling each non-zero
review vector to have an L2 norm of 1.
"""

# 1.---------------- Import Libraries ----------------

import copy
import time
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix


# 2.---------------- Load Data ----------------

data = pd.read_csv("IMDB Dataset.csv")

# Convert sentiment labels into numerical values.
data["label"] = data["sentiment"].map({
    "positive": 1,
    "negative": 0
})

print(data.head())


# 3.---------------- Split Data ----------------

# Split the data into 80% training and 20% temporary data.
# Stratification preserves the original class proportions as closely as possible.

X_train, X_temp, y_train, y_temp = train_test_split(
    data["review"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)

# Split the temporary data equally into validation and testing sets.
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


# 4.---------------- TF-IDF Vectorization ----------------

# Convert text reviews into numerical features.
# Fit the vectorizer only on training data to prevent data leakage.

vectorizer = TfidfVectorizer(max_features=10000)

X_train = vectorizer.fit_transform(X_train)
X_val = vectorizer.transform(X_val)
X_test = vectorizer.transform(X_test)

# TfidfVectorizer applies L2 normalization by default.
# Each non-zero review vector has an L2 norm of 1.


# 5.---------------- Convert Data to Tensors ----------------

# TF-IDF produces sparse matrices.
# toarray() converts them into dense arrays for this MLP implementation.
# Dense arrays store all values, including zeros, so they require more memory.

X_train_tensor = torch.tensor(
    X_train.toarray(),
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val.toarray(),
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test.toarray(),
    dtype=torch.float32
)

# BCEWithLogitsLoss expects floating-point labels.

y_train_tensor = torch.tensor(
    y_train.to_numpy(),
    dtype=torch.float32
).view(-1, 1)

y_val_tensor = torch.tensor(
    y_val.to_numpy(),
    dtype=torch.float32
).view(-1, 1)

y_test_tensor = torch.tensor(
    y_test.to_numpy(),
    dtype=torch.float32
).view(-1, 1)

# Display the training tensor size and its memory usage.

print(f"Training tensor shape: {X_train_tensor.shape}")

print(
    f"Training tensor memory: "
    f"{X_train_tensor.numel() * X_train_tensor.element_size() / (1024 ** 3):.2f} GB"
)


# 6.---------------- Create Mini-Batches ----------------

# TensorDataset connects each review with its corresponding label.
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

# Mini-batch training processes a small group of reviews at each step.
# This reduces the amount of data processed in one training step
# compared with full-batch training.
# Note: the complete dense tensors are still stored in memory.

batch_size = 100

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)


# 7.---------------- Define MLP Model ----------------

class MLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        # The model contains two hidden layers with ReLU activation.
        # The output layer produces one raw score (logit) for binary classification.

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

        # Initialize weights according to the activation functions.
        # He initialization is suitable for layers followed by ReLU.
        # Xavier initialization is used for the linear output layer.

        for layer in self.model:

            if isinstance(layer, nn.Linear):

                if layer.out_features == 1:
                    nn.init.xavier_uniform_(layer.weight)

                else:
                    nn.init.kaiming_normal_(
                        layer.weight,
                        nonlinearity="relu"
                    )

                # Initialize biases to zero.
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.model(x)


# 8.---------------- Create Model ----------------

input_size = X_train_tensor.shape[1]

model = MLP(input_size)

print(model)


# 9.---------------- Define Loss Function ----------------

# BCEWithLogitsLoss combines Sigmoid and Binary Cross-Entropy.
# Therefore, we do not add a Sigmoid layer to the model.
# The loss function receives raw logits and numerical labels (0 or 1).

criterion = nn.BCEWithLogitsLoss()


# 10.---------------- Define Optimizer ----------------

# Adam updates the model weights using the calculated gradients.

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 11.---------------- Training with Early Stopping ----------------

epochs = 20

# Stop training if validation loss does not improve for 3 consecutive epochs.
patience = 3

# Track the best validation loss and the corresponding model weights.
best_val_loss = float("inf")
best_model_state = None
best_epoch = 0

epochs_without_improvement = 0

start_time = time.time()

for epoch in range(epochs):

    # Set the model to training mode.
    model.train()

    total_train_loss = 0.0

    # Process the training data one mini-batch at a time.
    for batch_X, batch_y in train_loader:

        # Forward pass: calculate predictions for the current batch.
        outputs = model(batch_X)

        # Calculate the loss between predictions and actual labels.
        loss = criterion(outputs, batch_y)

        # Clear gradients from the previous training step.
        optimizer.zero_grad()

        # Backward pass: calculate gradients.
        loss.backward()

        # Update model weights.
        optimizer.step()

        # Accumulate the loss weighted by the batch size.
        total_train_loss += loss.item() * batch_X.size(0)

    # Calculate average training loss for the epoch.
    train_loss = total_train_loss / len(train_dataset)

    # Switch to evaluation mode before checking validation performance.
    model.eval()

    total_val_loss = 0.0
    correct_predictions = 0

    # Disable gradient calculation because validation does not update weights.
    with torch.no_grad():

        # Evaluate validation data in mini-batches.
        # This avoids processing the entire validation set in one forward pass.

        for start in range(0, len(X_val_tensor), batch_size):

            batch_X = X_val_tensor[start:start + batch_size]
            batch_y = y_val_tensor[start:start + batch_size]

            # Obtain raw logits from the model.
            outputs = model(batch_X)

            # Calculate validation loss.
            loss = criterion(outputs, batch_y)

            total_val_loss += loss.item() * batch_X.size(0)

            # A logit greater than zero corresponds to a positive prediction.
            predictions = (outputs > 0).float()

            correct_predictions += (
                predictions == batch_y
            ).sum().item()

    # Calculate average validation loss and accuracy.
    val_loss = total_val_loss / len(X_val_tensor)

    val_accuracy = correct_predictions / len(X_val_tensor)

    print(
        f"Epoch {epoch + 1}/{epochs}, "
        f"Train Loss: {train_loss:.4f}, "
        f"Validation Loss: {val_loss:.4f}, "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    # Save the model whenever validation loss improves.
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        # Keep a separate copy of the best model weights.
        best_model_state = copy.deepcopy(model.state_dict())

        best_epoch = epoch + 1

        # Reset the counter because validation loss improved.
        epochs_without_improvement = 0

    else:

        # Count consecutive epochs without validation loss improvement.
        epochs_without_improvement += 1

    # Stop training if validation loss does not improve for 'patience' epochs.
    if epochs_without_improvement >= patience:

        print(
            f"Early stopping triggered at epoch {epoch + 1}."
        )

        break


# Restore the weights from the epoch with the lowest validation loss.
model.load_state_dict(best_model_state)

training_time = time.time() - start_time

print(f"\nBest Epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print(f"Training Time: {training_time:.2f} seconds")


# 12.---------------- Evaluate on Test Data ----------------

# Evaluate the restored best model on the separate test set.
# The test set is not used to update weights or select the best epoch.

model.eval()

all_predictions = []

with torch.no_grad():

    # Evaluate test data in mini-batches.

    for start in range(0, len(X_test_tensor), batch_size):

        batch_X = X_test_tensor[start:start + batch_size]

        # Obtain raw logits.
        outputs = model(batch_X)

        # Convert logits into binary predictions.
        predictions = (outputs > 0).int()

        all_predictions.extend(
            predictions.cpu().numpy().flatten()
        )

# Calculate test accuracy.
test_accuracy = (
    (torch.tensor(all_predictions).view(-1, 1) == y_test_tensor.int())
    .float()
    .mean()
    .item()
)

print(f"Test Accuracy: {test_accuracy:.4f}")


# 13.---------------- Classification Report ----------------

# Display precision, recall, F1-score, and support for each class.

print(
    classification_report(
        y_test,
        all_predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)


# 14.---------------- Confusion Matrix ----------------

# Display correct and incorrect predictions for both classes.

print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        all_predictions
    )
)

"""
Mini-Batch Training and Early Stopping — Results Comparison
| Metric                  | Before          | After |

| Training method         | Full-batch      | Mini-batch (batch size = 100) |
| Epochs completed        | 20              | 4 |
| Training time           | 176.50 seconds  | 34.22 seconds |
| Test Accuracy           | 88.34%          | 90.16% |


Observations:
- Mini-batch training processes 100 samples at a time and updates the model's weights after each batch.
- Training became faster, taking 34.22 seconds instead of 176.50 seconds.
- Early Stopping monitored the validation loss and stopped training when it failed to improve for 3 consecutive epochs.
- The best model was saved from Epoch 1 and restored after training.
- Test Accuracy improved from 88.34% to 90.16% in this experiment.
- Mini-batch training does not eliminate the memory problem because the entire dense TF-IDF training matrix is still stored in memory.
Conclusion: Mini-batch training and Early Stopping reduced training time and improved test accuracy in this experiment. However, mini-batching alone does not solve the memory issue caused by converting sparse TF-IDF data into a dense matrix.

Note: The comparison changes both the training method and the use of Early Stopping, so the improvement cannot be attributed to either change alone.
"""