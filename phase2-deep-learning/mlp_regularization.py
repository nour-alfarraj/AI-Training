"""
1. VANISHING AND EXPLODING GRADIENTS
------------------------------------

Vanishing Gradients:
Vanishing gradients occur when gradients become extremely small
during backpropagation. As a result, the weights receive very
small updates, and the earlier layers learn very slowly or may
nearly stop learning.

Exploding Gradients:
Exploding gradients occur when gradients become extremely large
during backpropagation. This causes excessively large weight
updates and makes training unstable. Numerical errors such as
inf or NaN may occur.

Causes and Numerical Stability:
Backpropagation involves multiplying derivatives across multiple
layers. Repeated multiplication by small values can produce
extremely small gradients, while multiplication by large values
can produce extremely large gradients.

Computers use floating-point numbers with limited precision and
range. Very small values may cause underflow, while very large
values may cause overflow.


2. TECHNIQUES TO AVOID VANISHING AND EXPLODING GRADIENTS
---------------------------------------------------------

1. ReLU Activation:
ReLU helps reduce the vanishing gradient problem compared with
Sigmoid in many deep networks. However, it does not eliminate
the problem completely.

2. Proper Weight Initialization:
Xavier initialization is commonly used with Sigmoid and Tanh,
while He (Kaiming) initialization is commonly used with ReLU.
These methods help maintain suitable activation and gradient
scales during training.

3. Gradient Clipping:
Gradient clipping limits the magnitude of gradients before
updating the weights. It helps reduce the risk of exploding
gradients.

4. Normalization Techniques:
Techniques such as Batch Normalization can improve training
stability, but they do not guarantee that vanishing or exploding
gradients will be eliminated.


3. MAIN REGULARIZATION TECHNIQUES
----------------------------------

Regularization techniques help reduce overfitting and improve
a model's ability to generalize to unseen data.

1. L1 Regularization:
Adds a penalty based on the absolute values of the weights
and may encourage some weights to become zero.

2. L2 Regularization (Weight Decay):
Penalizes large weights and encourages smaller weight values.

3. Dropout:
Randomly disables some neurons during training to reduce
over-reliance on specific neurons.

4. Early Stopping:
Stops training when validation loss stops improving and
restores the weights from the best epoch.

5. Data Augmentation:
Creates modified training examples while preserving their
correct labels to improve generalization.

6. Reducing Model Complexity:
Reducing the number of layers or neurons can lower the risk
of overfitting, although excessive reduction may cause
underfitting.


4. IMDB MLP CLASSIFICATION EXPERIMENT
--------------------------------------

Objective:
Implement an IMDB MLP classifier using techniques to reduce
numerical instability and overfitting, then compare its test
accuracy with the original model.

Input Representation:
TF-IDF with a maximum of 10,000 features.

Dataset Split:
Training: 35,000 reviews
Validation: 5,000 reviews
Testing: 10,000 reviews

Model Architecture:
Input: 10,000 features
Hidden layer 1: 128 neurons + ReLU
Hidden layer 2: 64 neurons + ReLU
Output: 1 logit

Techniques Applied:
- ReLU activation
- He initialization for hidden layers
- Xavier initialization for the output layer
- Gradient clipping with max_norm = 1.0
- Dropout with p = 0.3
- Weight decay = 0.0001
- Early stopping with patience = 3
- Best model checkpoint based on validation loss

Loss Function:
BCEWithLogitsLoss

Optimizer:
Adam with learning rate = 0.001
"""

import copy  # Creates an independent copy of the model's weights so the best weights can be restored later.
import random

import numpy as np
import pandas as pd

import torch  # Provides tensors, mathematical operations, and tools for training neural networks.
import torch.nn as nn  # Provides neural network components such as Linear, ReLU, and Dropout.

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix

"""
These metrics are used to evaluate the model after training:

- classification_report: Displays Precision, Recall, F1-score, and Support.
- confusion_matrix: Shows the number of correct and incorrect predictions for each class.
"""

from torch.utils.data import TensorDataset, DataLoader

"""
TensorDataset:
Pairs each input sample with its correct label.

DataLoader:
Divides the dataset into smaller batches so the model can process
the training data in batches instead of all at once.
"""


# 1.---------------- Set Random Seeds ----------------

"""
The main goal is to make the results reproducible, especially
when comparing the original model with the regularized model.
"""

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

"""
Important: We fit TF-IDF only on the training data.

Training:
fit_transform

Validation and Testing:
transform only

This helps prevent data leakage by ensuring that the vocabulary
and IDF values are learned from the training data only.
"""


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

"""
Data conversion pipeline:

TF-IDF sparse matrix
        ↓
Dense NumPy array
        ↓
PyTorch Tensor
        ↓
MLP
"""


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

        # Initialize the weights

        """
        Each Linear layer has trainable weights and biases.
        These parameters affect how the network learns, so they
        need suitable initial values before training.

        We use two initialization methods:

        - Kaiming Initialization: For hidden layers that use ReLU.
        - Xavier Initialization: For the output layer in this design.
        """

        for layer in self.model:
            if isinstance(layer, nn.Linear):  # Check whether the layer is a Linear layer.

                if layer.out_features == 1:
                    # Use Xavier Initialization for the output layer.
                    nn.init.xavier_uniform_(layer.weight)

                else:
                    # Use Kaiming Initialization for layers that use ReLU.
                    nn.init.kaiming_normal_(
                        layer.weight,
                        nonlinearity="relu"
                    )

                """
                Not every layer has trainable weights and biases.
                For example, ReLU does not have weights or biases.

                A Linear layer calculates values using weights and
                biases. ReLU then applies a simple mathematical
                operation to each value.

                ReLU does not need to learn weights or biases to
                perform this operation. It applies the same rule
                to the values it receives.
                """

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
        """
        During training, we use:
        model.train()

        This activates Dropout.

        During evaluation, we use:
        model.eval()

        This stops Dropout from randomly disabling activations
        and uses the full network according to PyTorch's Dropout
        behavior. This allows us to evaluate the model consistently.
        """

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


"""
Original MLP:

10,000 inputs
     ↓
128 neurons
     ↓
ReLU
     ↓
64 neurons
     ↓
ReLU
     ↓
1 output

The regularized MLP adds Dropout after the hidden layers.
"""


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

"""
What is the difference between BATCH_SIZE = 64 and EPOCHS = 20?

BATCH_SIZE:
The number of training samples processed in one batch.

EPOCHS:
The maximum number of times the model can pass through the
entire training dataset.
"""


# 9.---------------- Training Function ----------------

def train_model(model, optimizer, use_gradient_clipping):

    best_val_loss = float("inf")
    best_model_state = None
    epochs_without_improvement = 0

    """
    best_val_loss:
    Stores the lowest validation loss achieved so far.
    It starts at infinity so the first finite validation loss
    can become the best validation loss.

    best_model_state:
    Stores an independent copy of the model's weights and biases
    whenever the validation loss improves.

    model.state_dict():
    Returns the model's current learnable parameters, including
    the weights and biases.

    copy.deepcopy(...):
    Creates an independent copy of those parameter values so
    later training updates do not change the saved copy.

    epochs_without_improvement:
    Counts consecutive epochs without an improvement in validation
    loss. The counter resets to zero whenever validation loss
    improves.

    Early Stopping:
    If validation loss fails to improve for PATIENCE consecutive
    epochs, training stops early. With PATIENCE = 3, training
    stops after three consecutive epochs without improvement.
    """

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


"""
Results and Discussion

This section summarizes the results observed in the experiment.
The exact accuracy values and evaluation metrics are printed
during execution.

When interpreting the results, compare the test accuracy,
Precision, Recall, F1-score, and confusion matrices of both
models.

A lower test accuracy does not automatically mean that
regularization is ineffective. Its impact depends on the
dataset, model architecture, and regularization settings.

Gradient magnitudes were not measured directly, so the results
do not establish whether vanishing or exploding gradients
occurred during training.
"""