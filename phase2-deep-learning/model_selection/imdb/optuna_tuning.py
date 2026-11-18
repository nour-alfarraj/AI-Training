# 1.---------------- Import Libraries ----------------

import copy
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import optuna
import joblib

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


# 2.---------------- Set Random Seeds ----------------

# Use fixed seeds to improve reproducibility.

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# 3.---------------- Select Device ----------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# 4.---------------- Load Data ----------------

data = pd.read_csv("IMDB Dataset.csv")

# Convert sentiment labels into numerical values.
# Positive = 1, Negative = 0.

data["label"] = data["sentiment"].map({
    "positive": 1,
    "negative": 0
})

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

# Split the temporary data equally into validation and test sets.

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

# Fit TF-IDF only on training data to prevent data leakage.

vectorizer = TfidfVectorizer(max_features=10000)

X_train = vectorizer.fit_transform(X_train)
X_val = vectorizer.transform(X_val)
X_test = vectorizer.transform(X_test)


# 7.---------------- Create Sparse Dataset ----------------

class SparseTextDataset(Dataset):

    def __init__(self, features, labels):

        self.features = features

        self.labels = np.asarray(
            labels,
            dtype=np.float32
        )

    def __len__(self):

        return self.features.shape[0]

    def __getitem__(self, idx):

        # Convert only the requested review into a dense vector.

        review = self.features[idx].toarray().ravel()
        review = review.astype(np.float32)

        label = self.labels[idx]

        return (
            torch.from_numpy(review),
            torch.tensor(label, dtype=torch.float32)
        )


# Create separate datasets.

train_dataset = SparseTextDataset(X_train, y_train)
val_dataset = SparseTextDataset(X_val, y_val)
test_dataset = SparseTextDataset(X_test, y_test)


# 8.---------------- Create DataLoaders ----------------

batch_size = 100

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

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

        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

        # He initialization for hidden layers followed by ReLU.
        # Xavier initialization for the output layer.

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


# 10.---------------- Define Training Function ----------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for batch_X, batch_y in loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device).unsqueeze(1)

        # Forward pass.

        outputs = model(batch_X)

        # Calculate binary classification loss.

        loss = criterion(outputs, batch_y)

        # Backpropagation and weight update.

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        actual_batch_size = batch_X.size(0)

        total_loss += loss.item() * actual_batch_size

        predictions = (outputs > 0).float()

        correct_predictions += (
            predictions == batch_y
        ).sum().item()

        total_samples += actual_batch_size

    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# 11.---------------- Define Evaluation Function ----------------

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device).unsqueeze(1)

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            actual_batch_size = batch_X.size(0)

            total_loss += loss.item() * actual_batch_size

            predictions = (outputs > 0).float()

            correct_predictions += (
                predictions == batch_y
            ).sum().item()

            total_samples += actual_batch_size

    average_loss = total_loss / total_samples
    accuracy = correct_predictions / total_samples

    return average_loss, accuracy


# 12.---------------- Set Up Optuna ----------------

input_size = X_train.shape[1]

criterion = nn.BCEWithLogitsLoss()

# Use 10 epochs initially to keep the search manageable.

num_epochs = 10

# Number of different hyperparameter configurations to try.

num_trials = 10

print(f"Number of Optuna trials: {num_trials}")
print(f"Epochs per trial: {num_epochs}")


# 13.---------------- Define Objective Function ----------------

def objective(trial):

    # Optuna selects a learning rate from a logarithmic range.
    # This allows it to explore both small and large values.

    lr = trial.suggest_float(
        "learning_rate",
        1e-4,
        1.0,
        log=True
    )

    # Reset random seeds for reproducible model initialization.

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Create a fresh model for each trial.

    model = MLP(input_size).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(num_epochs):

        # Train for one epoch.

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # Evaluate on validation data.

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        # Save the best checkpoint for this trial.

        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_state = copy.deepcopy(
                model.state_dict()
            )

        # Report the best validation accuracy observed so far.
        # Optuna can use these intermediate results for pruning.

        trial.report(best_val_accuracy, epoch)

        if trial.should_prune():

            raise optuna.TrialPruned()

    # Save the best checkpoint for this trial.

    trial.set_user_attr("best_epoch", best_epoch)
    trial.set_user_attr("best_val_loss", best_val_loss)

    torch.save(
        best_state,
        f"optuna_trial_{trial.number}_best.pth"
    )

    print(
        f"Trial {trial.number} | "
        f"Learning Rate: {lr:.6f} | "
        f"Best Epoch: {best_epoch} | "
        f"Validation Accuracy: {best_val_accuracy:.4f}"
    )

    # Optuna attempts to maximize this value.

    return best_val_accuracy


# 14.---------------- Run the Optimization ----------------

# Maximize validation accuracy.
# MedianPruner may stop trials that are performing poorly.

study = optuna.create_study(
    direction="maximize",
    pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=3
    )
)

start_time = time.time()

study.optimize(
    objective,
    n_trials=num_trials
)

optimization_time = time.time() - start_time


# 15.---------------- Display the Best Results ----------------

best_trial = study.best_trial

print("\n===== Optuna Results =====")

print(
    "Best Learning Rate:",
    best_trial.params["learning_rate"]
)

print(
    "Best Validation Accuracy:",
    round(best_trial.value, 4)
)

print(
    "Best Epoch:",
    best_trial.user_attrs["best_epoch"]
)

print(
    "Best Validation Loss:",
    round(best_trial.user_attrs["best_val_loss"], 4)
)

print(
    f"Optimization Time: {optimization_time:.2f} seconds"
)


# 16.---------------- Load the Best Trial Model ----------------

best_model = MLP(input_size).to(device)

best_state = torch.load(
    f"optuna_trial_{best_trial.number}_best.pth",
    map_location=device,
    weights_only=True
)

best_model.load_state_dict(best_state)


# 17.---------------- Evaluate on Test Data ----------------

# Evaluate the selected model on the test set only after tuning.

test_loss, test_accuracy = evaluate(
    best_model,
    test_loader,
    criterion
)

print("\n===== Final Test Results =====")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# 18.---------------- Save the Best Model ----------------

torch.save(
    {
        "model_state_dict": best_model.state_dict(),
        "input_size": input_size,
        "best_learning_rate": best_trial.params["learning_rate"],
        "best_epoch": best_trial.user_attrs["best_epoch"],
        "best_validation_accuracy": best_trial.value,
        "best_validation_loss": best_trial.user_attrs["best_val_loss"],
        "test_accuracy": test_accuracy,
        "test_loss": test_loss
    },
    "imdb_optuna_best_model.pth"
)

# Save the TF-IDF vectorizer for future predictions.

joblib.dump(
    vectorizer,
    "imdb_optuna_tfidf_vectorizer.pkl"
)

print("\nBest model saved to imdb_optuna_best_model.pth")
print("TF-IDF vectorizer saved successfully.")