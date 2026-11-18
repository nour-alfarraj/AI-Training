# 1.---------------- Imports ----------------

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

from torch.utils.data import Dataset, DataLoader


# 2.---------------- Configuration ----------------

RANDOM_STATE = 42
BATCH_SIZE = 100
EPOCHS = 5  # Start with 5 epochs; increase to 10 for the full experiment.
MAX_FEATURES = 10000
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)

print(f"Using device: {DEVICE}")
print(f"Epochs per experiment: {EPOCHS}")


# 3.---------------- Load Dataset ----------------

df = pd.read_csv("IMDB Dataset.csv")

print(f"Total samples: {len(df)}")


# 4.---------------- Prepare Labels ----------------

# Convert sentiment labels into numbers:
# positive = 1
# negative = 0

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

X = df["review"].values
y = df["sentiment"].values.astype(np.float32)


# 5.---------------- Train / Validation / Test Split ----------------

# Split the dataset into 80% training and 20% temporary data.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Divide the remaining 20% equally:
# 10% validation and 10% testing.

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nDataset split:")
print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Testing samples: {len(X_test)}")


# 6.---------------- TF-IDF Vectorization ----------------

# Fit TF-IDF on training data only to avoid data leakage.

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF shapes:")
print(f"Train: {X_train_tfidf.shape}")
print(f"Validation: {X_val_tfidf.shape}")
print(f"Test: {X_test_tfidf.shape}")


# 7.---------------- PyTorch Dataset ----------------

class IMDBDataset(Dataset):

    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        # Convert one sparse TF-IDF row into a dense vector.
        features = self.features[index].toarray().flatten()

        features = torch.tensor(
            features,
            dtype=torch.float32
        )

        label = torch.tensor(
            self.labels[index],
            dtype=torch.float32
        )

        return features, label


# 8.---------------- DataLoaders ----------------

train_dataset = IMDBDataset(X_train_tfidf, y_train)
val_dataset = IMDBDataset(X_val_tfidf, y_val)
test_dataset = IMDBDataset(X_test_tfidf, y_test)

# Use a separate generator so that training shuffle order
# starts from the same seed in each experiment.

def create_train_loader():

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )


train_loader = create_train_loader()

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# 9.---------------- Activation Functions ----------------

def get_activation(name):

    if name == "LeakyReLU":
        return nn.LeakyReLU(negative_slope=0.01)

    elif name == "PReLU":
        return nn.PReLU()

    elif name == "SELU":
        return nn.SELU()

    elif name == "GELU":
        return nn.GELU()

    elif name == "Softplus":
        return nn.Softplus()

    elif name == "Swish":
        # Swish is also known as SiLU.
        return nn.SiLU()

    else:
        raise ValueError(
            f"Unknown activation function: {name}"
        )


# 10.---------------- MLP Model ----------------

class MLP(nn.Module):

    def __init__(self, input_size, activation_name):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            get_activation(activation_name),

            nn.Linear(128, 64),
            get_activation(activation_name),

            nn.Linear(64, 1)
        )

        self.initialize_weights()

    def initialize_weights(self):

        # Use the same initialization rule across activations.
        # This helps keep the initialization procedure controlled.
        # It is not necessarily the optimal initialization for every
        # activation, especially SELU.

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(module.weight)

                nn.init.zeros_(module.bias)

    def forward(self, x):

        return self.network(x)


# 11.---------------- Optimizers ----------------

def get_optimizer(name, model):

    if name == "SGD":

        return torch.optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE
        )

    elif name == "SGD_Momentum":

        return torch.optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9
        )

    elif name == "SGD_Nesterov":

        return torch.optim.SGD(
            model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.9,
            nesterov=True
        )

    elif name == "Adam":

        return torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

    elif name == "RMSProp":

        return torch.optim.RMSprop(
            model.parameters(),
            lr=LEARNING_RATE
        )

    elif name == "AMSGrad":

        return torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE,
            amsgrad=True
        )

    else:
        raise ValueError(
            f"Unknown optimizer: {name}"
        )


# 12.---------------- Evaluation Function ----------------

def evaluate(model, data_loader, criterion):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels in data_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features).squeeze(1)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            # Convert logits into probabilities.
            probabilities = torch.sigmoid(outputs)

            predictions = (
                probabilities >= 0.5
            ).int()

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = total_loss / len(data_loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return average_loss, accuracy


# 13.---------------- Training Function ----------------

def train_experiment(
    experiment_name,
    activation_name="GELU",
    optimizer_name="Adam"
):

    print(f"\n{'=' * 60}")
    print(f"Experiment: {experiment_name}")
    print(f"Activation: {activation_name}")
    print(f"Optimizer: {optimizer_name}")
    print(f"{'=' * 60}")

    # Reset the random seed so each experiment starts
    # with a reproducible initialization procedure.

    torch.manual_seed(RANDOM_STATE)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    model = MLP(
        input_size=MAX_FEATURES,
        activation_name=activation_name
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = get_optimizer(
        optimizer_name,
        model
    )

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    best_weights = copy.deepcopy(
        model.state_dict()
    )

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        for features, labels in train_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            # Clear gradients from the previous batch.
            optimizer.zero_grad()

            # Forward pass.
            outputs = model(features).squeeze(1)

            # Calculate binary classification loss.
            loss = criterion(outputs, labels)

            # Backpropagation.
            loss.backward()

            # Update model parameters.
            optimizer.step()

            running_loss += (
                loss.item() * labels.size(0)
            )

        train_loss = (
            running_loss / len(train_loader.dataset)
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )

        # Save the checkpoint with the best validation accuracy.
        # If accuracy ties, prefer the lower validation loss.

        if (
            val_accuracy > best_val_accuracy
            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        ):

            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_weights = copy.deepcopy(
                model.state_dict()
            )

    elapsed_time = time.time() - start_time

    model.load_state_dict(best_weights)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation accuracy: {best_val_accuracy:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Training time: {elapsed_time:.2f} seconds")

    return {
        "experiment": experiment_name,
        "activation": activation_name,
        "optimizer": optimizer_name,
        "best_epoch": best_epoch,
        "val_accuracy": best_val_accuracy,
        "val_loss": best_val_loss,
        "training_time_seconds": elapsed_time,
        "model_weights": best_weights
    }


# 14.---------------- Experiment 1: Activation Functions ----------------

# Keep the optimizer fixed while comparing activations.

activation_functions = [
    "LeakyReLU",
    "PReLU",
    "SELU",
    "GELU",
    "Softplus",
    "Swish"
]

activation_results = []

for activation_name in activation_functions:

    result = train_experiment(
        experiment_name=f"Activation: {activation_name}",
        activation_name=activation_name,
        optimizer_name="Adam"
    )

    activation_results.append(result)


# 15.---------------- Activation Results ----------------

activation_table = pd.DataFrame([
    {
        "Activation": result["activation"],
        "Best Epoch": result["best_epoch"],
        "Validation Accuracy": result["val_accuracy"],
        "Validation Loss": result["val_loss"],
        "Training Time (seconds)": result["training_time_seconds"]
    }
    for result in activation_results
])

activation_table = activation_table.sort_values(
    by=["Validation Accuracy", "Validation Loss"],
    ascending=[False, True]
)

print("\n\nActivation Function Results:")
print(activation_table.to_string(index=False))

activation_table.to_csv(
    "activation_results.csv",
    index=False
)

best_activation = activation_table.iloc[0]["Activation"]

print(f"\nBest activation: {best_activation}")


# 16.---------------- Experiment 2: Optimizers ----------------

# Keep the activation fixed while comparing optimizers.

optimizers = [
    "SGD",
    "SGD_Momentum",
    "SGD_Nesterov",
    "Adam",
    "RMSProp",
    "AMSGrad"
]

optimizer_results = []

for optimizer_name in optimizers:

    result = train_experiment(
        experiment_name=f"Optimizer: {optimizer_name}",
        activation_name="GELU",
        optimizer_name=optimizer_name
    )

    optimizer_results.append(result)


# 17.---------------- Optimizer Results ----------------

optimizer_table = pd.DataFrame([
    {
        "Optimizer": result["optimizer"],
        "Best Epoch": result["best_epoch"],
        "Validation Accuracy": result["val_accuracy"],
        "Validation Loss": result["val_loss"],
        "Training Time (seconds)": result["training_time_seconds"]
    }
    for result in optimizer_results
])

optimizer_table = optimizer_table.sort_values(
    by=["Validation Accuracy", "Validation Loss"],
    ascending=[False, True]
)

print("\n\nOptimizer Results:")
print(optimizer_table.to_string(index=False))

optimizer_table.to_csv(
    "optimizer_results.csv",
    index=False
)

best_optimizer = optimizer_table.iloc[0]["Optimizer"]

print(f"\nBest optimizer: {best_optimizer}")


# 18.---------------- Final Model Training ----------------

# Combine the best activation and optimizer selected from
# the separate validation experiments.
#
# This is a candidate combination, not a guarantee that
# it is the globally best activation-optimizer pair.

final_model = MLP(
    input_size=MAX_FEATURES,
    activation_name=best_activation
).to(DEVICE)

final_criterion = nn.BCEWithLogitsLoss()

final_optimizer = get_optimizer(
    best_optimizer,
    final_model
)

best_final_accuracy = -1.0
best_final_loss = float("inf")
best_final_epoch = 0

final_best_weights = copy.deepcopy(
    final_model.state_dict()
)

print("\nTraining final candidate configuration...")

for epoch in range(EPOCHS):

    final_model.train()

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        final_optimizer.zero_grad()

        outputs = final_model(features).squeeze(1)

        loss = final_criterion(outputs, labels)

        loss.backward()

        final_optimizer.step()

    val_loss, val_accuracy = evaluate(
        final_model,
        val_loader,
        final_criterion
    )

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if (
        val_accuracy > best_final_accuracy
        or (
            val_accuracy == best_final_accuracy
            and val_loss < best_final_loss
        )
    ):

        best_final_accuracy = val_accuracy
        best_final_loss = val_loss
        best_final_epoch = epoch + 1

        final_best_weights = copy.deepcopy(
            final_model.state_dict()
        )

final_model.load_state_dict(final_best_weights)

print(f"\nBest final epoch: {best_final_epoch}")
print(f"Best final validation accuracy: {best_final_accuracy:.4f}")


# 19.---------------- Final Test Evaluation ----------------

# Use the test set only after model selection is complete.

test_loss, test_accuracy = evaluate(
    final_model,
    test_loader,
    final_criterion
)

print("\nFinal Test Results:")
print(f"Selected activation: {best_activation}")
print(f"Selected optimizer: {best_optimizer}")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")


# 20.---------------- Save Final Model ----------------

torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "activation": best_activation,
        "optimizer": best_optimizer,
        "test_accuracy": test_accuracy
    },
    "best_activation_optimizer_model.pth"
)

print("\nFinal model saved successfully.")
print("Results saved to activation_results.csv and optimizer_results.csv")

"""
Results Summary

- Activation Functions: Tested LeakyReLU, PReLU, SELU, GELU, Softplus, and Swish. Softplus achieved the highest validation accuracy (**90.28%**).
- Optimizers: Tested SGD, SGD with Momentum, SGD with Nesterov, Adam, RMSProp, and AMSGrad. RMSProp achieved the highest validation accuracy (**90.64%**).
- Final Model: Combined Softplus and RMSProp.
- Test Results: Test Accuracy = 90.40%, Test Loss = 0.2462.
- Conclusion: Softplus and RMSProp performed best in the experiments under the tested settings.
"""