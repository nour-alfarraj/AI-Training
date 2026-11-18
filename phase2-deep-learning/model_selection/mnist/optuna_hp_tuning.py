import torch
from torch import nn
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms
import copy
import optuna
from pathlib import Path


# Define the main Phase 2 directory
PHASE2_DIR = Path(__file__).resolve().parents[2]

# Define the shared MNIST dataset directory
DATA_DIR = PHASE2_DIR / "data"


# 1.---------------- Load the Data ----------------

transform = transforms.ToTensor()

full_train_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=False,
    download=True,
    transform=transform
)


# 2.---------------- Split the Data ----------------

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [55000, 5000],
    generator=torch.Generator().manual_seed(42)
)


# 3.---------------- Create DataLoaders ----------------

batch_size = 64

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


# 4.---------------- Define the MLP Model ----------------

class MNIST_MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.model(x)


# 5.---------------- Define Training and Evaluation ----------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# 6.---------------- Set Up Optuna ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

num_epochs = 10
criterion = nn.CrossEntropyLoss()


# 7.---------------- Define the Objective Function ----------------

def objective(trial):

    lr = trial.suggest_float(
        "learning_rate",
        1e-4,
        1.0,
        log=True
    )

    torch.manual_seed(42)

    model = MNIST_MLP().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    trial_best_epoch = 0
    trial_best_state = None

    for epoch in range(num_epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            trial_best_epoch = epoch + 1
            trial_best_state = copy.deepcopy(model.state_dict())

    # Save the best model weights for this trial
    torch.save(
        trial_best_state,
        f"trial_{trial.number}_best.pth"
    )

    trial.set_user_attr("best_epoch", trial_best_epoch)
    trial.set_user_attr("best_val_loss", best_val_loss)

    print(
        f"Trial {trial.number} | "
        f"LR: {lr:.6f} | "
        f"Best Epoch: {trial_best_epoch} | "
        f"Validation Accuracy: {best_val_accuracy:.4f}"
    )

    return best_val_accuracy


# 8.---------------- Run the Optimization ----------------

study = optuna.create_study(
    direction="maximize"
)

study.optimize(objective, n_trials=10)


# 9.---------------- Display the Best Results ----------------

best_trial = study.best_trial

print("\n===== Optuna Results =====")
print("Best Learning Rate:", best_trial.params["learning_rate"])
print("Best Validation Accuracy:", round(best_trial.value, 4))
print("Best Epoch:", best_trial.user_attrs["best_epoch"])
print("Best Validation Loss:", round(best_trial.user_attrs["best_val_loss"], 4))


# 10.---------------- Load the Best Trial Model ----------------

best_lr = best_trial.params["learning_rate"]

best_model = MNIST_MLP().to(device)

best_state = torch.load(
    f"trial_{best_trial.number}_best.pth",
    map_location=device,
    weights_only=True
)

best_model.load_state_dict(best_state)

best_epoch = best_trial.user_attrs["best_epoch"]
best_val_accuracy = best_trial.value
best_val_loss = best_trial.user_attrs["best_val_loss"]


# 11.---------------- Evaluate on Test Data ----------------

test_loss, test_accuracy = evaluate(
    best_model,
    test_loader,
    criterion,
    device
)

print("\n===== Final Test Results =====")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))


# 12.---------------- Save the Best Model ----------------

torch.save(
    {
        "model_state_dict": best_model.state_dict(),
        "best_learning_rate": best_lr,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy,
        "best_validation_loss": best_val_loss,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss
    },
    "optuna_best_model.pth"
)

print("Best model saved to optuna_best_model.pth")