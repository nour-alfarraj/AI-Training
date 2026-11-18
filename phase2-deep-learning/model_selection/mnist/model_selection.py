import torch
from torch import nn
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms
import copy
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

print("Training dataset size:", len(train_dataset))
print("Validation dataset size:", len(val_dataset))
print("Test dataset size:", len(test_dataset))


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


# 5.---------------- Define the Training Function ----------------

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


# 6.---------------- Define the Evaluation Function ----------------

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


# 7.---------------- Set Up the Experiment ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

torch.manual_seed(42)

model = MNIST_MLP().to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

num_epochs = 100

best_val_accuracy = -1.0
best_val_loss = float("inf")
best_epoch = 0
best_state = None


# 8.---------------- Train and Select the Best Model ----------------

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

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.4f} | "
        f"Validation Loss: {val_loss:.4f} | "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_val_loss = val_loss
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())


# 9.---------------- Load the Best Model ----------------

best_model = MNIST_MLP().to(device)
best_model.load_state_dict(best_state)

print("\nBest Epoch:", best_epoch)
print("Best Validation Accuracy:", round(best_val_accuracy, 4))
print("Best Validation Loss:", round(best_val_loss, 4))


# 10.---------------- Evaluate on Test Data ----------------

test_loss, test_accuracy = evaluate(
    best_model,
    test_loader,
    criterion,
    device
)

print("\n===== Final Test Results =====")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 4))


# 11.---------------- Save the Best Model ----------------

torch.save(
    {
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_accuracy
    },
    "model_selection_best.pth"
)

print("Best model saved to model_selection_best.pth")