import torch
from torch import nn
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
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


# 3.---------------- Visualize the Data ----------------

fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for i, ax in enumerate(axes.flat):
    image, label = train_dataset[i]

    ax.imshow(image.squeeze(), cmap="gray")
    ax.set_title(f"Label: {label}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("mnist_samples.png", dpi=150)
print("Images saved to mnist_samples.png")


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


# 5.---------------- Create DataLoaders ----------------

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


# 6.---------------- Define the Training Function ----------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()

        # Update model weights
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        # Get predicted classes
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# 7.---------------- Define the Evaluation Function ----------------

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

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# 8.---------------- Set Up the Experiment ----------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

learning_rates = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]

num_epochs = 10

criterion = nn.CrossEntropyLoss()

results = []

best_overall_accuracy = -1.0
best_overall_lr = None
best_overall_state = None


# 9.---------------- Perform Manual Learning Rate Search ----------------

for lr in learning_rates:
    print(f"\nTesting learning rate: {lr}")

    # Start with a fresh model for each learning rate
    torch.manual_seed(42)

    model = MNIST_MLP().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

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

        # Save the model with the best validation accuracy
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

    # Store the best result for this learning rate
    results.append({
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "model_state": best_state
    })

    print(
        f"Best validation accuracy for LR={lr}: "
        f"{best_val_accuracy:.4f} "
        f"(Epoch {best_epoch})"
    )

    # Track the best learning rate across all experiments
    if best_val_accuracy > best_overall_accuracy:
        best_overall_accuracy = best_val_accuracy
        best_overall_lr = lr
        best_overall_state = copy.deepcopy(best_state)


# 10.---------------- Compare the Results ----------------

print("\n===== Manual Search Results =====")

for result in results:
    print(
        f"LR: {result['learning_rate']:<7} | "
        f"Best Epoch: {result['best_epoch']:<3} | "
        f"Validation Accuracy: "
        f"{result['best_val_accuracy']:.4f} | "
        f"Validation Loss: {result['best_val_loss']:.4f}"
    )

print("\nBest learning rate:", best_overall_lr)
print("Best validation accuracy:", best_overall_accuracy)


# 11.---------------- Evaluate the Best Model on Test Data ----------------

best_model = MNIST_MLP().to(device)
best_model.load_state_dict(best_overall_state)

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
        "model_state_dict": best_overall_state,
        "best_learning_rate": best_overall_lr,
        "best_validation_accuracy": best_overall_accuracy
    },
    "mnist_best_model.pth"
)

print("Best model saved to mnist_best_model.pth")