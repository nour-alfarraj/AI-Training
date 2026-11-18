"""
### 1. Pretraining vs. Transfer Learning vs. Fine-tuning

**Pretraining:** Pretraining is the process of training a model on a large dataset using a general learning objective before using it for a specific task. For example, BERT learns language representations by predicting masked words in text.

**Transfer Learning:** Transfer learning is the process of reusing knowledge learned by a model on one task or dataset to help solve another task. For example, a pretrained BERT model can be reused for sentiment analysis instead of being trained entirely from scratch.

**Fine-tuning:** Fine-tuning is a type of transfer learning in which a pretrained model is trained further on a target dataset. The model's weights are updated to adapt its learned representations to the new task. For example, the last two layers of a pretrained BERT model can be fine-tuned for a classification task.

The main difference is that pretraining teaches a model general representations, transfer learning reuses those representations for another task, and fine-tuning adapts the model's weights to the target task.
"""

# 1.---------------- Imports ----------------

import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import BertConfig, BertModel, BertTokenizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW


# 2.---------------- Configuration ----------------

SEED = 42

DATA_PATH = "IMDB Dataset.csv"
VOCAB_PATH = "vocab.txt"

MODEL_SAVE_PATH = "bert_from_scratch_best.pth"
RESULTS_PATH = "bert_from_scratch_results.csv"

MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-4

HIDDEN_SIZE = 128
NUM_HIDDEN_LAYERS = 2
NUM_ATTENTION_HEADS = 2
INTERMEDIATE_SIZE = 512

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")


# 3.---------------- Reproducibility ----------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# 4.---------------- Load Tokenizer ----------------

# Load the vocabulary from a local file to avoid Hugging Face Hub errors.
# The tokenizer is pretrained, but the BERT model weights will be random.

tokenizer = BertTokenizer(
    vocab_file=VOCAB_PATH,
    do_lower_case=True
)

print(f"Vocabulary size: {tokenizer.vocab_size}")


# 5.---------------- Load Dataset ----------------

df = pd.read_csv(DATA_PATH)

print("\nDataset shape:", df.shape)
print("\nDataset columns:", df.columns.tolist())
print("\nFirst rows:")
print(df.head())


# Convert sentiment labels into numerical values.
# Positive = 1, Negative = 0

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

df = df.dropna(subset=["review", "sentiment"]).reset_index(drop=True)

df["sentiment"] = df["sentiment"].astype(int)

reviews = df["review"].astype(str).tolist()
labels = df["sentiment"].tolist()

print("\nNumber of reviews:", len(reviews))


# 6.---------------- Split Dataset ----------------

# 80% training, 10% validation, 10% testing

train_reviews, temp_reviews, train_labels, temp_labels = train_test_split(
    reviews,
    labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels
)

val_reviews, test_reviews, val_labels, test_labels = train_test_split(
    temp_reviews,
    temp_labels,
    test_size=0.5,
    random_state=SEED,
    stratify=temp_labels
)

print("\nTraining samples:", len(train_reviews))
print("Validation samples:", len(val_reviews))
print("Testing samples:", len(test_reviews))


# 7.---------------- Create Dataset Class ----------------

class IMDBDataset(Dataset):

    def __init__(self, reviews, labels, tokenizer, max_length=MAX_LENGTH):
        self.reviews = reviews
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.reviews)

    def __getitem__(self, index):

        review = self.reviews[index]
        label = self.labels[index]

        encoding = self.tokenizer(
            review,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label, dtype=torch.float)
        }


# 8.---------------- Create DataLoaders ----------------

train_dataset = IMDBDataset(
    train_reviews,
    train_labels,
    tokenizer
)

val_dataset = IMDBDataset(
    val_reviews,
    val_labels,
    tokenizer
)

test_dataset = IMDBDataset(
    test_reviews,
    test_labels,
    tokenizer
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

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


# 9.---------------- Create BERT Configuration ----------------

# Define a small BERT architecture.
# These settings define the architecture, not pretrained weights.

config = BertConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=HIDDEN_SIZE,
    num_hidden_layers=NUM_HIDDEN_LAYERS,
    num_attention_heads=NUM_ATTENTION_HEADS,
    intermediate_size=INTERMEDIATE_SIZE,
    max_position_embeddings=512,
    pad_token_id=tokenizer.pad_token_id
)


# 10.---------------- Create BERT Model from Scratch ----------------

class BERTClassifier(nn.Module):

    def __init__(self, config):
        super().__init__()

        # Initialize BERT with random weights.
        self.bert = BertModel(config)

        # Binary classification layer.
        self.classifier = nn.Linear(
            config.hidden_size,
            1
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use the representation of the [CLS] token.
        cls_output = outputs.last_hidden_state[:, 0, :]

        logits = self.classifier(cls_output)

        return logits.squeeze(-1)


model = BERTClassifier(config).to(DEVICE)

print("\nBERT model initialized from scratch.")
print("Number of parameters:", sum(
    parameter.numel() for parameter in model.parameters()
))


# 11.---------------- Loss Function and Optimizer ----------------

criterion = nn.BCEWithLogitsLoss()

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# 12.---------------- Evaluation Function ----------------

def evaluate(model, data_loader):

    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item()

            probabilities = torch.sigmoid(logits)

            predictions = (probabilities >= 0.5).long()

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy().astype(int)
            )

    average_loss = total_loss / len(data_loader)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    return average_loss, accuracy, f1


# 13.---------------- Training Loop ----------------

history = []

best_val_f1 = -1.0

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / len(train_loader)

    val_loss, val_accuracy, val_f1 = evaluate(
        model,
        val_loader
    )

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    print(f"Validation F1: {val_f1:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_f1": val_f1
    })

    # Save the model with the best validation F1 score.
    if val_f1 > best_val_f1:

        best_val_f1 = val_f1

        torch.save(
            model.state_dict(),
            MODEL_SAVE_PATH
        )

        print("Best model saved.")


# 14.---------------- Save Training History ----------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS_PATH,
    index=False
)

print("\nTraining history saved to:", RESULTS_PATH)


# 15.---------------- Load Best Model ----------------

model.load_state_dict(
    torch.load(
        MODEL_SAVE_PATH,
        map_location=DEVICE
    )
)


# 16.---------------- Final Test Evaluation ----------------

test_loss, test_accuracy, test_f1 = evaluate(
    model,
    test_loader
)

print("\n---------------- Final Test Results ----------------")

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test F1 Score: {test_f1:.4f}")


# 17.---------------- Save Final Test Results ----------------

final_results = pd.DataFrame([{
    "test_loss": test_loss,
    "test_accuracy": test_accuracy,
    "test_f1": test_f1,
    "best_val_f1": best_val_f1
}])

final_results.to_csv(
    "bert_from_scratch_test_results.csv",
    index=False
)

print("\nFinal test results saved.")
print("Training completed.")