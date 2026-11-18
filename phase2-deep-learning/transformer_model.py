# 1.---------------- Theory ----------------

"""
Q1. What is a Transformer network?

A Transformer is a neural network architecture that uses attention
to learn relationships between tokens in a sequence. Unlike an LSTM,
self-attention can process token representations in parallel.

Q2. What does the Embedding layer do?

The Embedding layer maps each token ID to a trainable dense vector.
These vectors are updated during training to learn useful representations
of words.

Q3. What is self-attention?

Self-attention allows each token to assign different importance weights
to tokens in the same sequence. It uses Query, Key, and Value vectors.

Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
ls
Q4. What is a CLASS token?

A CLASS token is a special token added to the beginning of a sequence.
After self-attention, its representation is used for classification.

Q5. What is positional encoding?

Self-attention does not explicitly encode token order by itself.
Positional embeddings provide information about token positions and
are added to token embeddings.

Q6. Why compare the three models?

The LSTM model is a baseline. The second model replaces the LSTM with
self-attention. The third adds positional embeddings to investigate
whether explicit position information improves sentiment classification.
The conclusion must be based on the measured test results.
"""


# 2.---------------- Import Libraries ----------------

import copy
import random
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pack_padded_sequence  # حتى يعرف LSTM الطول الحقيقي لكل مراجعة، وما يكمل معالجة خطوات Padding باعتبارها جزءًا من التسلسل الحقيقي.
from torch.utils.data import Dataset, DataLoader


# 3.---------------- Configuration ----------------
# حتى يعرف LSTM الطول الحقيقي لكل مراجعة، وما يكمل معالجة خطوات Padding باعتبارها جزءًا من التسلسل الحقيقي.

SEED = 42
DATA_PATH = "IMDB Dataset.csv"

MAX_VOCAB_SIZE = 20000
MAX_LENGTH = 200

EMBEDDING_DIM = 128
HIDDEN_DIM = 128

BATCH_SIZE = 64
EPOCHS = 5
LEARNING_RATE = 1e-3
PATIENCE = 2

# Set True for a quick pipeline check, then set False for full training.
QUICK_TEST = False
if QUICK_TEST:
    EPOCHS = 1

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
CLASS_TOKEN = "<CLASS>" # Token خاص تستخدمه نماذج Attention لاستخراج تمثيل للتصنيف.

PAD_ID = 0
UNK_ID = 1
CLASS_ID = 2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Epochs per model: {EPOCHS}")


# 4.---------------- Reproducibility ----------------

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()


# 5.---------------- Load Dataset ----------------

def load_data(path):
    data = pd.read_csv(path)

    required_columns = {"review", "sentiment"}
    if not required_columns.issubset(data.columns):
        raise ValueError(
            "CSV must contain the columns 'review' and 'sentiment'."
        )

    data = data[["review", "sentiment"]].dropna().copy()
    data["review"] = data["review"].astype(str)
    data["sentiment"] = data["sentiment"].astype(str).str.lower().str.strip()
    """
    هون بنوحّد طريقة التعامل مع البيانات:
- نحول المراجعات إلى نصوص.
- نحول التصنيفات إلى أحرف صغيرة.
- نحذف المسافات الزائدة من بداية التصنيف ونهايته.
    """

    label_mapping = {"negative": 0, "positive": 1}
    data = data[data["sentiment"].isin(label_mapping)].copy()
    data["label"] = data["sentiment"].map(label_mapping).astype(int)

    return data.reset_index(drop=True)


data = load_data(DATA_PATH)
print(f"\nTotal samples: {len(data)}")
print(data["sentiment"].value_counts())


# 6.---------------- Train / Validation / Test Split ----------------

train_df, temporary_df = train_test_split(
    data,
    test_size=0.20,
    random_state=SEED,
    stratify=data["label"],
)

validation_df, test_df = train_test_split(
    temporary_df,
    test_size=0.50,
    random_state=SEED,
    stratify=temporary_df["label"],
)

print("\nDataset split:")
print(f"Training:   {len(train_df)}")
print(f"Validation: {len(validation_df)}")
print(f"Test:       {len(test_df)}")


# 7.---------------- Tokenization and Vocabulary ----------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


word_counts = Counter()
for review in train_df["review"]:
    word_counts.update(tokenize(review))

vocab = {
    PAD_TOKEN: PAD_ID,
    UNK_TOKEN: UNK_ID,
    CLASS_TOKEN: CLASS_ID,
}

for word, _ in word_counts.most_common(MAX_VOCAB_SIZE - len(vocab)):
    if word not in vocab:
        vocab[word] = len(vocab)

print(f"\nVocabulary size: {len(vocab)}")


# 8.---------------- Encode Reviews ----------------

def encode_review(review, add_class_token=False):
    tokens = tokenize(review)
    token_ids = [vocab.get(token, UNK_ID) for token in tokens]

    if not token_ids:
        token_ids = [UNK_ID]

    # Reserve one position for CLASS when using attention models.
    max_tokens = MAX_LENGTH - 1 if add_class_token else MAX_LENGTH
    token_ids = token_ids[:max_tokens]

    if add_class_token:
        token_ids = [CLASS_ID] + token_ids

    length = len(token_ids)
    token_ids += [PAD_ID] * (MAX_LENGTH - length)
    """
    نحفظ الطول الحقيقي قبل إضافة Padding.
إذا كانت المراجعة تحتوي على 5 Tokens فقط، يصبح تمثيلها بطول 200 بعد إضافة أصفار في النهاية.
    ليش نحتاج الطول الحقيقي؟ لأن نموذج LSTM يستخدمه لاحقًا لتجاهل Padding أثناء معالجة التسلسل.
    """

    return token_ids, length


# 9.---------------- PyTorch Dataset ----------------

class IMDBDataset(Dataset):
    def __init__(self, dataframe, add_class_token=False):
        self.reviews = []
        self.lengths = []
        self.labels = dataframe["label"].to_numpy(dtype=np.float32)

        for review in dataframe["review"]:
            ids, length = encode_review(
                review,
                add_class_token=add_class_token,
            )
            self.reviews.append(ids)
            self.lengths.append(length)

        self.reviews = torch.tensor(self.reviews, dtype=torch.long)
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.reviews[index], self.lengths[index], self.labels[index]


# 10.---------------- Prepare DataLoaders ----------------

def make_loaders(add_class_token=False):
    train_dataset = IMDBDataset(train_df, add_class_token)
    validation_dataset = IMDBDataset(validation_df, add_class_token)
    test_dataset = IMDBDataset(test_df, add_class_token)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False
    )
    return train_loader, validation_loader, test_loader


# 11.---------------- Model 1: Embedding + LSTM + Fully Connected ----------------

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_ID
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden_state, _) = self.lstm(packed)

        final_hidden = self.dropout(hidden_state[-1])
        return self.classifier(final_hidden).squeeze(1)


# 12.---------------- Single-Head Self-Attention ----------------

class SelfAttention(nn.Module):
    """
    Input shape: [batch_size, sequence_length, embedding_dim].
    Q, K and V are learned linear projections of the input.
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.scale = embedding_dim ** 0.5

    def forward(self, x, padding_mask=None):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Mask padded keys so attention does not use padding tokens.
        if padding_mask is not None:
            scores = scores.masked_fill(
                padding_mask.unsqueeze(1),
                float("-inf"),
            )# كلمات الـ Padding مش جزء من المراجعة، فلازم النموذج يتجنب الانتباه إلها.

        weights = torch.softmax(scores, dim=-1) # الـ Softmax بتحوّل الدرجات إلى أوزان بين 0 و1، بحيث مجموع الأوزان عبر الكلمات التي يجري الانتباه إليها يساوي 1.
        output = torch.matmul(weights, v) # بعد ما عرفنا أهمية الكلمات، بدنا نستخدم هذه الأهمية حتى نجمع المعلومات الموجودة في V.
        return output


# 13.---------------- Model 2 and Model 3: Attention Classifier ----------------

class AttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        max_length,
        use_positional_encoding=False,
    ):
        super().__init__()
        self.use_positional_encoding = use_positional_encoding

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=PAD_ID
        )
        self.attention = SelfAttention(embedding_dim)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(embedding_dim, 1)

        # Learnable positional embeddings are used only in Model 3.
        if use_positional_encoding:
            self.position_embedding = nn.Embedding(
                max_length, embedding_dim
            )

    def forward(self, input_ids, lengths):
        batch_size, sequence_length = input_ids.shape
        x = self.embedding(input_ids)

        if self.use_positional_encoding:
            positions = torch.arange(
                sequence_length, device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)
            x = x + self.position_embedding(positions)

        # True indicates padding. The CLASS token is at position zero.
        padding_mask = input_ids.eq(PAD_ID)
        attended = self.attention(x, padding_mask=padding_mask)

        # Use the CLASS token representation for classification.
        class_representation = attended[:, 0, :]
        class_representation = self.dropout(class_representation)

        return self.classifier(class_representation).squeeze(1)


# 14.---------------- Training Function ----------------

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for input_ids, lengths, labels in loader:
        input_ids = input_ids.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


# 15.---------------- Validation Function ----------------

def evaluate_loss(model, loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            input_ids = input_ids.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


# 16.---------------- Prediction and Metrics ----------------

def evaluate_metrics(model, loader):
    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            input_ids = input_ids.to(DEVICE)
            logits = model(input_ids, lengths)
            predictions = (torch.sigmoid(logits) >= 0.5).long()

            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_labels.extend(labels.long().numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_predictions)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    return metrics, y_true, y_pred


# 17.---------------- Train One Model ----------------

def run_experiment(model_name, model, loaders):
    train_loader, validation_loader, test_loader = loaders

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    print(f"\n{'=' * 65}")
    print(f"Training: {model_name}")
    print(f"{'=' * 65}")

    for epoch in range(EPOCHS):
        start = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        validation_loss = evaluate_loss(
            model, validation_loader, criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f} | "
            f"Time: {time.time() - start:.1f}s"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    if best_state is None:
        raise RuntimeError(f"No best model checkpoint for {model_name}")

    model.load_state_dict(best_state)

    # Test data is used only after model selection.
    metrics, y_true, y_pred = evaluate_metrics(model, test_loader)

    safe_name = model_name.lower().replace(" ", "_").replace("+", "plus")
    checkpoint_path = f"best_{safe_name}.pt"
    torch.save(model.state_dict(), checkpoint_path)

    print(f"\nTest results for {model_name}")
    for metric_name, value in metrics.items():
        print(f"{metric_name.capitalize()}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Negative", "Positive"],
            zero_division=0,
        )
    )

    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
    print(f"Saved model: {checkpoint_path}")

    return metrics


# 18.---------------- Run All Three Experiments ----------------

def main():
    results = {}

    # Experiment 1: Embedding -> LSTM -> Fully Connected.
    lstm_loaders = make_loaders(add_class_token=False)
    lstm_model = LSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
    ).to(DEVICE)

    results["LSTM"] = run_experiment(
        "LSTM",
        lstm_model,
        lstm_loaders,
    )

    # Experiments 2 and 3 require the CLASS token.
    attention_loaders = make_loaders(add_class_token=True)

    # Experiment 2: Embedding -> Self-Attention -> CLASS -> FC.
    attention_model = AttentionClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        max_length=MAX_LENGTH,
        use_positional_encoding=False,
    ).to(DEVICE)

    results["Self-Attention without Positional Encoding"] = run_experiment(
        "Self-Attention without Positional Encoding",
        attention_model,
        attention_loaders,
    )

    # Experiment 3: Embedding + Position -> Self-Attention -> CLASS -> FC.
    positional_model = AttentionClassifier(
        vocab_size=len(vocab),
        embedding_dim=EMBEDDING_DIM,
        max_length=MAX_LENGTH,
        use_positional_encoding=True,
    ).to(DEVICE)

    results["Self-Attention with Positional Encoding"] = run_experiment(
        "Self-Attention with Positional Encoding",
        positional_model,
        attention_loaders,
    )

    # 19.---------------- Compare Results ----------------

    results_df = pd.DataFrame(results).T
    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)
    print(results_df.to_string(float_format=lambda value: f"{value:.4f}"))

    results_df.to_csv("transformer_model_comparison.csv")
    print("\nSaved comparison to transformer_model_comparison.csv")

    # 20.---------------- Conclusion Template ----------------

    print("\nConclusion guide:")
    print("1. Compare test accuracy and F1-score for all three models.")
    print("2. Check whether self-attention outperformed the LSTM baseline.")
    print("3. Compare attention with and without positional embeddings.")
    print("4. State conclusions using the actual results above.")


if __name__ == "__main__":
    main()


"""
The LSTM model achieved an accuracy of 85.76% and an F1-score of 85.36%.

The Self-Attention model without positional encoding achieved better results, with an accuracy of 86.92% and an F1-score of 87.15%.

After adding learnable positional embeddings, the accuracy increased slightly to 86.98%, while the F1-score decreased to 86.62%. Precision increased, but recall decreased.

In conclusion, the Self-Attention model without positional encoding achieved the highest F1-score in this experiment. 
Adding positional embeddings resulted in a very small improvement in accuracy but did not improve the overall F1-score. 
Therefore, positional encoding had a limited and mixed effect on the model's performance in this experiment.
"""