import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("IMDB Dataset.csv")

# التنظيف موجود بـ preprocessing.py (مشترك بين الأربع ملفات)
# تفاصيل ليش اخترنا هاد التنظيف بالذات وأدلته موجودة هناك وبـ preprocessing_experiment.py


data['clean_review'] = data['review'].apply(preprocess)

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})


# ---------------- Train / Test Split ----------------

X_train, X_test, y_train, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,          # 20% للاختبار
    random_state=42,        # يجعل التقسيم قابلًا للتكرار (نفس النتيجة كل مرة)
    stratify=data['label']  # لما تقسّم البيانات، حافظ على توزيع الـ classes.
)


# ---------------- Manual Vectorizer (from earlier project) ----------------

def word_frequency(tokens):
    word_freq = {}
    for word in tokens:
        if word in word_freq:
            word_freq[word] += 1
        else:
            word_freq[word] = 1
    return word_freq


def build_filtered_vocabulary(all_words, min_count=5):
    word_freq = word_frequency(all_words)
    filtered_vocab = []
    for word in word_freq:
        if word_freq[word] >= min_count:
            filtered_vocab.append(word)
    return sorted(filtered_vocab)


# تحويل الـ reviews إلى Matrix من الأرقام.
def vectorize_dataset(reviews, vocab_index):
    n_docs = len(reviews)
    n_words = len(vocab_index)
    matrix = lil_matrix((n_docs, n_words), dtype=np.float32)

    for row, review in enumerate(reviews):
        words = review.split()
        freq = word_frequency(words)
        for word, count in freq.items():
            col = vocab_index.get(word)
            if col is not None:
                matrix[row, col] = count  # e.g. "good" at column 2 -> matrix[row, 2] = count

    return matrix.tocsr()


# ---------------- Classification Metrics (implemented from scratch) ----------------


def compute_confusion_counts(y_true, y_pred, positive_class=1):
    y_true = list(y_true)
    y_pred = list(y_pred)

    tp = fp = tn = fn = 0

    for true_label, pred_label in zip(y_true, y_pred): # zip : pairs up the two lists element by element - contains (true value, predicted value) for the same review
        if pred_label == positive_class and true_label == positive_class:
            tp += 1
        elif pred_label == positive_class and true_label != positive_class:
            fp += 1
        elif pred_label != positive_class and true_label != positive_class:
            tn += 1
        else:
            fn += 1

    return tp, fp, tn, fn
# positive_class is a parameter (not fixed to 1) so these functions work
# for either class: positive_class=0 gives the negative class's metrics.


def accuracy_manual(y_true, y_pred):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred)
    total = tp + fp + tn + fn
    return (tp + tn) / total


def precision_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    if tp + fp == 0:   # الموديل ما قال positive ولا مرة → نتجنب القسمة على صفر
        return 0.0
    return tp / (tp + fp)


def recall_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    if tp + fn == 0:   # ما في ولا حالة positive حقيقية → نتجنب القسمة على صفر
        return 0.0
    return tp / (tp + fn)


def f1_manual(y_true, y_pred, positive_class=1):
    p = precision_manual(y_true, y_pred, positive_class)
    r = recall_manual(y_true, y_pred, positive_class)
    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)  # harmonic mean -- punishes a weak precision or recall, unlike a plain average


def report_metrics(y_true, y_pred, label=""):
    print(f"\n---- Metrics {label} ----")
    print("Accuracy :", accuracy_manual(y_true, y_pred))
    print("Precision (positive=1):", precision_manual(y_true, y_pred, positive_class=1))
    print("Recall    (positive=1):", recall_manual(y_true, y_pred, positive_class=1))
    print("F1-score  (positive=1):", f1_manual(y_true, y_pred, positive_class=1))
    print("Precision (negative=0):", precision_manual(y_true, y_pred, positive_class=0))
    print("Recall    (negative=0):", recall_manual(y_true, y_pred, positive_class=0))
    print("F1-score  (negative=0):", f1_manual(y_true, y_pred, positive_class=0))


# ==================================================================
# Step 1: Train the baseline model (balanced training set)
# ==================================================================

train_words = []
for review in X_train:
    train_words.extend(review.split())

filtered_vocabulary = build_filtered_vocabulary(train_words, min_count=5)
vocab_index = {word: i for i, word in enumerate(filtered_vocabulary)}

X_train_vectors = vectorize_dataset(X_train.tolist(), vocab_index)
X_test_vectors = vectorize_dataset(X_test.tolist(), vocab_index)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectors, y_train)

y_pred = model.predict(X_test_vectors)

report_metrics(y_test, y_pred, label="(baseline, full training set)")


# ==================================================================
# Step 2: Remove half of one class from the TRAINING set only,
# then retrain and compare metrics on the SAME test set
# ==================================================================

CLASS_TO_REDUCE = 0  # negative class
train_df = pd.DataFrame({'review': X_train, 'label': y_train})

class_rows = train_df[train_df['label'] == CLASS_TO_REDUCE]  # negative only, the class we shrink
other_rows = train_df[train_df['label'] != CLASS_TO_REDUCE]  # positive rows, left untouched

# keep only half of the chosen class, drop the rest
class_rows_reduced = class_rows.sample(frac=0.5, random_state=42)

train_df_reduced = pd.concat([class_rows_reduced, other_rows])

print("\nOriginal training size:", len(train_df))
print("Reduced training size:", len(train_df_reduced),
      f"(class {CLASS_TO_REDUCE} cut in half)")


# rebuild vocabulary + vectors from the reduced training set
# (min_count filtering depends on the data, so it must be rebuilt
# whenever the training data changes)
train_words_reduced = []
for review in train_df_reduced['review']:
    train_words_reduced.extend(review.split())

filtered_vocabulary_reduced = build_filtered_vocabulary(train_words_reduced, min_count=5)
vocab_index_reduced = {word: i for i, word in enumerate(filtered_vocabulary_reduced)}

X_train_vectors_reduced = vectorize_dataset(
    train_df_reduced['review'].tolist(), vocab_index_reduced
)
# same test set as before, but re-vectorized with the new (reduced) vocabulary
# (train and test must always use the same vocab_index)
X_test_vectors_reduced = vectorize_dataset(X_test.tolist(), vocab_index_reduced)

model_reduced = LogisticRegression(max_iter=1000)
model_reduced.fit(X_train_vectors_reduced, train_df_reduced['label'])

y_pred_reduced = model_reduced.predict(X_test_vectors_reduced)

report_metrics(y_test, y_pred_reduced,
               label=f"(class {CLASS_TO_REDUCE} cut in half)")
