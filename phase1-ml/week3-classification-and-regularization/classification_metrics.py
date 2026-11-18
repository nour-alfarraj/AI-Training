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
                matrix[row, col] = count
                """ هل الكلمة موجودة في الـ vocabulary؟
                   إذا موجودة، نضع قيمتها في الـ matrix.
مثلاً:

Review 0:
"good movie good"

و:

good → column 2
movie → column 3

فتصبح:

matrix[0, 2] = 2
matrix[0, 3] = 1
                   """

    return matrix.tocsr()
"""
lil_matrix
↓
ننشئ ونعبّي الـ sparse matrix
↓
tocsr()
↓
نحوّلها لـ CSR
↓
نرسلها للموديل
"""

# ---------------- Classification Metrics (implemented from scratch) ----------------
"""
Why is a single metric not enough sometimes? When do we need multiple metrics?

If 95% of the data is positive, and a dumb model always predicts positive,
accuracy comes out to 95% — but the model is a complete failure, never once
correctly identifying a negative case. Accuracy hides this failure because
it only counts overall right/wrong, without distinguishing where the errors
happened. That's why we need metrics like precision and recall for each
class separately, to see the full picture instead of one misleading number.
We especially need multiple metrics when the cost of errors differs by type
— for example, a false negative in a medical context is far more dangerous
than a false positive.

TP / TN / FP / FN — Summary
TP (True Positive): predicted positive, and it's actually positive (correct prediction)
TN (True Negative): predicted negative, and it's actually negative (correct prediction)
FP (False Positive): predicted positive, but it's actually negative (wrong prediction — a "false alarm")
FN (False Negative): predicted negative, but it's actually positive (wrong prediction — "missed" the correct case)

note: the first word (True/False) tells you whether the prediction was correct or not.
      the second word (Positive/Negative) tells you what the prediction itself was.
"""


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

"""
positive_class is a parameter (not a fixed 1) so we can reuse the same
functions for both classes: positive_class=1 gives the metrics for the
positive class, positive_class=0 treats the negative class as the one we
care about and gives its metrics.
"""


def accuracy_manual(y_true, y_pred):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred)
    total = tp + fp + tn + fn
    return (tp + tn) / total


def precision_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    if tp + fp == 0:   # الموديل ما قال positive ولا مرة → نتجنب القسمة على صفر
        return 0.0
    return tp / (tp + fp)

"""
TP + FP = every time the model predicted "positive" (whether it was right or wrong).
When we compute TP / (TP + FP), we're asking: "Out of all the times the model predicted positive, how many times was it actually correct (TP)?"
This is exactly the definition of precision: the accuracy of the model's "positive" predictions specifically -- not the model's accuracy overall.
"""


def recall_manual(y_true, y_pred, positive_class=1):
    tp, fp, tn, fn = compute_confusion_counts(y_true, y_pred, positive_class)
    if tp + fn == 0:   # ما في ولا حالة positive حقيقية → نتجنب القسمة على صفر
        return 0.0
    return tp / (tp + fn)

"""
compute_confusion_counts :

ما بتحسب Accuracy أو Precision أو Recall.
هي فقط بتعمل الأساس:
تقارن الحقيقة مع توقعات الموديل → وتطلع TP / FP / TN / FN.
وبعدين الـmetrics تستخدم هاي الأرقام.
"""

"""
Recall = TP / (TP + FN)
TP: actually positive, model got it right.
FN: actually positive, but the model got it wrong (missed it).
TP + FN = all cases that are actually positive in reality, regardless of what the model predicted.

So recall asks: "Out of all the cases that are actually positive, how many did the model correctly catch (TP)?"
Recall measures the model's ability to find all the real positives, without missing them.

Precision vs Recall — the key difference
Precision starts from the model's predictions (TP + FP = every time the model said "positive").
Recall starts from reality (TP + FN = every case that is actually positive).
"""


def f1_manual(y_true, y_pred, positive_class=1):
    p = precision_manual(y_true, y_pred, positive_class)
    r = recall_manual(y_true, y_pred, positive_class)
    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)

"""
F1-score = harmonic mean, not a regular average.
Why? A regular average lets a high score "cover up" a low one (precision=1.0, recall=0.1 → regular average = 0.55, looks fine).
The harmonic mean punishes any weakness hard (same example → F1 ≈ 0.18, reveals the real problem).

Rule: F1 is high only when both precision and recall are high together.
"""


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
"""
Why this experiment?
IMDB data is balanced (50/50), so accuracy is honest here and hides nothing.
But real-world data is often imbalanced (fraud, rare diseases, spam).
So we break the balance on purpose to show that accuracy can hide a
weakness on one class, while per-class precision/recall reveal it.
(Choosing the negative class is arbitrary -- the same idea holds either way.)

Note: we only shrink the TRAINING set. The test set stays exactly the
same as before, so the comparison is fair -- any change in metrics is
caused by the model seeing less of that class during training, not by
a different evaluation set.
"""

CLASS_TO_REDUCE = 0  # negative class
train_df = pd.DataFrame({'review': X_train, 'label': y_train})

class_rows = train_df[train_df['label'] == CLASS_TO_REDUCE]  # negative only (label=0), the class we want to shrink
other_rows = train_df[train_df['label'] != CLASS_TO_REDUCE]  # everything else (positive, label=1) -- stays untouched

# here we split the training table into two parts: class_rows = only the
# negative rows (the class we want to reduce), and other_rows = all the
# remaining rows (positive) -- we will not touch these at all.

# keep only half of the chosen class, drop the rest
class_rows_reduced = class_rows.sample(frac=0.5, random_state=42)

train_df_reduced = pd.concat([class_rows_reduced, other_rows])

print("\nOriginal training size:", len(train_df))
print("Reduced training size:", len(train_df_reduced),
      f"(class {CLASS_TO_REDUCE} cut in half)")
"""
End result: a new training set that has the same number of positive
examples (20,000), but only half the number of negative examples
(10,000) -- meaning the data is now intentionally imbalanced, so we can
see the effect of this on the model's performance (especially recall
for the negative class) at test time.
"""


# rebuild vocabulary + vectors from the reduced training set

"""
Why rebuild the vocabulary for the reduced training set?

The vocabulary must reflect what's actually in the data being used.
After removing half the negative examples, some words that used to
appear 5+ times (min_count) might now appear less often -- so they
should no longer be in the vocabulary. Using the old vocabulary would
keep words that are no longer common enough in the new (reduced) data.

Rule: whenever the data changes, rebuild the vocabulary from it.
"""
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

"""
When we reduce the number of examples for a class (negative) during training:
- The model sees fewer negative patterns/words and becomes biased toward positive
- It tends to classify negative reviews as positive
  (FN for the negative class increases -- which is FP from the positive class's view)
- Result: recall for the negative class drops

Expected side effects:
- Recall (positive) goes up: the model says "positive" more often, so it catches more real positives
- Precision (positive) goes down: many of those extra "positive" predictions are actually negative
- Accuracy drops only slightly: the gain on positives partly covers the loss on negatives

The core point of the experiment:
reducing a class's examples during training = weaker recognition of it at test time -- a problem that shows up clearly in per-class precision/recall,
but can hide behind the overall accuracy.
"""

"""
Results:

                         Baseline    Class 0 cut in half
Accuracy                 0.8992      0.8864   (-1.3%)
Precision (positive=1)   0.8952      0.8517
Recall    (positive=1)   0.9042      0.9358
F1-score  (positive=1)   0.8997      0.8917
Precision (negative=0)   0.9032      0.9288
Recall    (negative=0)   0.8942      0.8370   (-5.7%)
F1-score  (negative=0)   0.8987      0.8805

Accuracy dropped only 1.3%, but recall for the negative class dropped 5.7%.
The overall accuracy almost hides the problem -- the per-class metrics reveal it.
"""
