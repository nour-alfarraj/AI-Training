import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


data = pd.read_csv("IMDB Dataset.csv")

# cleaning is shared across this folder's scripts -- see preprocessing.py

data['clean_review'] = data['review'].apply(preprocess)


# ---------------- Labels ----------------

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})


# ---------------- Train / Test Split ----------------

X_train, X_test, y_train, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,          # 20% للاختبار و 80% للتدريب
    random_state=42,        # يجعل التقسيم قابلًا للتكرار (نفس النتيجة كل مرة)
    stratify=data['label']  # يحافظ على نفس نسبة positive/negative بالـ train والـ test
)

print("Training samples:", len(X_train)) # إحنا بنضمن إن الموديل ما "شاف" ولا كلمة وحدة من الـ test set قبل الامتحان
print("Testing samples:", len(X_test))


# ---------------- Manual Vectorizer (implemented from scratch) ----------------
# Same counting logic as the earlier count_vectorize() (word_frequency +
# filtered vocabulary), but built as a sparse matrix (lil_matrix/csr_matrix)
# instead of plain Python lists, which would be far too slow/memory-heavy
# for 50,000 reviews.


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


# نبني الـ vocabulary من بيانات التدريب فقط (مش كل الداتا) -- حتى ما
# "نسرّب" معلومات من بيانات الاختبار لمرحلة بناء الـ vocabulary
train_words = []
for review in X_train:
    train_words.extend(review.split())

filtered_vocabulary = build_filtered_vocabulary(train_words, min_count=5)
# vocab_index: word -> its column number in the matrix (avoids data
# leakage, since it's built from train_words only, not the full dataset)
vocab_index = {word: i for i, word in enumerate(filtered_vocabulary)}

print("Vocabulary size:", len(vocab_index))


def vectorize_dataset(reviews, vocab_index):
    n_docs = len(reviews)
    n_words = len(vocab_index)

    matrix = lil_matrix((n_docs, n_words), dtype=np.float32)

    for row, review in enumerate(reviews):
        words = review.split()
        freq = word_frequency(words)

        for word, count in freq.items():
            col = vocab_index.get(word)   # None لو الكلمة مش بالـ vocabulary المفلترة
            if col is not None:
                matrix[row, col] = count

    return matrix.tocsr()   # lil سريعة للتعبئة، csr أسرع بكتير وقت التدريب (الحسابات)


X_train_vectors = vectorize_dataset(X_train.tolist(), vocab_index)
# test set MUST reuse the exact same vocab_index as training -- the
# model learns a weight per column position, not per word name, so a
# different mapping would apply the wrong word's weight entirely.
X_test_vectors = vectorize_dataset(X_test.tolist(), vocab_index)

print("Training vectors created")
print("Testing vectors created")


# ---------------- Logistic Regression ----------------

model = LogisticRegression(max_iter=1000)
# Binary classification baseline: predicts P(positive), thresholds at
# 0.5. Default settings already include L2 regularization (C=1.0).
# max_iter caps the lbfgs solver's iterations; too few would raise a
# ConvergenceWarning and leave the weights under-optimized.


model.fit(X_train_vectors, y_train) # After fit(), the model has learned one weight per word (+ a bias) that it uses to predict new data (test data)

print("Model training completed")


# ---------------- Prediction ----------------

y_pred = model.predict(X_test_vectors)  # بتطلع توقعات بس (بدون y_test)، المقارنة بتصير بالخطوة الجاية


# ---------------- Evaluation ----------------

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))  # sklearn prints precision/recall/F1/support per class
