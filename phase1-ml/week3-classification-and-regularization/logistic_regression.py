import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ---------------- Supervised vs Unsupervised Learning ----------------

"""
Supervised Learning:
The model learns from data that has input features (X) and known labels (y).
It learns the relationship between X and y so it can predict the correct
label for new data.

Mathematically:
f(X) -> y


Unsupervised Learning:
The model learns from data that has input features (X) but no known labels.
It tries to find patterns, groups, or structures in the data by itself.

Mathematically:
f(X) -> patterns or structure

X = review
y = positive / negative
"""

data = pd.read_csv("IMDB Dataset.csv")

# التنظيف موجود بـ preprocessing.py (مشترك بين الأربع ملفات)
# تفاصيل ليش اخترنا هاد التنظيف بالذات وأدلته موجودة هناك وبـ preprocessing_experiment.py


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
"""
هون رجعنا نستخدم نفس منطق الـ count_vectorize() اللي بنيناها بالمشروع
السابق (word_frequency + بناء vocabulary مفلترة)، بدل CountVectorizer
تبع sklearn -- عشان السؤال طالب تحديدًا نستخدم الـ vectorizer اللي
احنا عملناه إحنا.

الفرق الوحيد عن النسخة اليدوية القديمة: بدل ما نبني كل vector كـ Python
list عادية (بطيء جدًا وياخد ذاكرة كبيرة على 50,000 review)، بنبنيه
كـ sparse matrix (lil_matrix / csr_matrix) -- بتخزن بس القيم غير
الصفرية، فبتوفر وقت وذاكرة هائلة بدون ما نغيّر منطق العد نفسه.
"""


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
"""
حتى ما نستخدم أي معلومة من test أثناء التدريب.
هذا يسمى تجنب data leakage.

مثال: كلمة طلعت 3 مرات بالـ train و 2 بالـ test.
- من الـ train بس: 3 < 5 → ما بتدخل الـ vocabulary
- من كل الداتا: 3 + 2 = 5 → بتدخل، بفضل الـ test
يعني اختيار الـ features بيتأثر بالـ test، والنتيجة بتطلع متفائلة.
"""
"""
dictionary: كلمة -> رقم عمودها بالـ matrix (بديل عن vocabulary_ تبع sklearn)

لأن الموديل لا يفهم:

"good"

لازم يعرفها كرقم/column.
"""
vocab_index = {word: i for i, word in enumerate(filtered_vocabulary)}

print("Vocabulary size:", len(vocab_index))

"""
مثال (الترتيب أبجدي لأننا عملنا sorted):

bad   → 0
good  → 1
movie → 2

هذا هو الـ mapping (كل كلمة ← رقم عمود).
العدّ الفعلي (Count Vectorization) بصير بـ vectorize_dataset.
"""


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
X_test_vectors = vectorize_dataset(X_test.tolist(), vocab_index)

"""
ليش لازم نفس vocab_index بالتدريب والاختبار:

- الموديل بيتعلم وزن لكل عمود حسب موقعه، مش حسب اسم الكلمة.
- لو عمود 5 = "great" وقت التدريب، بس بالاختبار صار يمثل "boring"
  (vocab_index مختلف)، الموديل رح يطبق وزن "great" على "boring".
- النتيجة: توقعات عشوائية وغلط تمامًا -- خطأ رياضي، مش مجرد تخربط شكلي.

الحل: نفس vocab_index بالضبط بكل من التدريب والاختبار.
"""

print("Training vectors created")
print("Testing vectors created")


# ---------------- Logistic Regression ----------------

model = LogisticRegression(max_iter=1000)
"""
LogisticRegression:
المسألة تصنيف ثنائي (binary classification): positive أو negative بس.
الموديل بيحسب احتمال (رقم بين 0 و 1) إنه الـ review إيجابية، ولو
الاحتمال >= 0.5 بيتوقع positive. فهو مناسب بالضبط لهاد النوع من المسائل،
وبسيط وسريع، فهو baseline قوي قبل ما نجرب موديلات أعقد.

ملاحظة: الإعدادات الافتراضية فيها regularization أصلاً (L2 مع C=1.0).
________________________

max_iter=1000:
- Logistic Regression بيتدرب بخوارزمية تكرارية. الـ solver الافتراضي
  هو lbfgs (طريقة quasi-Newton) -- بتحاول توصل تدريجيًا لأفضل أوزان
  (weights)، كل تكرار بيحسّن شوي.
- max_iter بيحدد أقصى عدد تكرارات مسموحة قبل ما توقف الخوارزمية.
- لو خلصت العدد وما استقرت (converge)، بيطلع تحذير ConvergenceWarning،
  والأوزان بتكون مش مثالية.
"""


model.fit(X_train_vectors, y_train) # After fit(), the model has learned one weight per word (+ a bias) that it uses to predict new data (test data)

print("Model training completed")


# ---------------- Prediction ----------------

y_pred = model.predict(X_test_vectors)  # بتطلع توقعات بس (بدون y_test)، المقارنة بتصير بالخطوة الجاية


# ---------------- Evaluation ----------------

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
"""
 دالة classification_report من sklearn بتحسب وتطبع تلقائيًا:

Precision
Recall
F1-score
Support
"""

"""
y_test = الإجابات الحقيقية
y_pred = توقعات الموديل

شو بعمل Logistic Regression؟
يتعلم weights من الـtraining data ويستخدمها للتنبؤ إذا الـreview positive أو negative.

The model was trained on 40,000 reviews and tested on 10,000 unseen reviews.
It used 37,822 vocabulary features and achieved 89.9% accuracy, with an F1-score of about 0.90 for both negative and positive reviews.
(Before the new preprocessing: 25,988 features and 88.1% accuracy.)
"""
