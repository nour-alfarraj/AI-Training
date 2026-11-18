import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix

from preprocessing import preprocess

import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

"""
We choose the regularization type with l1_ratio only (0 = L2, 1 = L1, 0.5 = both).
This works in recent scikit-learn versions (1.8+). In older versions, l1_ratio
is ignored unless penalty is set explicitly (penalty='l1' / 'elasticnet'),
and all three models would silently become L2. So we print the version to check.
"""
print("scikit-learn version:", sklearn.__version__)


data = pd.read_csv("IMDB Dataset.csv")

# التنظيف موجود بـ preprocessing.py (مشترك بين الأربع ملفات)
# تفاصيل ليش اخترنا هاد التنظيف بالذات وأدلته موجودة هناك وبـ preprocessing_experiment.py


data['clean_review'] = data['review'].apply(preprocess)

data['label'] = data['sentiment'].map({
    'positive': 1,
    'negative': 0
})

"""
Interpolation vs Extrapolation


Interpolation = نتوقع داخل النطاق الذي تدربنا عليه.

Extrapolation = نتوقع خارج النطاق الذي تدربنا عليه.

مثلاً إذا بياناتنا تغطي:

10 ─────────────── 100

التوقع عند 50 → Interpolation
التوقع عند 150 → Extrapolation

بفهمك قديش التنبؤ اللي بعمله الموديل قريب من البيانات اللي تدرب عليها.
ليش مهم؟
لأن التنبؤ خارج نطاق البيانات (extrapolation) عادةً يكون أكثر اعتمادًا على افتراضات الموديل، وبالتالي لازم نكون حذرين في تفسيره.

مثال من مشروعنا:
- review فيلم جديد → Interpolation (نفس نوع داتا التدريب)
- review مطعم أو تغريدة عامية فيها إيموجي → Extrapolation
  (كلمات كتير مش موجودة بالـ vocabulary بتنتجاهل، فالموديل بيخمّن أكتر)
بالنصوص بنسمي هاد Out-of-Distribution data.
"""

# ---------------- 1. Error Types ----------------
"""
True model error, in-sample error, out-of-sample error:

- True model error:
    the model's real error if it were evaluated on all possible data, not just a sample of it.
    This is a purely theoretical number.

- In-sample error (training error):
    the error you get when evaluating the model on the same data it was trained on.

- Out-of-sample error (test error):
    the error on new data the model has never seen during training (like our test set).

Why can't we know the true model error in practice?

Because it would require the entire population of possible data, which
we never actually have -- we always work with a limited sample. The best
we can do is approximate it using the out-of-sample error (test set),
assuming the test set is a reasonable representative of the real
population -- but that's an estimate, not the true value.

This is exactly why we do a train/test split in the first place: in-sample
error can look very low but be misleading (overfitting), while
out-of-sample error is our best honest estimate of real performance,
even though it's still not the true error itself.

Example: training error = 1%, test error = 25% → a big gap between them
means the model memorized the training data (overfitting).
"""


# ---------------- 2. Local vs Global Optimum ----------------
"""
What is the difference between a local vs a global optimum?

- Global optimum:
    the best possible solution across the entire space of solutions
    -- the lowest error the model can theoretically reach.

- Local optimum:
    the best solution only within a limited region. The algorithm
    thinks it found the best answer because every nearby direction
    looks worse, but a better solution exists elsewhere.

- Depends on the shape of the error function and where the algorithm
  starts searching, not on how much data you have.

- If a model gets stuck at a local optimum, it stops improving even
  though a better solution may exist somewhere else.

- Note for our model: Logistic Regression has a convex loss function
  (one bowl-shaped minimum), so any minimum it finds is the global one.
  Local optima are a real problem for non-convex models like neural networks.
"""


# ---------------- 3. Hypothesis Space ----------------
"""
What is the hypothesis space?

- All the possible solutions a model can choose from during training.

- Example: for Logistic Regression, every possible set of weights is
  one candidate solution -- the hypothesis space is all of them
  together. Training searches this space for the best one.

- Depends on the model: Logistic Regression can only draw straight
  (linear) decision boundaries (limited space). A Neural Network can learn
  more complex and curved patterns (wider space).

- If the space is too limited for the real data, the model may not
  be able to represent the true pattern, even at the best solution
  within that space.

- مثال من مشروعنا: Logistic Regression بيعطي وزن واحد لكل كلمة وبيجمعهم.
  فما في أوزان بتخلي "not bad" إيجابية و"not good" سلبية بنفس الوقت،
  لأن "not" إلها وزن ثابت. يعني الحل مش موجود بالـ hypothesis space
  أصلاً، ومهما دربنا ما رح نوصله.
  الحل اللي طبّقناه: توسيع الـ hypothesis space بـ features جديدة، بدمج النفي
  مع الكلمة اللي بعده (not_bad، not_good) كـ tokens مستقلة (بـ preprocessing.py).
  والتجربة أثبتت الفكرة: إبقاء "not" لحاله ما حسّن النتيجة، بس دمجه حسّنها.
"""

# ---------------- 4. Bias-Variance Trade-off ----------------
r"""
What is the bias-variance trade-off?

If the model is too simple:
    High Bias
        ↓
    Underfitting
        ↓
    The model does not learn the data well enough.

If the model is too complex:
    High Variance
        ↓
    Overfitting
        ↓
    The model learns the training data too closely.
        ↓
    It does not generalize well to new data.


The trade-off:

    Too simple              Too complex
    High Bias               High Variance
    Underfitting            Overfitting
         \                       /
          \                     /
           ---- Good balance ----
                    ↓
              Generalization

The goal is to find a good balance between bias and variance,
so the model learns the important patterns and generalizes well
to new data.

Quick diagnosis:
    high training error + high test error  → High Bias (underfitting)
    low training error  + high test error  → High Variance (overfitting)
    low training error  + low test error   → good fit


Examples:

Low Bias + High Variance:
    A very complex model, such as a deep decision tree,
    can learn the training data very closely.
    It has low bias because it can learn complex patterns,
    but high variance because it may overfit the training data.


Low Variance + High Bias:
    A very simple model, such as a linear model for a complex problem,
    may not learn all the important patterns.
    It has low variance because it is less sensitive to the training data,
    but high bias because it may underfit.
"""


# ---------------- 5. Regularization ----------------
"""
What does regularization do?
بستخدمه لما الموديل يكون معقد زيادة وعم يتعلم بيانات التدريب بشكل مبالغ فيه. --  reduce overfitting

Regularization:
    ↓
    A technique used to reduce model complexity.
    ↓
    Adds a penalty for large weights.
    ↓
    Helps prevent overfitting.
    ↓
    Helps the model generalize better to new data.

Why penalize large weights?
A large weight lets one word control the decision. If that weight comes
from chance (a rare word that happened to appear only in negative reviews),
the model is memorizing noise. Regularization only allows a large weight
when the word really deserves it (it appears often with a clear pattern).


Types of Regularization:

Ridge
    ↓
L2 Regularization
    ↓
Shrinks weights
    ↓
Usually does not make them zero.


Lasso
    ↓
L1 Regularization
    ↓
Can make some weights zero
    ↓
Can perform feature selection.


Elastic Net
    ↓
L1 + L2 Regularization
    ↓
Combines Ridge and Lasso.

Note: the names Ridge and Lasso come from linear regression. Here we apply
the same L2 / L1 penalties to Logistic Regression.
"""


# ---------------- 6. Applying Ridge, Lasso, Elastic Net ----------------

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_review'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)


# Create a vocabulary from the training data
word_frequency = {}

for review in X_train:
    for word in review.split():
        word_frequency[word] = word_frequency.get(word, 0) + 1


# Keep words that appear at least 5 times
vocabulary = {
    word for word, count in word_frequency.items()
    if count >= 5
}

vocabulary = sorted(vocabulary)

word_to_index = {
    word: i for i, word in enumerate(vocabulary)
}


# Create Count Vectors
def count_vectorize(reviews, word_to_index):
    vectors = lil_matrix((len(reviews), len(word_to_index)))

    for row, review in enumerate(reviews):
        for word in review.split():
            if word in word_to_index:
                vectors[row, word_to_index[word]] += 1

    return vectors.tocsr()


X_train_vectors = count_vectorize(X_train, word_to_index)
X_test_vectors = count_vectorize(X_test, word_to_index)


print("Training samples:", X_train_vectors.shape[0])
print("Testing samples:", X_test_vectors.shape[0])
print("Vocabulary size:", len(vocabulary))

"""
l1_ratio decides the type of regularization:
    l1_ratio = 0    → all L2  → Ridge
    l1_ratio = 1    → all L1  → Lasso
    l1_ratio = 0.5  → half/half → Elastic Net
"""

# ---------------- Ridge ----------------

ridge_model = LogisticRegression(
    l1_ratio=0,
    C=1.0,
    max_iter=1000
)

ridge_model.fit(X_train_vectors, y_train)

ridge_predictions = ridge_model.predict(X_test_vectors)

ridge_accuracy = accuracy_score(y_test, ridge_predictions)

print("\nRidge (L2)")
print("Accuracy:", ridge_accuracy)
print(classification_report(y_test, ridge_predictions))


# ---------------- Lasso ----------------

lasso_model = LogisticRegression(
    l1_ratio=1,
    solver='liblinear',   # not every solver supports L1
    C=1.0,
    max_iter=1000
)

lasso_model.fit(X_train_vectors, y_train)

lasso_predictions = lasso_model.predict(X_test_vectors)

lasso_accuracy = accuracy_score(y_test, lasso_predictions)

print("\nLasso (L1)")
print("Accuracy:", lasso_accuracy)
print(classification_report(y_test, lasso_predictions))


# ---------------- Elastic Net ----------------

elastic_model = LogisticRegression(
    solver='saga',        # the solver that supports Elastic Net
    l1_ratio=0.5,
    C=1.0,
    max_iter=100,
    tol=1e-2,
    random_state=42
)
"""
Note: saga is much slower on this data, so we used fewer iterations
(max_iter=100) and a looser stopping tolerance (tol=1e-2) to keep training
time reasonable. This makes the comparison not 100% fair: Elastic Net
may not have fully converged.
"""

elastic_model.fit(X_train_vectors, y_train)

elastic_predictions = elastic_model.predict(X_test_vectors)

elastic_accuracy = accuracy_score(y_test, elastic_predictions)

print("\nElastic Net (L1 + L2)")
print("Accuracy:", elastic_accuracy)
print(classification_report(y_test, elastic_predictions))

"""
What is "C"?

C controls how strong regularization is in Logistic Regression.
Large C = weaker regularization (model can get more complex);
small C = stronger regularization (model stays simpler).
C too small → weights close to zero → underfitting.
C too large → almost no penalty → overfitting.
We don't know the best value in advance -- that's what a validation set is for
"""

# ---------------- Compare Results ----------------

print("\nAccuracy Comparison:")

print("Ridge:", ridge_accuracy)
print("Lasso:", lasso_accuracy)
print("Elastic Net:", elastic_accuracy)


# ---------------- Feature Selection Check ----------------
"""
Lasso (L1) can set weights to exactly zero (feature selection).
Here we count how many weights are NOT zero in each model to check it.
Expected: Ridge keeps almost all words, Lasso keeps far fewer.
(If Lasso keeps almost all words too, the scikit-learn version ignored l1_ratio.)
"""
total_features = len(vocabulary)

for name, m in [("Ridge", ridge_model), ("Lasso", lasso_model), ("Elastic Net", elastic_model)]:
    non_zero = (m.coef_ != 0).sum()
    print(f"{name}: {non_zero} non-zero weights out of {total_features}")

"""
IMDB Reviews
     ↓
Preprocessing
     ↓
Train / Test Split
     ↓
Convert text → numbers
     ↓
Logistic Regression
     ↓
┌──────────┬──────────┬──────────────┐
│  Ridge   │  Lasso   │ Elastic Net  │
│    L2    │    L1    │    L1 + L2   │
└──────────┴──────────┴──────────────┘
     ↓
Compare Accuracy + other metrics
"""

"""
Training samples: 40000
Testing samples: 10000
Vocabulary size: 37822

Accuracy Comparison:
Ridge:       0.8991
Lasso:       0.8986
Elastic Net: 0.8749

Non-zero weights:
Ridge:       37822 out of 37822
Lasso:        6704 out of 37822
Elastic Net: 32174 out of 37822
"""

"""
Observations:

- Ridge and Lasso are almost equal (difference 0.0005 = 5 reviews out of
  10,000). That is too small to say one is better.

- Lasso kept only 6,704 of 37,822 words (about 18%) and still reached almost
  the same accuracy. This shows L1 feature selection in practice: most words
  are not needed for the decision.

- Ridge with C=1.0 is the same as the default LogisticRegression() used in
  logistic_regression.py, which is why its accuracy (0.8991) matches there.

- Elastic Net scored lower (0.8749). This is most likely because it was
  trained with shortened settings (max_iter=100, tol=1e-2) to save time, so
  saga stopped before reaching the best solution -- not because Elastic Net
  is a worse method. Since the loss is convex, with enough iterations it
  should reach a solution close to the others.
"""