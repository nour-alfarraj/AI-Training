import re
import pandas as pd
import joblib  # to save the model

from sklearn.feature_extraction.text import TfidfVectorizer  # from text to numbers
from sklearn.linear_model import LogisticRegression  # model 1
from sklearn.svm import LinearSVC  # model 2
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold  # نجرب قيم مختلفة للـhyperparameter C ونختار الأفضل.


# 1.---------------- Load data ----------------

columns = ['tweet_id', 'entity', 'sentiment', 'text']

train_df = pd.read_csv(
    'twitter_training.csv',
    header=None, ###
    names=columns
)

val_df = pd.read_csv(
    'twitter_validation.csv',
    header=None,
    names=columns
)

print("Training shape:", train_df.shape)
print("Validation shape:", val_df.shape)

print("\nSentiment distribution:")
print(train_df['sentiment'].value_counts())  # توزيع الـclasses


# Always Check Raw Data First

"""
General rule: always look at the raw data before making any changes.
This gives us a reference point to compare after cleaning.
"""


# 2.---------------- Clean data ----------------

train_df = train_df.dropna(subset=['text'])  # remove missing text
val_df = val_df.dropna(subset=['text'])

train_df = train_df[train_df['text'].str.strip() != '']  # remove empty text
val_df = val_df[val_df['text'].str.strip() != '']


def clean_tweet(text):  # تأخذ tweet وتعمل عليه cleaning

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


train_df['clean_text'] = train_df['text'].apply(clean_tweet)
val_df['clean_text'] = val_df['text'].apply(clean_tweet)


# 3.---------------- Prepare labels ----------------

label_mapping = {
    'Negative': 0,
    'Positive': 1,
    'Neutral': 2,
    'Irrelevant': 3
}

train_df['label'] = train_df['sentiment'].map(label_mapping)  # يحوّل النص إلى الرقم
val_df['label'] = val_df['sentiment'].map(label_mapping)

X_train = train_df['clean_text']
y_train = train_df['label']

X_val = val_df['clean_text']
y_val = val_df['label']


# 4.---------------- TF-IDF ----------------

vectorizer = TfidfVectorizer(
    lowercase=False,
    token_pattern=r'(?u)\b\w+\b',  # يحدد كيف يتم تقسيم النص إلى tokens/words
    ngram_range=(1, 2),  # unigrams + bigrams
    min_df=2,
    sublinear_tf=True  # يغير طريقة حساب TF حتى لا تعطي الكلمات المتكررة جدًا وزنًا ضخمًا بشكل مبالغ فيه
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)

print("\nTF-IDF training shape:", X_train_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))


# 5.---------------- Logistic Regression baseline ----------------

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)  # train

y_pred = model.predict(X_val_tfidf)  # خلي الـ model يتوقع sentiment للـ validation tweets

print(
    "\nBaseline Accuracy:",
    accuracy_score(y_val, y_pred)  # actual labels  VS  predicted labels
)

print("\nBaseline Classification Report:")
"""
Precision
Recall
F1-score
Support
"""

print(
    classification_report(
        y_val,
        y_pred,
        target_names=label_mapping.keys()
    )
)


# 6.---------------- Logistic Regression tuning ----------------  نحسن الـ model

cv = StratifiedKFold(  # Stratified يعني نحافظ على توزيع الـclasses قدر الإمكان
    n_splits=3,
    shuffle=True,
    random_state=42
)
"""
Data
 ↓
Split into 3 parts

Fold 1 → validation
Fold 2 + 3 → training

ثم:

Fold 2 → validation
Fold 1 + 3 → training

ثم:

Fold 3 → validation
Fold 1 + 2 → training
"""

param_grid = {
    'C': [0.01, 0.1, 1, 10, 100]
}

grid_search = GridSearchCV(  # جرّب كل C مع cross-validation وشوف أي واحد يعطي أفضل F1-macro
    LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    param_grid,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1
)

grid_search.fit(X_train_tfidf, y_train)

print(
    "\nBest Logistic Regression parameters:",
    grid_search.best_params_  # best C
)

print(
    "Best Logistic Regression CV F1-macro:",
    grid_search.best_score_  
)


# 7.---------------- Evaluate best Logistic Regression ----------------

best_model = grid_search.best_estimator_  # Logistic Regression الذي وجدناه الأفضل

y_pred_best = best_model.predict(X_val_tfidf)  # نتوقع validation

logistic_accuracy = accuracy_score(y_val, y_pred_best)
logistic_f1 = f1_score(y_val, y_pred_best, average='macro')

print(
    "\nBest Logistic Regression Accuracy:",
    logistic_accuracy
)

print(
    "Best Logistic Regression F1-macro:",
    logistic_f1
)

print("\nBest Logistic Regression Classification Report:")

print(
    classification_report(
        y_val,
        y_pred_best,
        target_names=label_mapping.keys()
    )
)


# 8.---------------- Linear SVM tuning ----------------

svm_param_grid = {
    'C': [0.01, 0.1, 1, 10, 100]
}

svm_grid = GridSearchCV(
    LinearSVC(
        random_state=42,
        max_iter=10000
    ),
    svm_param_grid,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1
)

svm_grid.fit(X_train_tfidf, y_train)

print(
    "\nBest SVM parameters:",
    svm_grid.best_params_
)

print(
    "Best SVM CV F1-macro:",
    svm_grid.best_score_
)


# 9.---------------- Evaluate best SVM ----------------

best_svm = svm_grid.best_estimator_

y_pred_svm = best_svm.predict(X_val_tfidf)

svm_accuracy = accuracy_score(y_val, y_pred_svm)
svm_f1 = f1_score(y_val, y_pred_svm, average='macro')

print(
    "\nBest SVM Accuracy:",
    svm_accuracy
)

print(
    "Best SVM F1-macro:",
    svm_f1
)

print("\nBest SVM Classification Report:")

print(
    classification_report(
        y_val,
        y_pred_svm,
        target_names=label_mapping.keys()
    )
)


# 10.---------------- Confusion Matrix ----------------

print("\nSVM Confusion Matrix:")

cm = confusion_matrix(y_val, y_pred_svm)

print(cm)


# 11.---------------- Compare models ----------------

print("\nModel Comparison:")

print("Logistic Regression Accuracy:", logistic_accuracy)
print("Logistic Regression F1-macro:", logistic_f1)

print("Linear SVM Accuracy:", svm_accuracy)
print("Linear SVM F1-macro:", svm_f1)


# 12.---------------- Model Selection ----------------

"""
Model Selection:

I trained and compared two models:
Logistic Regression and Linear SVM.

The models were tuned using GridSearchCV with different
values of C.

The final model was selected based on validation accuracy
and cross-validation F1-macro.

The model with the better overall performance was selected
as the final model.
"""

if svm_accuracy >= logistic_accuracy and svm_f1 >= logistic_f1:

    final_model = best_svm

    print("\nFinal Model: Linear SVM")
    print("Reason: Better overall validation performance.")

else:

    final_model = best_model

    print("\nFinal Model: Logistic Regression")
    print("Reason: Better overall validation performance.")


# 13.---------------- Model strengths and weaknesses ----------------

print("\nModel Strengths and Weaknesses:")

print(
    "Accuracy measures the overall percentage of correct predictions."
)

print(
    "Precision, Recall, and F1-score show the performance of the model "
    "for each sentiment class."
)

print(
    "The confusion matrix helps identify which classes are confused "
    "with each other."
)

print(
    "The class with the highest F1-score is handled more effectively, "
    "while lower F1-scores indicate classes that are more difficult "
    "for the model to classify."
)


# 14.---------------- Save final model ----------------

# وهذا مهم جدًا لأن الـ API لاحقًا يحتاج نفس الـ vectorizer ونفس الـ model
joblib.dump(final_model, 'svm_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

print("\nModel and vectorizer saved successfully.")