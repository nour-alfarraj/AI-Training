import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


# ---------------- Load data ----------------

columns = ['tweet_id', 'entity', 'sentiment', 'text']

train_df = pd.read_csv('twitter_training.csv', header=None, names=columns)
val_df = pd.read_csv('twitter_validation.csv', header=None, names=columns)

train_df = train_df.dropna(subset=['text'])
val_df = val_df.dropna(subset=['text'])
train_df = train_df[train_df['text'].str.strip() != '']
val_df = val_df[val_df['text'].str.strip() != '']

label_mapping = {'Negative': 0, 'Positive': 1, 'Neutral': 2, 'Irrelevant': 3}
train_df['label'] = train_df['sentiment'].map(label_mapping)
val_df['label'] = val_df['sentiment'].map(label_mapping)


# ---------------- Three hashtag-handling variants ----------------

def clean_tweet(text, hashtag_mode):
    text = re.sub(r'https?://\S+|www\.\S+', '', text)   # URLs
    text = re.sub(r'@\w+', '', text)                     # mentions

    if hashtag_mode == 'attached':
        pass  # keep "#gaming" as one token, no change needed
    elif hashtag_mode == 'separated':
        text = re.sub(r'#', '# ', text)                  # "#gaming" -> "# gaming"
    elif hashtag_mode == 'removed':
        text = re.sub(r'#\w+', '', text)                 # remove hashtag

    text = re.sub(r'<.*?>', '', text)                    # HTML tags
    text = re.sub(r'\s+', ' ', text).strip()             # normalize whitespace
    return text


# ---------------- Run one variant: vectorize, train, evaluate ----------------

"""
clean
 ↓
TF-IDF
 ↓
Logistic Regression
 ↓
Prediction
 ↓
F1-macro
"""
def run_variant(hashtag_mode):  # 
    X_train = train_df['text'].apply(lambda t: clean_tweet(t, hashtag_mode))
    X_val = val_df['text'].apply(lambda t: clean_tweet(t, hashtag_mode))

    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r'(?u)\b\w+\b',
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_tfidf, train_df['label'])
    y_pred = model.predict(X_val_tfidf)

    f1_macro = f1_score(val_df['label'], y_pred, average='macro')

    return {
        'variant': hashtag_mode,
        'f1_macro': round(f1_macro, 4),
        'vocab_size': len(vectorizer.vocabulary_)
    }


results = [run_variant(mode) for mode in ['attached', 'separated', 'removed']]

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))