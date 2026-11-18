import re
import joblib
from fastapi import FastAPI
from pydantic import BaseModel


# 1.---------------- Load model and vectorizer ----------------

model = joblib.load('svm_model.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')


# 2.---------------- Create FastAPI app ----------------

app = FastAPI()


# 3.---------------- Text cleaning ----------------

"""
Training:
Tweet → Cleaning → TF-IDF → Model

API:
New Tweet → Cleaning → TF-IDF → Model

إذا اختلف الـpreprocessing، ممكن يصير mismatch.
"""
def clean_tweet(text):

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)

    # Remove mentions
    text = re.sub(r'@\w+', '', text)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text



# 4.---------------- Request format ----------------

class TweetRequest(BaseModel):
    text: str


# 5. ---------------- Prediction endpoint ----------------

@app.post('/predict')
def predict(request: TweetRequest):  # يستقبل الـtweet

    clean_text = clean_tweet(request.text)

    tweet_vector = vectorizer.transform([clean_text])  # نحوّل الـtweet إلى نفس representation التي استخدمناها في training

    prediction = model.predict(tweet_vector)[0]

    label_mapping = {
        0: 'Negative',
        1: 'Positive',
        2: 'Neutral',
        3: 'Irrelevant'
    }

    return {
        'text': request.text,
        'prediction': label_mapping[prediction]
    }