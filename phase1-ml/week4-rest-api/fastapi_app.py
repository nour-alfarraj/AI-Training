from fastapi import FastAPI
from pydantic import BaseModel  # to define the expected request shape
import joblib  # to load the saved model

from preprocessing import preprocess

from scipy.sparse import lil_matrix
import numpy as np


# ---------------- Load Model + Vocabulary ----------------

model = joblib.load("model.pkl")
vocab_index = joblib.load("vocab_index.pkl")


# ---------------- FastAPI App ----------------

app = FastAPI()  # create the API app


# ---------------- Request Format ----------------

class ReviewRequest(BaseModel):
    review: str
    # defines the expected JSON shape for the request
    # must contain a "review" field of type string.


# ---------------- Vectorization ----------------

def word_frequency(tokens):
    word_freq = {}

    for word in tokens:
        word_freq[word] = word_freq.get(word, 0) + 1

    return word_freq


def vectorize_review(review, vocab_index):
    matrix = lil_matrix(
        (1, len(vocab_index)),
        dtype=np.float32
    )

    freq = word_frequency(review.split())

    for word, count in freq.items():
        col = vocab_index.get(word)

        if col is not None:
            matrix[0, col] = count

    return matrix.tocsr()


# ---------------- Prediction Endpoint ----------------

@app.post("/predict")
def predict_sentiment(request: ReviewRequest):

    clean_review = preprocess(request.review)

    review_vector = vectorize_review(
        clean_review,
        vocab_index
    ) # text -- clean text -- numeric vector -- ready for the model
    prediction = model.predict(review_vector)[0]  # model.predict 0/1

    sentiment = "positive" if prediction == 1 else "negative"

    return {
        "prediction": int(prediction),
        "sentiment": sentiment
    }
    # the main endpoint: receive a review -> clean it -> vectorize it
    # -> predict -> return the result as JSON.


"""
Request
   ↓
ReviewRequest
   ↓
preprocess()
   ↓
vectorize_review()
   ↓
model.predict()
   ↓
JSON response
"""