import requests

url = "http://127.0.0.1:8000/predict"

test_reviews = [
    "This movie was amazing and I really loved it!",
    "This movie was terrible and I hated it.",
    "The movie was okay, but nothing special.",
    "I really enjoyed this film.",
    "The movie was boring and disappointing."
]

for review in test_reviews:
    response = requests.post(
        url,
        json={"review": review}
    )

    print("Review:", review)
    print("Status code:", response.status_code)
    print("Prediction:", response.json())
    print("-" * 50)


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
Positive / Negative
   ↓
JSON response
"""