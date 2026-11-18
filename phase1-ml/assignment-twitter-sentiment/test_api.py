import requests


url = "http://127.0.0.1:8000/predict"


# Test tweets
tweets = [
    "I absolutely love this game! It is amazing!",
    "This game is terrible. I hate it.",
    "The game was released on Tuesday.",
    "The company announced a new product today."
]


print("=" * 60)
print("API TEST RESULTS")
print("=" * 60)


for tweet in tweets:

    response = requests.post(   # يرسل POST request إلى FastAPI
        url,
        json={"text": tweet}
    )

    print("\nTweet:", tweet)
    print("Status code:", response.status_code)

    if response.status_code == 200:  # نتأكد هل الطلب نجح

        prediction = response.json()["prediction"]  # نأخذ prediction من response

        print("Prediction:", prediction)

    else:

        print("API request failed.")
        print("Response:", response.text)

    print("-" * 60)

    """
    test_api.py
      ↓
POST /predict
      ↓
api.py
      ↓
clean
      ↓
TF-IDF
      ↓
SVM
      ↓
prediction
      ↓
response
      ↓
test_api.py
    """