
import joblib

model = joblib.load("sentiment_model.pkl")

reviews = [
    "The food was amazing and the staff were friendly.",
    "The food was cold and the service was terrible.",
    "I love this restaurant.",
    "The waiter was rude and the table was dirty.",
    "The pizza was delicious but the service was slow."
]

for review in reviews:
    prediction = model.predict([review])[0]

    sentiment = "Positive" if prediction == 1 else "Negative"

    print("Review:", review)
    print("ML Prediction:", sentiment)
    print("-" * 60)
