from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load the trained model and vectorizer
model = joblib.load("manglish_hate_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    comment = data.get("text", "")

    # Transform input text using the vectorizer
    text_vectorized = vectorizer.transform([comment])
    prediction = model.predict(text_vectorized)[0]

    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(debug=True)
