from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

# Load trained ML model
model = joblib.load("disease_model.pkl")
encoder = joblib.load("symptom_encoder.pkl")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json()

        symptoms = data.get("symptoms", [])

        if not symptoms:
            return jsonify({
                "error": "No symptoms provided"
            }), 400

        # Clean symptoms
        symptoms = [
            str(symptom).strip().lower()
            for symptom in symptoms
        ]

        # Convert symptoms to ML features
        input_data = encoder.transform([symptoms])

        # Predict disease
        prediction = model.predict(input_data)[0]

        # Get confidence
        probabilities = model.predict_proba(input_data)[0]
        confidence = max(probabilities) * 100

        return jsonify({
            "disease": prediction,
            "confidence": round(confidence, 2)
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "AI Medical Disease Prediction API is running"
    })


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )