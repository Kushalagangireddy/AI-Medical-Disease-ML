from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load trained ML model
model = joblib.load("disease_model.pkl")

# Load symptom encoder
mlb = joblib.load("symptom_encoder.pkl")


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
            str(symptom).strip().lower().replace(" ", "_")
            for symptom in symptoms
        ]

        # Create feature vector
        input_data = np.zeros(len(mlb.classes_))

        unknown_symptoms = []

        for symptom in symptoms:

            if symptom in mlb.classes_:

                index = list(mlb.classes_).index(symptom)
                input_data[index] = 1

            else:
                unknown_symptoms.append(symptom)

        # Reshape
        input_data = input_data.reshape(1, -1)

        # Predict disease
        prediction = model.predict(input_data)[0]

        # Calculate confidence
        probabilities = model.predict_proba(input_data)
        confidence = float(np.max(probabilities) * 100)

        return jsonify({
            "disease": prediction,
            "confidence": round(confidence, 2),
            "unknownSymptoms": unknown_symptoms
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