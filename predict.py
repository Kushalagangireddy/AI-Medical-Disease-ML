import joblib
import numpy as np

# Load trained model
model = joblib.load("disease_model.pkl")

# Load symptom encoder
mlb = joblib.load("symptom_encoder.pkl")

print("===================================")
print("AI DISEASE PREDICTION")
print("===================================")

symptoms_input = input(
    "Enter symptoms separated by comma: "
)

symptoms = [
    s.strip().lower().replace(" ", "_")
    for s in symptoms_input.split(",")
]

# Create empty feature vector
input_data = np.zeros(len(mlb.classes_))

# Add entered symptoms
for symptom in symptoms:

    if symptom in mlb.classes_:

        index = list(mlb.classes_).index(symptom)
        input_data[index] = 1

    else:

        print(f"Warning: '{symptom}' not found in dataset")


# Reshape for model
input_data = input_data.reshape(1, -1)

# Predict
prediction = model.predict(input_data)

# Confidence
probability = model.predict_proba(input_data)
confidence = np.max(probability) * 100

print()
print("===================================")
print("PREDICTION RESULT")
print("===================================")
print("Predicted Disease:", prediction[0])
print("Confidence:", round(confidence, 2), "%")
print("===================================")