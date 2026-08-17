import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ==========================================
# LOAD DATASET
# ==========================================

data = pd.read_csv("../dataset.csv")

print("Dataset loaded successfully!")
print("Rows:", len(data))
print("Columns:", len(data.columns))


# ==========================================
# CLEAN COLUMN NAMES
# ==========================================

data.columns = data.columns.str.strip()


# ==========================================
# GET ALL SYMPTOM COLUMNS
# ==========================================

symptom_columns = [
    column
    for column in data.columns
    if column.startswith("Symptom_")
]

print("Number of symptom columns:", len(symptom_columns))


# ==========================================
# CLEAN SYMPTOMS
# ==========================================

for column in symptom_columns:

    data[column] = (
        data[column]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )


# ==========================================
# CREATE SYMPTOM LIST
# ==========================================

data["symptoms"] = data[symptom_columns].apply(
    lambda row: [
        symptom
        for symptom in row
        if symptom != ""
        and symptom != "nan"
    ],
    axis=1
)


# ==========================================
# CREATE FEATURES
# ==========================================

mlb = MultiLabelBinarizer()

X = mlb.fit_transform(data["symptoms"])

y = (
    data["Disease"]
    .astype(str)
    .str.strip()
)


print("Number of unique symptoms:", len(mlb.classes_))
print("Number of diseases:", y.nunique())


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# RANDOM FOREST MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\nTraining model...")

model.fit(
    X_train,
    y_train
)


# ==========================================
# EVALUATE MODEL
# ==========================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n===================================")
print("ML MODEL TRAINING COMPLETED")
print("===================================")

print(
    "Number of records:",
    len(data)
)

print(
    "Number of symptoms:",
    len(mlb.classes_)
)

print(
    "Number of diseases:",
    len(model.classes_)
)

print(
    "Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# SAVE MODEL
# ==========================================

joblib.dump(
    model,
    "disease_model.pkl"
)

joblib.dump(
    mlb,
    "symptom_encoder.pkl"
)


print("\n===================================")
print("MODEL FILES SAVED")
print("===================================")

print("disease_model.pkl")
print("symptom_encoder.pkl")
 
 