import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("data/isl_landmarks.csv")

# Separate features and labels
X = data.drop("label", axis=1)
y = data["label"]

# Check dataset
print("Total samples:", len(data))
print("Classes:", sorted(y.unique()))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
with open("model.p", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully as model.p")