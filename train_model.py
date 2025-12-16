import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Load dataset
data = pd.read_csv("diabetes.csv")

X = data.drop("Diagnosis", axis=1)
y = data["Diagnosis"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train model
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# Save model & scaler
pickle.dump(model, open("trained_model.sav", "wb"))
pickle.dump(scaler, open("scaler.sav", "wb"))

print("Model and scaler saved successfully")
