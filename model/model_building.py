import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 1. Load dataset
# Dataset should be train.csv placed in the same folder as this notebook
df = pd.read_csv("train.csv")

# 2. Select required features
selected_features = ["Pclass", "Sex", "Age", "Fare", "Embarked"]
df = df[selected_features + ["Survived"]]

# 3. Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# 4. Encode categorical variables
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# 5. Split features and target
X = df[selected_features]
y = df["Survived"]

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. Feature scaling (numeric features)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 8. Model training
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# 9. Evaluation
y_pred = model.predict(X_test_scaled)
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

# 10. Save model and scaler
with open("titanic_survival_model.pkl", "wb") as f:
    pickle.dump((model, scaler), f)

print("Model saved successfully!")

# 11. Reload model (proof of persistence)
with open("titanic_survival_model.pkl", "rb") as f:
    loaded_model, loaded_scaler = pickle.load(f)

sample = X_test.iloc[[0]]
sample_scaled = loaded_scaler.transform(sample)
print("Reloaded model prediction:", loaded_model.predict(sample_scaled))
