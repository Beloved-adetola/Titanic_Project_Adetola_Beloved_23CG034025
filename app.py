import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("model/titanic_survival_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

st.set_page_config(page_title="Titanic Survival Prediction")

st.title("🚢 Titanic Survival Prediction System")
st.write("Predict whether a passenger would have survived the Titanic disaster.")

# User inputs
pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, step=1.0)
fare = st.number_input("Fare", min_value=0.0, step=1.0)
embarked = st.selectbox("Embarked Port", ["S", "C", "Q"])

# Encode inputs
sex_encoded = 1 if sex == "female" else 0
embarked_encoded = {"S": 0, "C": 1, "Q": 2}[embarked]

if st.button("Predict Survival"):
    input_df = pd.DataFrame(
        [[pclass, sex_encoded, age, fare, embarked_encoded]],
        columns=["Pclass", "Sex", "Age", "Fare", "Embarked"]
    )

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    result = "Survived" if prediction == 1 else "Did Not Survive"
    st.success(f"Prediction Result: **{result}**")
