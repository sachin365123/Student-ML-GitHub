
import pandas as pd
import streamlit as st

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Step 1: Read the CSV dataset
df = pd.read_csv("data/students.csv")

# Step 2: Separate input and output
X = df[["Study_Hours"]]
y = df["Passed"]

# Step 3: Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic", LogisticRegression())
])

# Step 4: Train the model
model.fit(X, y)

# Step 5: Create Streamlit interface
st.title("Student Pass Prediction")
st.write("Predict whether a student will pass or fail.")

# Step 6: Get new test record
hours = st.number_input(
    "Enter Study Hours",
    min_value=0.0,
    max_value=12.0,
    value=6.5,
    step=0.5
)

# Step 7: Predict
if st.button("Predict"):
    test_record = pd.DataFrame({
        "Study_Hours": [hours]
    })

    prediction = model.predict(test_record)[0]
    probability = model.predict_proba(test_record)[0][1]

    if prediction == 1:
        st.success("Prediction: PASS")
    else:
        st.error("Prediction: FAIL")

    st.write(f"Pass Probability: {probability:.2%}")
