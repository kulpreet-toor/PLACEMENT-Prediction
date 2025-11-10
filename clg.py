import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

@st.cache_data
def load_and_train_model():
    df = pd.read_csv("CollegePlacement.csv")

    

    # Encode any categorical text columns
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Automatically use the last column as target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    return model, label_encoders, X.columns.tolist()

model, label_encoders, feature_names = load_and_train_model()

st.title("🎓College Placement Predictor🎓")
st.write("Enter your academic details to predict placement.")

# Input fields
iq = st.number_input("IQ", 0, 200, 100)
prev_sem = st.number_input("Previous Semester Result (%)", 0.0, 100.0, 75.0)
cgpa = st.number_input("CGPA", 0.0, 10.0, 7.5)
academic_perf = st.selectbox("Academic Performance", ["Poor", "Average", "Good", "Excellent"])
extra_curricular = st.selectbox("Extra Curricular Score", ["Low", "Medium", "High"])
communication = st.slider("Communication Skills (1–10)", 1, 10, 7)
projects_completed = st.number_input("Projects Completed", 0, 20, 3)
internship_exp = st.selectbox("Internship Experience", ["No", "Yes"])

academic_map = {"Poor": 1, "Average": 2, "Good": 3, "Excellent": 4}
extra_map = {"Low": 1, "Medium": 2, "High": 3}
internship_map = {"No": 0, "Yes": 1}

input_data = pd.DataFrame({
    "IQ": [iq],
    "Prev_Sem_Result": [prev_sem],
    "CGPA": [cgpa],
    "Academic_Performance": [academic_map[academic_perf]],
    "Extra_Curricular_Score": [extra_map[extra_curricular]],
    "Communication_Skills": [communication],
    "Projects_Completed": [projects_completed],
    "Internship_Experience_Yes": [internship_map[internship_exp]]
})

for col in feature_names:
    if col not in input_data.columns:
        input_data[col] = 0
input_data = input_data[feature_names]

if st.button("🔍 Predict Placement"):
    pred = model.predict(input_data)[0]
    placement_status = "✅ Placed" if pred == 1 else "❌ Not Placed"
    st.success(f"**Prediction:** {placement_status}")
