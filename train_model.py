import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("CollegePlacement.csv")  # Make sure this CSV is in same folder

# Drop unnecessary columns if present
df = df.drop(columns=['Student_ID', 'Name'], errors='ignore')

# Encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Check that 'Placement' column exists
if 'Placement' not in df.columns:
    raise KeyError("'Placement' column not found. Please check your CSV.")

# Split features and labels
X = df.drop(columns=['Placement'])
y = df['Placement']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Balance data
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_res, y_train_res)

# Save model and feature names
joblib.dump(model, "best_model.pkl")
joblib.dump(X.columns.tolist(), "feature_names.pkl")

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"✅ Model trained and saved successfully! Accuracy: {accuracy:.2f}")
