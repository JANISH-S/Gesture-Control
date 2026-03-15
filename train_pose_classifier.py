import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle

# Step 1: Load your master dataset
df = pd.read_csv("master_pose_data.csv")

# Step 2: Split into features and labels
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Step 3: Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 5: Evaluate accuracy
accuracy = model.score(X_test, y_test)
print(f"[✅] Model trained with accuracy: {accuracy * 100:.2f}%")

# Step 6: Save the model to .pkl
with open("pose_classifier.pkl", "wb") as f:
    pickle.dump(model, f)

print("[💾] Model saved as pose_classifier.pkl")
