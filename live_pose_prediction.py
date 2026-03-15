import cv2
import mediapipe as mp
import numpy as np
import pickle

# Load your trained model
with open("pose_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# Setup MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    if results.pose_landmarks:
        # Draw pose landmarks
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Extract 33 landmarks → (x, y, z) = 99 values
        keypoints = []
        for lm in results.pose_landmarks.landmark:
            keypoints.extend([lm.x, lm.y, lm.z])

        # Convert to numpy array and reshape
        keypoints_np = np.array(keypoints).reshape(1, -1)

        # Predict with confidence
try:
    proba = model.predict_proba(keypoints_np)[0]  # Get probability for each class
    class_index = np.argmax(proba)
    confidence = proba[class_index]
    prediction = model.classes_[class_index]

    # Only show "standing" if confidence is high
    if prediction == "standing" and confidence > 0.85:
        cv2.putText(frame, f"Pose: {prediction}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
except Exception as e:
    print("[!] Prediction error:", e)

cap.release()
cv2.destroyAllWindows()
