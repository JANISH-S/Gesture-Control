import cv2
import mediapipe as mp
import pandas as pd
import time

# Setup MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# Ask user for the pose label
label = input("Enter the pose label (e.g. standing, fallen): ")

# Video capture
cap = cv2.VideoCapture(0)

data = []
sample_interval = 2  # seconds
samples_to_collect = 40
last_capture_time = time.time()
collected_samples = 0

print(f"[INFO] Starting auto-capture for label: '{label}'")

while cap.isOpened() and collected_samples < samples_to_collect:
    ret, frame = cap.read()
    if not ret:
        break

    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        current_time = time.time()
        if current_time - last_capture_time >= sample_interval:
            keypoints = []
            for lm in results.pose_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
            keypoints.append(label)
            data.append(keypoints)
            collected_samples += 1
            last_capture_time = current_time
            print(f"[✓] Collected sample {collected_samples}/{samples_to_collect}")

        # Display sample count on screen
        cv2.putText(frame, f"Samples: {collected_samples}/{samples_to_collect}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Pose Data Collector", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Release and save
cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(data)
df.to_csv(f"{label}_pose_data.csv", index=False)
print(f"[✅] Saved {collected_samples} samples for label '{label}' to CSV")
