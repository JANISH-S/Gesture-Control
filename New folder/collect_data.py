import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# Create the data folder if it doesn't exist
DATA_DIR = 'data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# Ask the user to label the gesture
label = input("Enter label for this gesture (e.g. A, B, Hello): ").strip()

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Initialize webcam
cap = cv2.VideoCapture(0)

samples = []
print("[INFO] Show the gesture. Press 'S' to save, 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read from webcam.")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmark in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmark, mp_hands.HAND_CONNECTIONS)

            # Collect the 21 landmark (x, y)
            lm = []
            for point in hand_landmark.landmark:
                lm.extend([point.x, point.y])

            # Show label on screen
            cv2.putText(frame, f"Label: {label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Handle key press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                samples.append(lm)
                print(f"[+] Saved sample #{len(samples)}")
            elif key == ord('q'):
                break
    else:
        cv2.putText(frame, "Show your hand clearly...", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Collecting Data - Press Q to Quit", frame)

    # Check again if user wants to quit (in case no hand detected)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()

# Save data to CSV
if samples:
    df = pd.DataFrame(samples)
    df['label'] = label
    file_path = os.path.join(DATA_DIR, f"{label}.csv")
    df.to_csv(file_path, index=False)
    print(f"[✔] Saved {len(samples)} samples to {file_path}")
else:
    print("[!] No samples were saved.")
