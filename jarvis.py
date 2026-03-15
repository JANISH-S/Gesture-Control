import cv2
import mediapipe as mp
import pyttsx3
import time

# Voice configuration
VOICE_INDEX = 1      # Change index to select different voices
SPEAKING_RATE = 160  # Set speaking rate

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Initialize text-to-speech engine
jarvis = pyttsx3.init()
voices = jarvis.getProperty('voices')
if VOICE_INDEX < len(voices):
    jarvis.setProperty('voice', voices[VOICE_INDEX].id)
jarvis.setProperty('rate', SPEAKING_RATE)

def speak(text):
    print(f"[JARVIS] {text}")
    jarvis.say(text)
    jarvis.runAndWait()

# JARVIS introduction
intro = (
    "Greetings, I am JARVIS — "
    "Just A Rather Very Intelligent System. "
    "Initializing gesture-based command interface. "
    "Optimizing visual systems. "
    "Calibrating neural motion detection. "
    "Awaiting user input. All systems nominal."
)
speak(intro)

# Webcam Setup
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Finger tips
tip_ids = [4, 8, 12, 16, 20]

# Interaction state
step = 1
selected_device = None
selected_action = None
cooldown = 0  # Frame cooldown to avoid immediate repeats

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    fingers = []

    if cooldown > 0:
        cooldown -= 1

    if results.multi_hand_landmarks and cooldown == 0:
        for hand_landmark in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmark.landmark):
                h, w, _ = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((id, cx, cy))

            if lm_list:
                fingers.append(1 if lm_list[tip_ids[0]][1] > lm_list[tip_ids[0] - 1][1] else 0)
                for i in range(1, 5):
                    fingers.append(1 if lm_list[tip_ids[i]][2] < lm_list[tip_ids[i] - 2][2] else 0)

                # Step 1: Select Device
                if step == 1:
                    if fingers == [1, 1, 0, 0, 0]:
                        selected_device = "Switch 1"
                        speak("Switch 1 selected")
                        step = 2
                        cooldown = 20
                    elif fingers == [0, 1, 1, 0, 0]:
                        selected_device = "Switch 2"
                        speak("Switch 2 selected")
                        step = 2
                        cooldown = 20

                # Step 2: Select Action
                elif step == 2:
                    if fingers == [1, 1, 1, 1, 1]:
                        selected_action = "Activated"
                        speak(f"{selected_device} powering up")
                        step = 3
                        cooldown = 20
                    elif fingers == [0, 0, 0, 0, 0]:
                        selected_action = "Deactivated"
                        speak(f"{selected_device} powering down")
                        step = 3
                        cooldown = 20

            mp_draw.draw_landmarks(frame, hand_landmark, mp_hands.HAND_CONNECTIONS)

    # Display result
    if step == 3 and selected_device and selected_action:
        msg = f"{selected_device} {selected_action}"
        cv2.putText(frame, msg, (10, 70), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        # Reset for next command
        step = 1
        selected_device = None
        selected_action = None
        cooldown = 30

    elif step == 1:
        cv2.putText(frame, "Gesture 'L' = switch 1 | 'V' = switch 2", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    elif step == 2:
        cv2.putText(frame, "Palm = Activate | Fist = Deactivate", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    # Show webcam feed
    cv2.imshow("J.A.R.V.I.S Gesture Interface", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
