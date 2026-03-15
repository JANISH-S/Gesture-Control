import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe
mp_selfie_segmentation = mp.solutions.selfie_segmentation
selfie_segmentation = mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

# Faster cartoonify function
def cartoonify(frame):
    # downscale for speed
    small = cv2.resize(frame, None, fx=0.5, fy=0.5)

    # fast bilateral filter
    color = cv2.bilateralFilter(small, d=5, sigmaColor=50, sigmaSpace=50)

    # upscale back
    color = cv2.resize(color, (frame.shape[1], frame.shape[0]))

    # edge detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 2)
    edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # mix cartoon + edges
    return cv2.bitwise_and(color, edges)

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Webcam not detected!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # segmentation
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = selfie_segmentation.process(rgb)
        mask = results.segmentation_mask > 0.5

        # black background
        bg = np.zeros_like(frame, np.uint8)

        # cartoon effect (fast)
        cartoon = cartoonify(frame)

        # apply background removal to cartoon output
        output = np.where(mask[:, :, None], cartoon, bg)

        cv2.imshow("Cartoon Background Removal", output)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

main()
