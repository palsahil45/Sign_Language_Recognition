import cv2
import mediapipe as mp
import time

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Webcam open
cap = cv2.VideoCapture(0)

previous_time = 0

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Camera frame nahi mil raha!")
        break

    # Flip camera
    frame = cv2.flip(frame, 1)

    # BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Hand detection
    results = hands.process(rgb_frame)

    # Draw landmarks
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # FPS calculation
    current_time = time.time()
    fps = 1 / (current_time - previous_time) if previous_time else 0
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (10, 70),
        cv2.FONT_HERSHEY_PLAIN,
        2,
        (0, 255, 0),
        2
    )

    cv2.imshow("ISL Hand Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()