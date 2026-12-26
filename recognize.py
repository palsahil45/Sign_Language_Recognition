import cv2
import mediapipe as mp
import pickle
import numpy as np
import pandas as pd

# Load trained model
with open("model.p", "rb") as file:
    model = pickle.load(file)

print("Model loaded successfully!")

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open nahi ho raha!")
    hands.close()
    exit()

print("Hand Gesture Recognition Started")
print("Press Q to exit")

# Feature column names (same as training CSV)
columns = []

for i in range(21):
    columns.extend([f"x{i}", f"y{i}", f"z{i}"])

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Camera frame nahi mil raha!")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb_frame = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Detect hand
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw hand landmarks
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Extract landmarks
        landmark_list = []

        for landmark in hand_landmarks.landmark:
            landmark_list.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        # Prepare prediction input
        input_data = pd.DataFrame(
            [landmark_list],
            columns=columns
        )

        # Predict alphabet
        prediction = model.predict(input_data)[0]

        # Prediction confidence
        probabilities = model.predict_proba(input_data)[0]
        confidence = np.max(probabilities) * 100

        # Display prediction
        cv2.putText(
            frame,
            f"Alphabet: {prediction}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.1f}%",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Show your hand",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # Show webcam
    cv2.imshow(
        "ISL Alphabet Recognition",
        frame
    )

    # Exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
hands.close()
cv2.destroyAllWindows()

print("Recognition stopped!")