import cv2
import mediapipe as mp
import csv
import os

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Create data folder
os.makedirs("data", exist_ok=True)

# CSV file
csv_file = "data/isl_landmarks.csv"

# Create CSV with headings if it doesn't exist
if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as file:
        writer = csv.writer(file)
        header = ["label"]

        for i in range(21):
            header.extend([f"x{i}", f"y{i}", f"z{i}"])

        writer.writerow(header)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera open nahi ho raha!")
    hands.close()
    exit()

print("ISL Data Collection Started")
print("A-Z gesture banao aur keyboard par alphabet press karo.")
print("Q press karke exit karo.")

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Camera frame nahi mil raha!")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    hand_detected = False
    landmark_list = []

    if results.multi_hand_landmarks:

        hand_detected = True

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw landmarks
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Extract 21 landmarks
        for landmark in hand_landmarks.landmark:
            landmark_list.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

    # Display instructions
    cv2.putText(
        frame,
        "Press A-Z to collect gesture",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    if hand_detected:
        cv2.putText(
            frame,
            "Hand Detected",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
    else:
        cv2.putText(
            frame,
            "Show your hand",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    cv2.imshow("ISL Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Exit
    if key == ord("q"):
        break

    # Collect A-Z gesture
    if ord("a") <= key <= ord("z"):

        label = chr(key).upper()

        if hand_detected:

            with open(csv_file, "a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([label] + landmark_list)

            print(f"Saved gesture: {label}")

        else:
            print("Hand detect nahi hua! Dobara try karo.")

# Release resources
cap.release()
hands.close()
cv2.destroyAllWindows()

print("Data collection stopped.")
print("CSV saved at:", csv_file)