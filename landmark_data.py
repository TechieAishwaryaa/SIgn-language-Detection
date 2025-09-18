import cv2
import mediapipe as mp
import pandas as pd
import os

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Start the webcam
cap = cv2.VideoCapture(0)

# Ask for gesture label
gesture_label = input("Enter the gesture label (e.g., 'Hello', 'Thank You', etc.): ")

# Initialize landmark storage
landmark_data = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])  # Store (x, y, z) coordinates
            
            row.append(gesture_label)  # Add gesture label **only to this row**
            landmark_data.append(row)  # Append to dataset

    # Show webcam feed
    cv2.imshow("Collecting Data", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Convert to DataFrame
df = pd.DataFrame(landmark_data)

# ✅ **Append to CSV Instead of Overwriting**
csv_filename = "gesture_data.csv"
if os.path.exists(csv_filename):
    df.to_csv(csv_filename, mode='a', header=False, index=False)  # Append mode
else:
    df.to_csv(csv_filename, index=False)  # Create new file if not exists

print(f"Gesture Data for '{gesture_label}' Saved!")
