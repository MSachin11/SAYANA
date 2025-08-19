import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- Mediapipe setup ---
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# --- Paths and Configuration ---
DATA_PATH = "sign_data"  # Folder to save numpy arrays
# IMPORTANT: Use consistent casing and spelling here and in train_model.py/realtime_detection.py
# Use underscores for multi-word signs to avoid path issues.
SIGNS = ["Hello", "Thank_you", "I_love_you", "yes", "no"]  # Initial classes for your own collection
NUM_SEQUENCES = 30   # Number of video samples (sequences) per class
SEQUENCE_LENGTH = 30 # Frames per video sample (sequence)

# Create folders for data storage
os.makedirs(DATA_PATH, exist_ok=True)
for sign in SIGNS:
    os.makedirs(os.path.join(DATA_PATH, sign), exist_ok=True)
    print(f"Ensured directory exists: {os.path.join(DATA_PATH, sign)}")

# --- Keypoint Extraction Function ---
def extract_keypoints(results):
    # Pose landmarks (33 * 3 = 99 values)
    pose = np.array([[res.x, res.y, res.z] for res in results.pose_landmarks.landmark]).flatten() \
        if results.pose_landmarks else np.zeros(33*3)
    # Left hand landmarks (21 * 3 = 63 values)
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() \
        if results.left_hand_landmarks else np.zeros(21*3)
    # Right hand landmarks (21 * 3 = 63 values)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() \
        if results.right_hand_landmarks else np.zeros(21*3)
    
    # Concatenate all keypoints. Use np.nan_to_num to handle any potential NaNs (e.g., if a hand is not detected)
    return np.nan_to_num(np.concatenate([pose, lh, rh]))

# --- Main Data Collection Loop ---
cap = cv2.VideoCapture(0) # Initialize webcam

if not cap.isOpened():
    print("Error: Could not open webcam. Exiting.")
    exit()

# Set drawing styles for landmarks
drawing_specs_pose = mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4)
connection_specs_pose = mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2)
drawing_specs_lh = mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4)
connection_specs_lh = mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
drawing_specs_rh = mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4)
connection_specs_rh = mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)


print("Starting data collection. Press 'ESC' to exit at any time.")

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    for sign in SIGNS:
        print(f"\n--- Collecting data for: '{sign}' ---")
        for sequence in range(NUM_SEQUENCES):
            # Give user time to prepare for the sequence
            print(f"  Preparing for sequence #{sequence+1} of '{sign}'...")
            for prep_frame in range(30): # Show a few preparation frames
                ret, frame = cap.read()
                if not ret: break
                frame = cv2.flip(frame, 1) # Flip horizontally for selfie-view
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, drawing_specs_pose, connection_specs_pose)
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, drawing_specs_lh, connection_specs_lh)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, drawing_specs_rh, connection_specs_rh)
                
                cv2.putText(image, f"GET READY FOR: {sign.upper()}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(image, f"Sequence: {sequence+1}/{NUM_SEQUENCES}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(image, "Sign when countdown starts...", (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                
                cv2.imshow('Collecting Sign Data', image)
                if cv2.waitKey(10) & 0xFF == 27: # ESC to exit
                    print("Exiting data collection.")
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()
            time.sleep(0.5) # Short pause before starting sequence

            print(f"  Recording sequence #{sequence+1} of '{sign}'...")
            for frame_num in range(SEQUENCE_LENGTH):
                ret, frame = cap.read()
                if not ret:
                    print(f"Warning: Failed to grab frame for {sign} sequence {sequence+1}, frame {frame_num}. Stopping collection for this sign.")
                    break # Break inner frame loop
                
                frame = cv2.flip(frame, 1) # Flip horizontally for selfie-view
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

                # Draw landmarks
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, drawing_specs_pose, connection_specs_pose)
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, drawing_specs_lh, connection_specs_lh)
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, drawing_specs_rh, connection_specs_rh)

                # Display instructions and progress
                cv2.putText(image, f"SIGNING: {sign.upper()}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(image, f"Sequence: {sequence+1}/{NUM_SEQUENCES}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(image, f"Frame: {frame_num+1}/{SEQUENCE_LENGTH}", (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
                
                # Extract keypoints and save
                keypoints = extract_keypoints(results)
                npy_path = os.path.join(DATA_PATH, sign, f"{sign}_{sequence}_{frame_num}.npy")
                np.save(npy_path, keypoints)

                cv2.imshow('Collecting Sign Data', image)
                if cv2.waitKey(10) & 0xFF == 27: # ESC key to exit
                    print("Exiting data collection.")
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()
            
            if not ret: # If frame grab failed, exit outer loops too
                print(f"Exiting sign '{sign}' collection early due to frame error.")
                break 
        
        if not ret: # If frame grab failed during sequence, exit all collection
            print("Exiting all data collection due to frame error.")
            break 

cap.release()
cv2.destroyAllWindows()
print("\nData collection complete!")
print(f"Data saved to: {DATA_PATH}")