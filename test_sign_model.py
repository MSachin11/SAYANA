import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import time
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# =========================
# CONFIGURATION
# =========================
MODEL_PATH = 'cnn_lstm_model.h5'
SEQUENCE_LENGTH = 30
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
CONF_THRESHOLD = 0.5
SMOOTH_WINDOW = 5

SIGNS = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'
]

# Load the trained model
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'cnn_lstm_model.h5' exists in the same directory.")
    exit()

# =========================
# Runtime Variables
# =========================
sequence = deque(maxlen=SEQUENCE_LENGTH)
predictions = deque(maxlen=SMOOTH_WINDOW)
display_text = "Detecting..."
last_displayed_sign = ""
display_start_time = time.time()
DISPLAY_DURATION = 2.0
hand_bounding_box = None

# Start webcam and Mediapipe
cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

if not cap.isOpened():
    print("Error: Could not open webcam. Exiting.")
    exit()

print("Starting real-time sign detection. Please place your hand clearly in the frame.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame, exiting.")
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    results = hands.process(image_rgb)
    
    cropped_frame_for_model = None
    processed_hand_preview = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        x_min, y_min, x_max, y_max = width, height, 0, 0
        for landmark in hand_landmarks.landmark:
            x, y = int(landmark.x * width), int(landmark.y * height)
            x_min, y_min = min(x_min, x), min(y_min, y)
            x_max, y_max = max(x_max, x), max(y_max, y)
        
        padding = 40
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(width, x_max + padding)
        y_max = min(height, y_max + padding)
        
        hand_bounding_box = (x_min, y_min, x_max, y_max)
        
        cropped_hand = frame[y_min:y_max, x_min:x_max]
        
        if cropped_hand.size > 0:
            gray_hand = cv2.cvtColor(cropped_hand, cv2.COLOR_BGR2GRAY)
            thresholded_hand = cv2.adaptiveThreshold(
                gray_hand, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 2
            )
            
            processed_hand_preview = cv2.resize(cv2.cvtColor(thresholded_hand, cv2.COLOR_GRAY2BGR), (IMAGE_WIDTH, IMAGE_HEIGHT))
            
            cropped_frame_for_model = processed_hand_preview / 255.0

    if hand_bounding_box:
        cv2.rectangle(frame, (hand_bounding_box[0], hand_bounding_box[1]), (hand_bounding_box[2], hand_bounding_box[3]), (0, 255, 0), 2)
        
    if cropped_frame_for_model is not None:
        sequence.append(cropped_frame_for_model)
    else:
        sequence.append(np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, 3)))
    
    if len(sequence) == SEQUENCE_LENGTH:
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        
        pred_idx = np.argmax(res)
        pred_sign = SIGNS[pred_idx]
        conf = res[pred_idx]
        
        print(f"Probabilities: {pred_sign} ({conf:.2f})")

        if conf >= CONF_THRESHOLD:
            predictions.append(pred_sign)
        else:
            predictions.append(None)
        
        current_window_counts = {}
        for p in predictions:
            if p is not None:
                current_window_counts[p] = current_window_counts.get(p, 0) + 1
        
        if current_window_counts:
            most_common_sign = max(current_window_counts, key=current_window_counts.get)
            if current_window_counts[most_common_sign] >= (SMOOTH_WINDOW // 2) + 1:
                if most_common_sign != last_displayed_sign:
                    display_text = most_common_sign
                    last_displayed_sign = most_common_sign
                    display_start_time = time.time()
            elif time.time() - display_start_time > DISPLAY_DURATION:
                display_text = "Detecting..."
                last_displayed_sign = ""
        else:
            if time.time() - display_start_time > DISPLAY_DURATION:
                display_text = "Detecting..."
                last_displayed_sign = ""
    
    cv2.putText(frame, display_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)
    
    cv2.imshow('Processed Hand for Model', processed_hand_preview)
    cv2.imshow('Sign Detection', frame)
    
    if cv2.waitKey(10) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("Real-time detection stopped.")