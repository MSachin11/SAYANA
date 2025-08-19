import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm # pip install tqdm

# --- CONFIGURATION (MUST MATCH train_model.py & realtime_detection.py) ---
# IMPORTANT: This list now ONLY contains numbers and letters
SIGNS = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', # Numbers
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z' # Letters
] 

SEQUENCE_LENGTH = 30 # Number of frames per sequence for the LSTM model
TARGET_DATA_ROOT = "sign_data" # The main folder where all processed NPYs will be saved

# Ensure target directories exist
os.makedirs(TARGET_DATA_ROOT, exist_ok=True)
for sign in SIGNS:
    os.makedirs(os.path.join(TARGET_DATA_ROOT, sign), exist_ok=True)
    print(f"Ensured directory exists for: {os.path.join(TARGET_DATA_ROOT, sign)}")


# --- Mediapipe Setup: SWITCHING FROM HOLISTIC TO HANDS ---
# This is the crucial fix. We are now using a model specific to hands.
mp_hands = mp.solutions.hands

# --- Keypoint Extraction & Normalization Functions ---
def extract_keypoints(results):
    # This function is now correctly extracting keypoints for only a single hand
    # as seen in your image. It assumes only one hand is present.
    if results.multi_hand_landmarks:
        # Get the first (and likely only) detected hand's landmarks
        hand_landmarks = results.multi_hand_landmarks[0]
        hand_keypoints = np.array([[res.x, res.y, res.z] for res in hand_landmarks.landmark]).flatten()
        return np.nan_to_num(hand_keypoints)
    else:
        # If no hand is detected, return zeros for 21 landmarks * 3 coords
        return np.zeros(21*3)

def normalize_keypoints(keypoints):
    keypoints = keypoints.astype(np.float32)
    min_val = np.min(keypoints)
    max_val = np.max(keypoints)
    if (max_val - min_val) > 1e-6:
        keypoints = (keypoints - min_val) / (max_val - min_val)
    else:
        keypoints = np.zeros_like(keypoints)
    return keypoints

def process_image_to_normalized_sequence(image_path, hands_model, target_length=SEQUENCE_LENGTH):
    frame = cv2.imread(image_path)
    if frame is None:
        return None
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process with the hands model
    results = hands_model.process(image_rgb)
    
    keypoints = extract_keypoints(results)
    normalized_keypoints = normalize_keypoints(keypoints)
    
    repeated_sequence = np.tile(normalized_keypoints, (target_length, 1))
    return repeated_sequence

# =========================================================================
# --- MAIN DATASET PROCESSING FUNCTION (CUSTOMIZED FOR YOUR KAGGLE DATASET) ---
# =========================================================================

def process_isl_kaggle_alphabet_numbers_dataset(kaggle_isl_root_path):
    print(f"\n--- Processing Kaggle ISL Alphabet/Numbers from: {kaggle_isl_root_path} ---")
    if not os.path.exists(kaggle_isl_root_path):
        print(f"Error: Kaggle ISL root path not found: {kaggle_isl_root_path}. Skipping.")
        return

    # Initialize MediaPipe Hands outside the loop for efficiency
    with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands_batch:
        
        for class_folder_name in tqdm(os.listdir(kaggle_isl_root_path), desc="Kaggle ISL Classes"):
            mapped_sign_name = class_folder_name
            
            if mapped_sign_name not in SIGNS:
                continue

            sign_target_dir = os.path.join(TARGET_DATA_ROOT, mapped_sign_name)
            os.makedirs(sign_target_dir, exist_ok=True)

            current_seq_idx_for_sign = 0
            existing_files = [f for f in os.listdir(sign_target_dir) if f.startswith(f"{mapped_sign_name}_")]
            if existing_files:
                try:
                    max_existing_seq = max([int(f.split('_')[1]) for f in existing_files if f.split('_')[1].isdigit()])
                    current_seq_idx_for_sign = max_existing_seq + 1
                except ValueError:
                    pass 

            full_class_path = os.path.join(kaggle_isl_root_path, class_folder_name)
            if os.path.isdir(full_class_path):
                image_files = [f for f in os.listdir(full_class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                image_files.sort()

                for image_file in tqdm(image_files, desc=f"  Images for {mapped_sign_name}", leave=False):
                    image_full_path = os.path.join(full_class_path, image_file)
                    
                    processed_sequence = process_image_to_normalized_sequence(image_full_path, hands_batch)
                    
                    if processed_sequence is not None:
                        for frame_num, kp_frame in enumerate(processed_sequence):
                            npy_path = os.path.join(sign_target_dir, f"{mapped_sign_name}_{current_seq_idx_for_sign}_{frame_num}.npy")
                            np.save(npy_path, kp_frame)
                        current_seq_idx_for_sign += 1

    print("\n--- Finished processing Kaggle ISL Alphabet/Numbers ---")


# =========================================================================
# --- MAIN EXECUTION ---
# =========================================================================
if __name__ == "__main__":
    print("Starting external dataset processing.")
    print(f"Target directory for processed NPYs: {TARGET_DATA_ROOT}")
    print(f"Signs configured for processing: {SIGNS}")

    KAGGLE_ISL_ALPHA_NUM_PATH = "DATASET/Indian" # <<<--- CONFIRM THIS IS YOUR EXACT PATH

    process_isl_kaggle_alphabet_numbers_dataset(KAGGLE_ISL_ALPHA_NUM_PATH) 

    print("\nAll external dataset processing complete. Now, run train_model.py!")