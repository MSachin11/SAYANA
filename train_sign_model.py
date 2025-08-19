import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, TimeDistributed, Flatten, Input
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# =========================
# CONFIGURATION
# =========================
DATASET_PATH = "DATASET/Indian" 

# IMPORTANT: Added 'Nothing' class
SIGNS = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N',
    'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'Nothing'
]

SEQUENCE_LENGTH = 30
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 64
CHANNELS = 3
EPOCHS = 50
BATCH_SIZE = 16

# =========================
# DATA GENERATOR (FIXED)
# =========================
def create_sequence_generator(path, signs, sequence_length, image_size):
    """
    This function yields sequences and labels on-the-fly.
    """
    for sign_idx, sign_name in enumerate(signs):
        sign_folder = os.path.join(path, sign_name)
        if not os.path.exists(sign_folder):
            continue
        
        all_images = [os.path.join(sign_folder, f) for f in os.listdir(sign_folder) if str(f).endswith('.jpg')]
        all_images.sort()
        
        if len(all_images) < sequence_length:
            continue
        
        for i in range(len(all_images) - sequence_length + 1):
            sequence_images = []
            if all(all_images[i+j].split(os.sep)[-2] == sign_name for j in range(sequence_length)):
                for j in range(sequence_length):
                    img_path = all_images[i + j]
                    img = tf.keras.preprocessing.image.load_img(img_path, target_size=image_size)
                    img_array = tf.keras.preprocessing.image.img_to_array(img)
                    sequence_images.append(img_array)
                
                sequence_images = np.array(sequence_images) / 255.0
                label = to_categorical(sign_idx, num_classes=len(signs))
                yield sequence_images, label

# Create the full dataset from the generator
print("Creating dataset pipeline...")
dataset = tf.data.Dataset.from_generator(
    create_sequence_generator,
    args=[DATASET_PATH, SIGNS, SEQUENCE_LENGTH, (IMAGE_HEIGHT, IMAGE_WIDTH)],
    output_signature=(
        tf.TensorSpec(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS), dtype=tf.float32),
        tf.TensorSpec(shape=(len(SIGNS),), dtype=tf.float32)
    )
)

# Shuffle and batch the dataset
dataset = dataset.shuffle(buffer_size=1000).batch(BATCH_SIZE)

# Split into training and validation sets
print("Counting total sequences for train/test split...")
total_sequences = 0
for sign_name in SIGNS:
    sign_folder = os.path.join(DATASET_PATH, sign_name)
    if os.path.exists(sign_folder):
        num_images = len([f for f in os.listdir(sign_folder) if str(f).endswith('.jpg')])
        if num_images >= SEQUENCE_LENGTH:
            total_sequences += (num_images - SEQUENCE_LENGTH + 1)
print(f"Total sequences found: {total_sequences}")

train_size = int(0.9 * total_sequences)
val_size = total_sequences - train_size

train_dataset = dataset.take(train_size)
val_dataset = dataset.skip(train_size)

print(f"\nTraining on {train_size} sequences, validating on {val_size} sequences.")

# =========================
# MODEL ARCHITECTURE
# =========================
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS))
base_model.trainable = False

model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, CHANNELS)),
    TimeDistributed(base_model),
    TimeDistributed(Flatten()),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(SIGNS), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# =========================
# CALLBACKS AND TRAINING
# =========================
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ModelCheckpoint('cnn_lstm_model.h5', monitor='val_accuracy', save_best_only=True)
]

print("\nStarting model training...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset,
    callbacks=callbacks
)

# Evaluate the final model
loss, accuracy = model.evaluate(val_dataset)
print(f"\n[FINAL RESULT] Test Accuracy: {accuracy:.4f}")