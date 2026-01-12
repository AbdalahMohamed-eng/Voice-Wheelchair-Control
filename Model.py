# Training the Command Recognition Model

import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from transformers import AutoFeatureExtractor, TFWav2Vec2ForSequenceClassification
from transformers import logging

DATASET_PATH = r"C:\Users\hp\voice_data"
COMMANDS = ["go_back", "move_forward", "stop", "turn_left", "turn_right", "intruder"]

SR = 16000
MAX_DURATION = 2.0 
BATCH_SIZE = 4
EPOCHS = 15  
LEARNING_RATE = 3e-5 

# Suppress non-critical warnings for cleaner output
logging.set_verbosity_error()

print(f"[INFO] Initiating Professional Training Protocol...")
print(f"[INFO] Dataset Source: {DATASET_PATH}")

# Standardizes audio length (padding or truncation) to ensure tensor compatibility.
label2id = {label: i for i, label in enumerate(COMMANDS)}
id2label = {i: label for i, label in enumerate(COMMANDS)}

def load_dataset(path):
    X_data = []
    y_data = []
    
    if not os.path.exists(path):
        print(f"[FATAL] Directory '{path}' not found.")
        print("       Please execute the data generation script first.")
        exit()

    for label in COMMANDS:
        folder = os.path.join(path, label)
        files = [f for f in os.listdir(folder) if f.endswith(".wav")]
        
        print(f"   [LOAD] Class '{label}': {len(files)} samples ingested.")
        
        for file in files:
            file_path = os.path.join(folder, file)
            audio, _ = librosa.load(file_path, sr=SR)
            input_len = int(SR * MAX_DURATION)
            
            # Pad or truncate audio to fixed length
            if len(audio) > input_len:
                audio = audio[:input_len]
            else:
                audio = np.pad(audio, (0, input_len - len(audio)), mode='constant')
                
            X_data.append(audio)
            y_data.append(label2id[label])
            
    return np.array(X_data), np.array(y_data)

X, y = load_dataset(DATASET_PATH)

# Initialize the Hugging Face Feature Extractor to vectorize audio inputs.
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"[INFO] Training Samples:   {len(X_train)}")
print(f"[INFO] Validation Samples: {len(X_val)}")
print("-" * 40)

print("[INFO] Vectorizing Audio Data...")
model_id = "facebook/wav2vec2-base"
feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

def preprocess(audio_arrays):
    inputs = feature_extractor(
        list(audio_arrays), 
        sampling_rate=SR, 
        padding=True, 
        return_tensors="tf"
    )
    return inputs.input_values

train_encodings = preprocess(X_train)
val_encodings = preprocess(X_val)

# Convert numpy arrays into optimized TensorFlow Datasets.
# Apply shuffling and batching for efficient GPU utilization.
train_dataset = tf.data.Dataset.from_tensor_slices((train_encodings, y_train))
train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE)

val_dataset = tf.data.Dataset.from_tensor_slices((val_encodings, y_val))
val_dataset = val_dataset.batch(BATCH_SIZE)

# Load the pre-trained Wav2Vec2 model.
# Compile with Adam optimizer and Sparse Categorical Crossentropy.
# Implement Early Stopping to prevent overfitting.
print("[INFO] Initializing Wav2Vec 2.0 Neural Architecture...")
model = TFWav2Vec2ForSequenceClassification.from_pretrained(
    model_id, 
    num_labels=len(COMMANDS), 
    id2label=id2label, 
    label2id=label2id, 
    from_pt=True 
)

optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])

early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("[INFO] STARTING TRAINING SEQUENCE...")
history = model.fit(train_dataset, validation_data=val_dataset, epochs=EPOCHS, callbacks=[early_stopping])

# Save the fine-tuned model and feature extractor to disk for production deployment.
SAVE_PATH = "./my_wheelchair_model"
print(f"[INFO] Saving Production Model to: {SAVE_PATH}...")
model.save_pretrained(SAVE_PATH)
feature_extractor.save_pretrained(SAVE_PATH)

print("[SUCCESS] Training Protocol Complete.")