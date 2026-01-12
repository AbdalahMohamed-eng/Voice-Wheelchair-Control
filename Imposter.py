# Data Generation (The Imposter)

import os
import numpy as np
import librosa
import soundfile as sf
from gtts import gTTS

DATASET_PATH = r"C:\Users\hp\voice_data"
COMMANDS = ["go_back", "move_forward", "stop", "turn_left", "turn_right"]
IMPOSTER_LABEL = "intruder"
TARGET_SR = 16000

# Create the directory for the adversarial class if it does not exist.
intruder_path = os.path.join(DATASET_PATH, IMPOSTER_LABEL)
os.makedirs(intruder_path, exist_ok=True)

print(f"Initializing Synthetic Adversarial Data Generation in: {intruder_path}")

count = 0
for cmd in COMMANDS:
    text_to_speak = cmd.replace("_", " ")
    
    for i in range(10):
        # Define naming convention for the dataset
        filename = f"intruder_{cmd}_{i}.wav"
        save_path = os.path.join(intruder_path, filename)
        
        # Alternate between slow and normal speech rates for variety
        is_slow = (i % 2 == 0)
        tts = gTTS(text=text_to_speak, lang='en', slow=is_slow)
        tts.save("temp_tts.mp3")
        
        # Load and resample to the target sampling rate (16kHz)
        y, sr = librosa.load("temp_tts.mp3", sr=TARGET_SR)
        
        # Inject Gaussian noise for robustness
        noise = np.random.normal(0, 0.005, y.shape)
        y_noisy = y + noise
        
        # Save the final processed artifact
        sf.write(save_path, y_noisy, TARGET_SR)
        count += 1
        print(f"   [+] Generated Artifact: {filename}")

if os.path.exists("temp_tts.mp3"):
    os.remove("temp_tts.mp3")

print(f"Generation Complete. Created {count} adversarial samples.")