# Generating Voice Fingerprint (Single Embedding)

# Load Microsoft's WavLM model for Speaker Verification (Biometrics).

import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

SAVE_PATH = "my_voiceprint.npy"

print("[INFO] Loading Microsoft WavLM (Biometric Engine)...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")

embeddings = []
print("[INFO] Scanning voice database...")

# Iterates through .wav files, extracting 512-dimensional vectors for each.
# Skips any files labeled as "intruder".
for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        
        if file.endswith(".wav") and "intruder" not in file:
            file_path = os.path.join(root, file)
            
            try:
                audio, sr = librosa.load(file_path, sr=16000)
                inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt")

                with torch.no_grad():
                    outputs = model(**inputs)
                    emb = outputs.embeddings

                embeddings.append(emb.squeeze().cpu().numpy())
                
            except Exception as e:
                print(f"[WARN] Failed to process {file}: {e}")

# Calculates the mean (average) vector of all embeddings to create a master fingerprint.
# Saves the result as a .npy file.
if len(embeddings) == 0:
    print("[ERROR] No valid .wav files found.")
else:
    master_embedding = np.mean(embeddings, axis=0)
    
    np.save(SAVE_PATH, master_embedding)
    print(f"[SUCCESS] Biometric Fingerprint encoded to: {SAVE_PATH}")