# Creating the Vector Bank

# Initialize paths and WavLM model.
BANK_PATH = "voice_vector_bank.npy"

print("[INFO] Initializing WavLM Biometric Scanner...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv")

vector_bank = []
print(f"[INFO] Building Biometric Bank from: {DATASET_PATH}")

# Processes every file to build a comprehensive list of feature vectors.
found_files = 0
for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav") and "intruder" not in file:
            file_path = os.path.join(root, file)
            
            try:
                audio, sr = librosa.load(file_path, sr=16000)
                inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                    embedding = outputs.embeddings.squeeze().cpu().numpy()
    
                vector_bank.append(embedding)
                found_files += 1
                print(f"   [+] Signature added for: {file}")
                
            except Exception as e:
                print(f"     [ERROR] Processing {file}: {e}")

# Save the array of vectors.
if len(vector_bank) == 0:
    print("\n[FATAL] No audio files detected.")
    print(f"       Please ensure '{DATASET_PATH}' exists and is populated.")
else:
    np.save(BANK_PATH, np.array(vector_bank))
    print(f"[SUCCESS] Biometric Bank generated at '{BANK_PATH}'")
    print(f"          Total Unique Signatures: {len(vector_bank)}")