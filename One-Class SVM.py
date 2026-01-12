# One-Class SVM Training (Anomaly Detection)

# ============================
# One-Class SVM with Grid Search
# ============================

import joblib
from sklearn.svm import OneClassSVM
from sklearn.model_selection import ParameterGrid

# ============================
# PATHS
# ============================

MODEL_SAVE_PATH = "oneclass_security_model_best.pkl"

# ============================
# LOAD WavLM
# ============================

print("[INFO] Loading WavLM Feature Extractor and Model...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
    "microsoft/wavlm-base-plus-sv"
)
model = WavLMForXVector.from_pretrained(
    "microsoft/wavlm-base-plus-sv"
)
model.eval()

# ============================
# FEATURE EXTRACTION
# ============================

X_owner = []

print(f"[INFO] Extracting biometric features from: {DATASET_PATH}")

for root, dirs, files in os.walk(DATASET_PATH):
    for file in files:
        if file.endswith(".wav") and "intruder" not in file:
            path = os.path.join(root, file)
            try:
                audio, _ = librosa.load(path, sr=16000)

                inputs = feature_extractor(
                    audio,
                    sampling_rate=16000,
                    return_tensors="pt"
                )

                with torch.no_grad():
                    emb = model(**inputs).embeddings.squeeze().cpu().numpy()

                X_owner.append(emb)

            except Exception as e:
                print(f"[WARN] Skipping {file}: {e}")

X_owner = np.array(X_owner)
print(f"[INFO] Collected {len(X_owner)} owner samples.")

if len(X_owner) < 50:
    print("[WARNING] 50–100 samples are recommended for stable One-Class SVM.")

# ============================
# CUSTOM SCORING FUNCTION
# ============================

def one_class_score(model, X):
    """
    Score based on how many owner samples are accepted.
    +1 = accepted
    -1 = rejected
    """
    preds = model.predict(X)
    acceptance_rate = np.mean(preds == 1)
    return acceptance_rate


# ============================
# HYPERPARAMETER GRID
# ============================

param_grid = {
    "kernel": ["rbf"],
    "nu": [0.01, 0.03, 0.05, 0.1],
    "gamma": ["scale", 0.001, 0.01, 0.1]
}

grid = list(ParameterGrid(param_grid))

print(f"[INFO] Running Grid Search over {len(grid)} configurations...")

best_score = -1
best_model = None
best_params = None

# ============================
# GRID SEARCH LOOP
# ============================

for params in grid:
    svm = OneClassSVM(**params)
    svm.fit(X_owner)

    score = one_class_score(svm, X_owner)

    print(
        f"[GRID] Params: {params} | "
        f"Owner Acceptance Rate: {score:.4f}"
    )

    if score > best_score:
        best_score = score
        best_model = svm
        best_params = params

# ============================
# SAVE BEST MODEL
# ============================

joblib.dump(best_model, MODEL_SAVE_PATH)

print("\n[SUCCESS] Best One-Class SVM Model Selected!")
print(f"Best Parameters: {best_params}")
print(f"Owner Acceptance Rate: {best_score:.4f}")
print(f"Model Saved To: {MODEL_SAVE_PATH}")