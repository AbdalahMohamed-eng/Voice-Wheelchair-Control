# =========================================================
# PRODUCTION VOICE-CONTROLLED WHEELCHAIR 
# Identity-first, One-Class SVM security
# =========================================================

import sounddevice as sd
import numpy as np
import tensorflow as tf
import torch
import joblib

from transformers import (
    AutoFeatureExtractor,
    TFWav2Vec2ForSequenceClassification,
    Wav2Vec2FeatureExtractor,
    WavLMForXVector
)

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
COMMAND_MODEL_PATH = "./my_wheelchair_model"
SVM_PATH = "oneclass_security_model_best.pkl"

SR = 16000
DURATION = 2.0
CMD_CONFIDENCE_THRESHOLD = 0.90

BLOCKED_COMMANDS = {"intruder"}  

# ---------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------
print("\n[INFO] Initializing Secure Voice Control System...")

cmd_extractor = AutoFeatureExtractor.from_pretrained(COMMAND_MODEL_PATH)
cmd_model = TFWav2Vec2ForSequenceClassification.from_pretrained(COMMAND_MODEL_PATH)

id_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
    "microsoft/wavlm-base-plus-sv"
)
id_model = WavLMForXVector.from_pretrained(
    "microsoft/wavlm-base-plus-sv"
)

try:
    svm_brain = joblib.load(SVM_PATH)
    print("[SUCCESS] Biometric Security Boundary Loaded.")
except Exception as e:
    print("[FATAL] Could not load security model:", e)
    exit()

# ---------------------------------------------------------
# LIVE AUDIO PROCESSING
# ---------------------------------------------------------
def process_live_input():
    print(f"\n[MIC] LISTENING ({DURATION}s)...")

    audio = sd.rec(
        int(DURATION * SR),
        samplerate=SR,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    audio = audio.flatten()

    # ---------- BIOMETRIC CHECK ----------
    audio_torch = torch.tensor(audio).float()
    inputs_pt = id_extractor(
        audio_torch,
        sampling_rate=SR,
        return_tensors="pt"
    )

    with torch.no_grad():
        embedding = id_model(**inputs_pt).embeddings.squeeze().cpu().numpy()

    svm_pred = svm_brain.predict([embedding])[0]
    svm_margin = svm_brain.decision_function([embedding])[0]

    if svm_pred != 1:
        return {
            "owner": False,
            "margin": svm_margin
        }

    # ---------- COMMAND RECOGNITION ----------
    inputs_tf = cmd_extractor(
        audio,
        sampling_rate=SR,
        return_tensors="tf",
        padding=True
    )

    logits = cmd_model(inputs_tf.input_values).logits
    probs = tf.nn.softmax(logits, axis=-1)

    conf = float(tf.reduce_max(probs).numpy())
    pred_id = int(tf.argmax(probs, axis=-1).numpy()[0])
    command = cmd_model.config.id2label[pred_id]

    return {
        "owner": True,
        "command": command,
        "confidence": conf,
        "margin": svm_margin
    }

# ---------------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------------
if __name__ == "__main__":
    print("[INFO] System is now ONLINE. Awaiting commands...")

    while True:
        try:
            input("\n[USER] Press [ENTER] to Speak...")
            result = process_live_input()
            print("-" * 45)

            # ---------- INTRUDER DETECTED ----------
            if not result["owner"]:
                print("Biometric Status: INTRUDER")
                print(f"[SECURITY] Voice rejected (Margin: {result['margin']:.4f})")
                print("[ACTION] ALL COMMANDS BLOCKED")
                print("-" * 45)
                continue

            # ---------- OWNER VERIFIED ----------
            cmd = result["command"]
            conf = result["confidence"]

            print("Biometric Status: VERIFIED OWNER")
            print(f"Command Detected: {cmd.upper()} (Conf: {conf:.2f})")

            if cmd in BLOCKED_COMMANDS:
                print("[SECURITY] Forbidden command detected.")
                print("[ACTION] BLOCKED")

            elif conf < CMD_CONFIDENCE_THRESHOLD:
                print("[ACTION] IGNORED: Low command confidence.")

            else:
                print(f"[ACTION] EXECUTING: {cmd.upper()}")

        except KeyboardInterrupt:
            print("\n[INFO] Secure shutdown completed.")
            break
