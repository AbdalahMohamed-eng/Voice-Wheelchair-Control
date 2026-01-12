# Testing Command Recognition (Live)

# Import sounddevice for microphone access and load the saved model.
import sounddevice as sd
import time

MODEL_PATH = "./my_wheelchair_model"
COMMANDS = ["go_back", "move_forward", "stop", "turn_left", "turn_right", "intruder"]
id2label = {i: label for i, label in enumerate(COMMANDS)}

SR = 16000
DURATION = 2.0
SECURITY_THRESHOLD = 0.80

print("[INFO] Booting Neural Engine...")
feature_extractor = AutoFeatureExtractor.from_pretrained(MODEL_PATH)
model = TFWav2Vec2ForSequenceClassification.from_pretrained(MODEL_PATH)
print("[INFO] System Online.")

# Records audio from the microphone, preprocesses it, and passes it through the model.
# Returns the predicted class label and the confidence score.
def record_and_predict():
    print(f"\n[MIC] LISTENING ({DURATION}s)...")
    
    audio = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype='float32')
    sd.wait()
    audio = audio.flatten()
    
    inputs = feature_extractor(audio, sampling_rate=SR, return_tensors="tf", padding=True)
    logits = model(inputs.input_values).logits
    probs = tf.nn.softmax(logits, axis=-1)
    
    confidence = np.max(probs)
    pred_id = np.argmax(probs)
    command = id2label[pred_id]
    
    return command, confidence

# Runs an infinite loop waiting for user input to trigger recording.
# Applies logic to block "intruder" commands or low-confidence inputs.
if __name__ == "__main__":
    print("VOICE CONTROLLED WHEELCHAIR SYSTEM")
    print("="*40)
    
    while True:
        try:
            input("\n[USER] Press [ENTER] to Issue Command...")
            
            cmd, conf = record_and_predict()
            
            print("-" * 30)
            print(f"Detected Command: [{cmd.upper()}]")
            print(f"Confidence Level: [{conf*100:.2f}%]")
            
            # --- LOGIC ---
            if cmd == "intruder":
                print("[SECURITY] ACCESS DENIED: Adversarial Voice Pattern Detected.")
            elif conf < SECURITY_THRESHOLD:
                print("[WARNING] IGNORED: Confidence below safety threshold (Unclear Speech).")
            else:
                print(f"[ACTION] EXECUTING: {cmd.upper()} ")
                
            
        except KeyboardInterrupt:
            print("\n[INFO] System Shutdown Initiated...")
            break