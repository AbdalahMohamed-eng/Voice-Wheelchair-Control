# Voiceprint -Wheelchair-Control 

Voice Control System for Tetraplegics

## 📖 Overview

The **Voice-Controlled Wheelchair** is an advanced assistive mobility system that allows a user to control a wheelchair entirely through **voice commands**, with **biometric verification** to ensure safety and prevent unauthorized use. Unlike standard voice assistants that respond to *anyone*, this system employs a **Zero-Trust Architecture**. It verifies the speaker's identity via biometric embeddings before processing any movement commands, ensuring that the wheelchair only obeys authorized users.

The system utilizes state-of-the-art transformer models:

1. **Command Recognition:** Fine-tuned **Wav2Vec 2.0** to understand navigation commands.
2. **Speaker Verification:** Microsoft **WavLM** combined with a **One-Class SVM** to detect and reject unauthorized voices.

---

## 🧠 System Architecture

* **Voice Command Recognition**

  * Uses a fine-tuned **Wav2Vec2 Transformer** to classify wheelchair commands:

    * `move_forward`
    * `go_back`
    * `turn_left`
    * `turn_right`
    * `stop`
  * Includes **unknown/adversarial audio detection**.
  * Filters out background noise and non-command speech.

* **Speaker Verification (Biometric Security)**

  * Extracts 512-dimensional X-Vectors using **Microsoft WavLM embeddings** to uniquely identify the authorized user.
  * Integrates a **strong One-Class/Binary SVM model** (RBF Kernel) to define a strict decision boundary for the owner's voice, instantly rejecting imposters.

* **Real-Time Secure Control**

  * Continuous microphone input
  * Low-latency processing for **instant wheelchair response**
  * Safety thresholds for both **command confidence** and **voice verification**

* **Synthetic Imposter Generation**

  * Pitch-shifting and time-stretching applied to the owner’s voice to create hard negative samples for training
  * Improves detection of disguised or adversarial commands

* **Fully Modular Architecture**

  * Command recognition and biometric verification are **separated but fused** for decision-making
  * Security logic allows **blocking unauthorized commands** safely

---

## Security & Safety

* Commands are executed **only if**:

  1. Confidence of command ≥ `CMD_CONFIDENCE_THRESHOLD` (e.g., 0.9)
  2. Biometric verification probability ≥ `IDENTITY_THRESHOLD` (e.g., 0.85)
* Adversarial or unclear commands are **blocked** automatically
* Logs of blocked attempts and safety margins are maintained for audit

---

## 📊 Performance Metrics

* **Owner detection:** 100% (5/5 successful verifications in testing).
* **Intruder rejection:** 100% (5/5) rejection rate against unauthorized speakers.
* **Biometric Engine:** Uses **WavLM (Microsoft)**, a model pre-trained on 94k hours of speech, enabling high-fidelity speaker verification even with short audio clips.
* **Anomaly Detection:** The One-Class SVM utilizes Grid Search to optimize `nu` and `gamma` parameters, achieving an Owner Acceptance Rate of **>99%** in testing.
* **Average latency:** Optimized for real-time inference using tensor batching by < 1 seconds for combined command + verification
* Works robustly with:

  * Different speaking speeds
  * Background noise
  * Adversarial voice attempts


---

## 🚀 Installation & Setup

* Python 3.10+
* Libraries:

  ```bash
  pip install numpy librosa soundfile sounddevice transformers torch tensorflow scikit-learn joblib gTTS
  ```
* A **microphone** for real-time input
* Pre-recorded voice dataset of the owner (recommended 50–100 samples, 10-20 per command)

---

## 📂 Project Structure

The repository is modularized for training, security enrollment, and production deployment:

```bash
├── Testing.py                 # 🚀 MAIN: Production script (Live Mic + Biometric Security)
├── Model.py                   # 🧠 Training script for Wav2Vec 2.0 (Command Recognition)
├── One-Class SVM.py           # 🔐 Training script for Biometric Security Boundary
├── Vector Bank.py             # 🧬 Extracts and saves owner's voice embeddings
├── Imposter.py                # 🤖 Generates synthetic adversarial data (The "Intruder" class)
├── Model_Test.py              # 🧪 Test script for command recognition only (No security layer)
├── Voice Print.py             # 📄 Utility to generate a single mean voice fingerprint
└── my_wheelchair_model/       # Saved Wav2Vec2 model artifacts

```

---

## 🛠️ Tech Stack

* **Language:** Python 3.9+
* **Deep Learning:** TensorFlow (Keras), PyTorch
* **Transformers:** Hugging Face (`Wav2Vec2`, `WavLM`)
* **Machine Learning:** Scikit-Learn (One-Class SVM for Anomaly Detection)
* **Audio Processing:** Librosa, SoundDevice, SoundFile

---

## Future Improvements

* **GUI Dashboard** to visualize commands & verification in real-time
* **Continuous listening mode** with wake word
* Integration with **Raspberry Pi** GPIO for motor control.

---

## 📚 References:

* [Wav2Vec 2.0: Self-Supervised Learning for Speech Recognition](https://arxiv.org/abs/2006.11477)
* [Microsoft WavLM: Self-Supervised Speech Pretraining](https://arxiv.org/abs/2110.13900)
* [Librosa: Python Audio Analysis](https://librosa.org/)
* [Scikit-Learn SVM](https://scikit-learn.org/stable/modules/svm.html)

---

## License

Developed by **Abdalah Saad** 
Licensed under MIT License – feel free to use, modify, and distribute

---