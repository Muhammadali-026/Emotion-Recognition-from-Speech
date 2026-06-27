# 🎙️ Emotion Recognition from Speech

> **CodeAlpha Machine Learning Internship — Task 2**
> Developer: **Muhammad Ali** | Platform: **Google Colab** (GPU recommended)

A deep learning app that detects human emotions from speech audio using **MFCC features** and a **4-Block CNN**. Trained on the RAVDESS dataset across 8 emotions and deployed via a **Gradio** web interface with live audio upload and real-time prediction.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Demo](#demo)
- [Dataset](#dataset)
- [8 Emotion Classes](#8-emotion-classes)
- [Feature Extraction — MFCCs](#feature-extraction--mfccs)
- [CNN Architecture](#cnn-architecture)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Training Strategy](#training-strategy)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Results](#results)
- [UI Tabs](#ui-tabs)
- [Acknowledgements](#acknowledgements)

---

## 📖 Overview

This project records or takes an uploaded speech audio file, extracts **MFCC (Mel-Frequency Cepstral Coefficient)** features, and feeds them into a custom 4-Block CNN to classify the speaker's emotion into one of 8 categories. The trained model is deployed in an interactive **Gradio** app with tabs for live prediction, model performance charts, audio visualizations, and a step-by-step explainer.

---

## 🎥 Demo

> Run the notebook in Google Colab — a public shareable Gradio link is generated automatically via `app.launch(share=True)`.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

> **Tip:** Go to `Runtime → Change Runtime Type → T4 GPU` before running for best performance.

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Name | RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) |
| Source | [Zenodo.org](https://zenodo.org/record/1188976) · [Kaggle Mirror](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) |
| Actors | 24 professional actors (12 male, 12 female) |
| Audio files | ~1,440 `.wav` files |
| Download size | ~440 MB |
| Format | WAV, 22,050 Hz, 3-second clips |
| Split | 80% train · 10% validation · 10% test (stratified) |

**RAVDESS filename convention:**
```
03-01-06-01-02-01-12.wav
│  │  │  │  │  │  └── Actor number (01–24)
│  │  │  │  │  └───── Repetition (01–02)
│  │  │  │  └──────── Statement (01–02)
│  │  │  └─────────── Intensity (01=normal, 02=strong)
│  │  └────────────── Emotion code (01–08)  ← extracted here
│  └───────────────── Vocal channel (01=speech)
└──────────────────── Modality (03=audio-only)
```

---

## 😊 8 Emotion Classes

| Code | Emotion | Voice Pattern |
|------|---------|---------------|
| 01 | 😐 Neutral | Normal speech patterns |
| 02 | 😌 Calm | Slow, steady, consistent energy |
| 03 | 😊 Happy | Fast, energetic, rising pitch |
| 04 | 😢 Sad | Slow, low energy, falling pitch |
| 05 | 😠 Angry | Loud, fast, high energy bursts |
| 06 | 😨 Fearful | Trembling, irregular patterns |
| 07 | 🤢 Disgust | Low, pulled-back vocal quality |
| 08 | 😲 Surprised | Sudden pitch changes, short bursts |

---

## 🔊 Feature Extraction — MFCCs

**Why MFCCs?**
Human ears don't perceive frequencies linearly — the Mel scale mimics how we actually hear. MFCCs compress the full audio spectrum into just **40 numbers per time frame**, capturing the "texture" and energy patterns of speech rather than raw pitch.

**Extraction pipeline per audio file:**

```
Audio file (.wav)
    ↓
librosa.load(sr=22050, duration=3 sec)
    ↓  66,150 raw samples
Trim or zero-pad to exactly 3 seconds
    ↓
librosa.feature.mfcc(n_mfcc=40, hop_length=512)
    ↓  shape: (40, T)
Normalize per coefficient (zero-mean, unit-std)
    ↓
Pad / truncate to MAX_LEN=130 time steps
    ↓
Output: (40, 130) — treated as a grayscale image by the CNN
```

**Audio constants:**

| Constant | Value | Meaning |
|----------|-------|---------|
| `SAMPLE_RATE` | 22,050 Hz | Standard audio rate |
| `DURATION` | 3 seconds | Clips trimmed/padded to this |
| `N_MFCC` | 40 | MFCC coefficient bands |
| `MAX_LEN` | 130 | Fixed time-steps for CNN input |
| `HOP_LENGTH` | 512 | Frames between STFT windows |

---

## 🧠 CNN Architecture

A custom **4-Block CNN** named `EmotionCNN`, treating the MFCC spectrogram `(40, 130, 1)` as a grayscale image:

```
Input: (40, 130, 1)
│
├── Block 1 — Low-level audio feature detection
│   Conv2D(32, 3×3) → ReLU → BatchNorm
│   Conv2D(32, 3×3) → ReLU → BatchNorm
│   MaxPooling2D(2×2)
│   Dropout(0.20)
│
├── Block 2 — Mid-level pattern learning
│   Conv2D(64, 3×3) → ReLU → BatchNorm
│   Conv2D(64, 3×3) → ReLU → BatchNorm
│   MaxPooling2D(2×2)
│   Dropout(0.25)
│
├── Block 3 — High-level emotion features
│   Conv2D(128, 3×3) → ReLU → BatchNorm
│   Conv2D(128, 3×3) → ReLU → BatchNorm
│   MaxPooling2D(2×2)
│   Dropout(0.30)
│
├── Block 4 — Abstract emotion representation
│   Conv2D(256, 3×3) → ReLU → BatchNorm
│   GlobalAveragePooling2D()   ← replaces Flatten
│   Dropout(0.35)
│
└── Classification Head
    Dense(256, relu) → BatchNorm → Dropout(0.40)
    Dense(128, relu) → Dropout(0.30)
    Dense(8, softmax)           ← one probability per emotion
```

**Compiler settings:**

| Setting | Value |
|---------|-------|
| Optimizer | Adam (`lr=0.0005`) |
| Loss | Categorical Crossentropy |
| Metric | Accuracy |

---

## 🔧 Preprocessing Pipeline

**Steps applied to every audio file:**

| Step | Operation | Detail |
|------|-----------|--------|
| Load | `librosa.load` | 22,050 Hz, mono |
| Fix length | Trim / zero-pad | Exactly 3 seconds = 66,150 samples |
| MFCC | `librosa.feature.mfcc` | 40 coefficients, hop=512 |
| Normalize | Per-coefficient z-score | Zero-mean, unit-std per MFCC band |
| Fix width | Pad / truncate | Fixed to 130 time steps |
| Channel | Add axis | `(40,130)` → `(40,130,1)` for Conv2D |
| One-hot | Label encode | `Sad` (index 3) → `[0,0,0,1,0,0,0,0]` |

---

## 🏋️ Training Strategy

Three smart callbacks used during training:

| Callback | Setting | Purpose |
|----------|---------|---------|
| `EarlyStopping` | patience=12 | Stops if `val_accuracy` stalls; restores best weights |
| `ModelCheckpoint` | monitor=`val_accuracy` | Saves best model to `/tmp/emotion_cnn_best.keras` |
| `ReduceLROnPlateau` | factor=0.5, patience=6 | Halves LR when stuck; min `1e-6` |

**Training config:**

| Setting | Value |
|---------|-------|
| Max epochs | 80 (EarlyStopping halts earlier) |
| Batch size | 32 |
| Validation split | 10% of total data |
| Training time (CPU) | ~20–35 minutes |
| Training time (T4 GPU) | ~5–10 minutes |

---

## 📁 Project Structure

```
CodeAlpha_EmotionRecognition/
│
├── Task2_Emotion_Recognition.py       # Main Colab script (15 cells)
├── README.md
│
└── /tmp/  (auto-generated during runtime)
    ├── ravdess.zip                    # Downloaded RAVDESS archive (~440 MB)
    ├── ravdess/                       # Extracted audio files (~1,440 .wav)
    ├── emotion_cnn_best.keras         # Saved best model weights
    ├── audio_visualization.png        # Waveform + Spectrogram + MFCC for 4 emotions
    ├── training_curves.png            # Accuracy & loss vs epoch charts
    ├── confusion_matrix.png           # 8×8 confusion matrix on test set
    └── sample_predictions.png        # Grid of predictions (green=correct, red=wrong)
```

---

## 🚀 Installation & Usage

### Run on Google Colab (Recommended)

1. Open the notebook in Google Colab.
2. First: `Runtime → Change Runtime Type → T4 GPU`
3. Run all cells in order (`Runtime → Run All`).
4. Cell 3 downloads RAVDESS (~440 MB, 3–5 min).
5. Cell 6 extracts MFCC features (~3–8 min).
6. Cell 10 trains the model (~5–10 min on GPU).
7. A public Gradio link appears at Cell 15 — click it.

### Run Locally

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/CodeAlpha_EmotionRecognition.git
cd CodeAlpha_EmotionRecognition

# Install dependencies
pip install tensorflow librosa soundfile scikit-learn matplotlib seaborn gradio pandas

# Run the script
python Task2_Emotion_Recognition.py
```

Then open `http://localhost:7860` in your browser.

---

## 📈 Results

| Metric | Value |
|--------|-------|
| Expected test accuracy | **60–75%** |
| Easiest emotions | Neutral · Calm · Happy (most acoustically distinct) |
| Hardest pair | Fearful vs Surprised (similar MFCC patterns) |

> **Note:** 8-class emotion classification from speech is a hard problem even for humans. 60–75% accuracy on RAVDESS is a strong result for a CNN-only approach.

**Prediction example:**
```python
proba = model.predict(mfcc_input)
# → [0.02, 0.05, 0.85, 0.01, 0.03, 0.01, 0.02, 0.01]
#    Neu   Calm  Happy Sad   Ang   Fear  Disg  Surp
#                ↑ 85% — model predicts "Happy"
```

---

## 🖥️ UI Tabs

The Gradio app has **4 tabs**:

| Tab | What it shows |
|-----|---------------|
| 🎙️ **Detect Emotion** | Upload or record `.wav / .mp3 / .flac` → emotion label + confidence per class + MFCC visualization |
| 📊 **Model Performance** | Training curves + confusion matrix + sample prediction grid |
| 🔊 **Audio Analysis** | Waveform, Mel Spectrogram, and MFCC side-by-side for 4 emotions |
| ⚙️ **How It Works** | Full step-by-step pipeline explanation with code snippets |

> **Tips for best prediction results:** Use clear speech (not singing), keep clips 2–5 seconds, and minimize background noise.

---

## 🙌 Acknowledgements

- [CodeAlpha](https://www.codealpha.tech) — Internship program
- [RAVDESS Dataset](https://zenodo.org/record/1188976) — Livingstone & Russo, 2018
- [librosa](https://librosa.org) · [TensorFlow / Keras](https://www.tensorflow.org) · [Gradio](https://gradio.app)

---

## 📬 Contact — CodeAlpha

- 🌐 Website: [www.codealpha.tech](https://www.codealpha.tech)
- 📧 Email: services@codealpha.tech
- 💬 WhatsApp: +91 9336576683
