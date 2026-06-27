# ================================================================
#   CodeAlpha Machine Learning Internship
#   TASK 2 — Emotion Recognition from Speech
#   Developer  : Muhammad Ali
#   Dataset    : RAVDESS (Ryerson Audio-Visual Database)
#   Model      : CNN on MFCC Spectrograms
#   Platform   : Google Colab  (GPU recommended)
#   Libraries  : librosa · TensorFlow · Scikit-learn · Gradio
#
#   What this project does:
#   Records or uploads a speech audio file → extracts sound
#   features (MFCCs) → deep learning model identifies the
#   human emotion: Neutral, Calm, Happy, Sad, Angry,
#   Fearful, Disgust, or Surprised.
# ================================================================
#
#   RUN ORDER — follow exactly, top to bottom:
#   Cell 1  → pip install
#   Cell 2  → imports + configuration
#   Cell 3  → download RAVDESS dataset (~440 MB)
#   Cell 4  → parse filenames → extract emotion labels
#   Cell 5  → visualize raw audio + spectrogram
#   Cell 6  → extract MFCC features from all audio files
#   Cell 7  → prepare dataset (normalize + reshape)
#   Cell 8  → split train / test
#   Cell 9  → build CNN model
#   Cell 10 → train model  (~10–20 min on CPU)
#   Cell 11 → plot training curves
#   Cell 12 → evaluate model + confusion matrix
#   Cell 13 → visualize sample predictions
#   Cell 14 → build Gradio UI (4 tabs)
#   Cell 15 → launch → get public URL
# ================================================================


# ────────────────────────────────────────────────────────────────
# CELL 1 — Install Libraries
#
# ⚠️  TensorFlow and Gradio are already in Colab.
#     Only install the audio processing libraries.
# ────────────────────────────────────────────────────────────────

# !pip install -q librosa soundfile


# ────────────────────────────────────────────────────────────────
# CELL 2 — Imports + Configuration
# ────────────────────────────────────────────────────────────────

import os
import glob
import time
import zipfile
import warnings
import urllib.request

import numpy             as np
import pandas            as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn           as sns

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── Audio processing ──────────────────────────────────────────
import librosa
import librosa.display
import soundfile as sf

# ── TensorFlow / Keras ────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense,
    Dropout, BatchNormalization, Activation,
    GlobalAveragePooling2D
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
)
from tensorflow.keras.utils import to_categorical

# ── Scikit-learn ──────────────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.metrics         import (
    accuracy_score, classification_report,
    confusion_matrix
)

# ── Gradio ────────────────────────────────────────────────────
import gradio as gr

# ── Reproducibility ───────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ── Audio constants ───────────────────────────────────────────
SAMPLE_RATE   = 22050    # standard audio sample rate
DURATION      = 3        # seconds per clip (trim/pad to this)
N_MFCC        = 40       # number of MFCC coefficients
MAX_LEN       = 130      # fixed time-steps for CNN input
HOP_LENGTH    = 512      # frames between STFT windows

# ── Dataset paths ─────────────────────────────────────────────
DATASET_URL   = ("https://zenodo.org/record/1188976/files/"
                 "Audio_Speech_Actors_01-24.zip")
ZIP_PATH      = '/tmp/ravdess.zip'
DATASET_DIR   = '/tmp/ravdess'
MODEL_PATH    = '/tmp/emotion_cnn_best.keras'

# ── Emotion mapping (RAVDESS codes → names) ───────────────────
EMOTION_MAP = {
    '01': 'Neutral',
    '02': 'Calm',
    '03': 'Happy',
    '04': 'Sad',
    '05': 'Angry',
    '06': 'Fearful',
    '07': 'Disgust',
    '08': 'Surprised',
}
EMOTION_NAMES = list(EMOTION_MAP.values())   # 8 classes
NUM_CLASSES   = len(EMOTION_NAMES)

# ── Color palette ─────────────────────────────────────────────
EMOTION_COLORS = [
    '#94A3B8',  # Neutral   - slate
    '#0EA5E9',  # Calm      - sky
    '#10B981',  # Happy     - emerald
    '#6366F1',  # Sad       - indigo
    '#EF4444',  # Angry     - red
    '#8B5CF6',  # Fearful   - purple
    '#F97316',  # Disgust   - orange
    '#F59E0B',  # Surprised - amber
]

# Verify GPU
gpus = tf.config.list_physical_devices('GPU')
print("=" * 55)
print("  CodeAlpha — Task 2: Emotion Recognition from Speech")
print("=" * 55)
print(f"  TensorFlow : {tf.__version__}")
print(f"  librosa    : {librosa.__version__}")
print(f"  Gradio     : {gr.__version__}")
print(f"  GPU        : {len(gpus)} device — "
      + ("T4 detected ✅" if gpus
         else "No GPU ⚠️  (CPU works but slower ~20 min)"))
print(f"\n  Emotions   : {EMOTION_NAMES}")
print("=" * 55)


# ────────────────────────────────────────────────────────────────
# CELL 3 — Download RAVDESS Dataset
#
# RAVDESS = Ryerson Audio-Visual Database of Emotional Speech & Song
#
# What's inside:
#   • 24 professional actors (12 male, 12 female)
#   • 8 emotions recorded per actor
#   • ~1,440 audio files total (.wav format)
#   • Each file name encodes the emotion in position 3:
#     03-01-06-01-02-01-12.wav
#              ↑
#     Emotion code (01=Neutral ... 08=Surprised)
#
# Download size: ~440 MB — takes 3–5 minutes in Colab
# ────────────────────────────────────────────────────────────────

def download_ravdess():
    """
    Downloads and extracts the RAVDESS dataset.
    Returns True on success, False if download fails.
    """
    # Check if already downloaded
    existing = glob.glob(
        os.path.join(DATASET_DIR, '**', '*.wav'),
        recursive=True
    )
    if len(existing) > 100:
        print(f"  ✅  Dataset already available: {len(existing)} files")
        return True

    os.makedirs(DATASET_DIR, exist_ok=True)

    print("📥  Downloading RAVDESS dataset...")
    print("    Size: ~440 MB | Takes 3–5 minutes in Colab")
    print(f"    URL: {DATASET_URL}\n")

    try:
        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            pct        = min(100, downloaded * 100 / total_size)
            if block_num % 200 == 0:
                print(f"    Progress: {pct:.0f}% "
                      f"({downloaded//1024//1024} MB / "
                      f"{total_size//1024//1024} MB)")

        urllib.request.urlretrieve(DATASET_URL, ZIP_PATH, progress_hook)
        print(f"\n  ✅  Download complete!")

        print("  📦  Extracting ZIP file...")
        with zipfile.ZipFile(ZIP_PATH, 'r') as z:
            z.extractall(DATASET_DIR)
        print("  ✅  Extraction complete!")

        files = glob.glob(
            os.path.join(DATASET_DIR, '**', '*.wav'),
            recursive=True
        )
        print(f"  ✅  Found {len(files)} audio files")
        return True

    except Exception as e:
        print(f"  ❌  Download failed: {e}")
        print("\n  💡  MANUAL DOWNLOAD OPTION:")
        print("  1. Go to: https://www.kaggle.com/datasets/"
              "uwrfkaggler/ravdess-emotional-speech-audio")
        print("  2. Download → upload to Colab Files panel")
        print("  3. Extract to /tmp/ravdess/")
        return False


download_ok = download_ravdess()


# ────────────────────────────────────────────────────────────────
# CELL 4 — Parse Filenames → Extract Labels
#
# RAVDESS file naming convention:
#   03-01-06-01-02-01-12.wav
#   │  │  │  │  │  │  └─ Actor number (01–24)
#   │  │  │  │  │  └──── Repetition (01–02)
#   │  │  │  │  └─────── Statement (01–02)
#   │  │  │  └────────── Emotional intensity (01=normal, 02=strong)
#   │  │  └───────────── Emotion (01–08)  ← WE NEED THIS
#   │  └──────────────── Vocal channel (01=speech)
#   └─────────────────── Modality (01=AV, 02=video, 03=audio)
# ────────────────────────────────────────────────────────────────

def parse_dataset():
    """
    Walks through all .wav files and extracts:
      - file_path  : full path to audio file
      - emotion    : string emotion name (e.g. 'Happy')
      - actor      : actor number (1–24)
      - gender     : 'Male' or 'Female' (odd=male, even=female)
    Returns a DataFrame.
    """
    audio_files = glob.glob(
        os.path.join(DATASET_DIR, '**', '*.wav'),
        recursive=True
    )

    if not audio_files:
        raise FileNotFoundError(
            "No .wav files found in DATASET_DIR. "
            "Please ensure RAVDESS is downloaded correctly."
        )

    records = []
    for path in audio_files:
        fname  = os.path.basename(path)
        parts  = fname.replace('.wav', '').split('-')

        if len(parts) < 7:
            continue   # skip unexpected files

        emotion_code = parts[2]
        actor_num    = int(parts[6])
        emotion_name = EMOTION_MAP.get(emotion_code, 'Unknown')

        if emotion_name == 'Unknown':
            continue

        records.append({
            'file_path' : path,
            'emotion'   : emotion_name,
            'actor'     : actor_num,
            'gender'    : 'Male' if actor_num % 2 == 1 else 'Female',
            'intensity' : int(parts[3]),
        })

    df = pd.DataFrame(records)

    print(f"\n✅  Dataset parsed: {len(df)} audio files")
    print(f"\n📊  Emotion distribution:")
    for emotion in EMOTION_NAMES:
        count = (df['emotion'] == emotion).sum()
        bar   = '█' * (count // 10)
        print(f"   {emotion:<12}: {count:4d}  {bar}")

    print(f"\n📊  Gender split:")
    print(df['gender'].value_counts().to_string())

    return df


df_dataset = parse_dataset()


# ────────────────────────────────────────────────────────────────
# CELL 5 — Visualize Raw Audio + Spectrogram
#
# Before extracting features, let's actually HEAR the data.
# We visualize 4 different emotions side by side showing:
#   Row 1: Waveform     — amplitude over time
#   Row 2: Spectrogram  — frequency over time (colour = energy)
#   Row 3: MFCC         — compact frequency representation
# ────────────────────────────────────────────────────────────────

def visualize_audio_samples():
    """
    Plots waveform + spectrogram + MFCC for 4 different emotions.
    """
    emotions_to_show = ['Happy', 'Sad', 'Angry', 'Neutral']
    n_cols           = 4

    fig, axes = plt.subplots(3, n_cols, figsize=(20, 10))
    fig.suptitle(
        'Audio Visualization — Waveform · Spectrogram · MFCC',
        fontsize=15, fontweight='bold', y=1.01
    )

    row_labels = ['Waveform', 'Spectrogram', 'MFCC (40 coefficients)']
    for ax_row, label in zip(axes, row_labels):
        ax_row[0].set_ylabel(label, fontsize=11, fontweight='bold')

    for col, emotion in enumerate(emotions_to_show):
        sample_path = df_dataset[
            df_dataset['emotion'] == emotion
        ]['file_path'].iloc[0]

        # Load audio
        audio, sr = librosa.load(
            sample_path, sr=SAMPLE_RATE, duration=DURATION
        )

        # ── Row 1: Waveform ───────────────────────────────────
        ax = axes[0, col]
        librosa.display.waveshow(audio, sr=sr, ax=ax,
                                  color=EMOTION_COLORS[
                                      EMOTION_NAMES.index(emotion)
                                  ])
        ax.set_title(emotion, fontsize=13, fontweight='bold')
        ax.set_xlabel('Time (s)')
        ax.spines[['top', 'right']].set_visible(False)

        # ── Row 2: Mel Spectrogram ────────────────────────────
        ax = axes[1, col]
        mel_spec = librosa.feature.melspectrogram(
            y=audio, sr=sr, n_mels=128, hop_length=HOP_LENGTH
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        img = librosa.display.specshow(
            mel_db, sr=sr, hop_length=HOP_LENGTH,
            x_axis='time', y_axis='mel', ax=ax,
            cmap='magma'
        )
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('')
        plt.colorbar(img, ax=ax, format='%+2.0f dB')

        # ── Row 3: MFCC ───────────────────────────────────────
        ax = axes[2, col]
        mfcc = librosa.feature.mfcc(
            y=audio, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH
        )
        img2 = librosa.display.specshow(
            mfcc, sr=sr, hop_length=HOP_LENGTH,
            x_axis='time', ax=ax, cmap='coolwarm'
        )
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('')
        plt.colorbar(img2, ax=ax)

    plt.tight_layout()
    plt.savefig('/tmp/audio_visualization.png', dpi=110,
                bbox_inches='tight', facecolor='white')
    plt.show()
    print("✅  Audio visualization saved → /tmp/audio_visualization.png")


visualize_audio_samples()


# ────────────────────────────────────────────────────────────────
# CELL 6 — Extract MFCC Features from All Audio Files
#
# MFCC = Mel-Frequency Cepstral Coefficients
#
# What are MFCCs?
#   Our ears don't hear frequencies linearly.
#   The Mel scale mimics human hearing perception.
#   MFCCs compress the audio's frequency content into
#   just 40 numbers per time frame — capturing the
#   "texture" of the sound, not just its pitch.
#
# Why MFCCs for emotion?
#   Happy voices have rapid, energetic MFCC patterns.
#   Sad voices have slow, compressed patterns.
#   Angry voices have high-energy, erratic patterns.
#   Each emotion leaves a unique MFCC "fingerprint."
#
# Output per audio file: shape = (N_MFCC=40, MAX_LEN=130)
# This is what the CNN will learn from.
# ────────────────────────────────────────────────────────────────

def extract_mfcc(file_path):
    """
    Loads one audio file and returns its MFCC spectrogram.

    Steps:
      1. Load audio at 22050 Hz, trim/pad to DURATION seconds
      2. Compute 40 MFCC coefficients for each time frame
      3. Pad with zeros or truncate to MAX_LEN time steps
      4. Return 2D array of shape (N_MFCC, MAX_LEN)

    Args:
        file_path : path to .wav file

    Returns:
        mfcc_padded : numpy array (40, 130)
    """
    # Load audio → fixed length
    audio, sr = librosa.load(
        file_path,
        sr       = SAMPLE_RATE,
        duration = DURATION
    )

    # Ensure exactly DURATION seconds
    target_length = SAMPLE_RATE * DURATION
    if len(audio) < target_length:
        # Pad with zeros at the end
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    # Compute MFCC features
    mfcc = librosa.feature.mfcc(
        y          = audio,
        sr         = sr,
        n_mfcc     = N_MFCC,
        hop_length = HOP_LENGTH
    )
    # mfcc shape: (40, T)  where T depends on audio length

    # Normalize each coefficient (helps training stability)
    mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / \
           (mfcc.std(axis=1, keepdims=True) + 1e-6)

    # Pad or truncate to MAX_LEN time steps
    if mfcc.shape[1] < MAX_LEN:
        pad_amount = MAX_LEN - mfcc.shape[1]
        mfcc       = np.pad(mfcc, ((0, 0), (0, pad_amount)))
    else:
        mfcc = mfcc[:, :MAX_LEN]

    return mfcc   # shape: (40, 130)


def extract_all_features(df, show_progress=True):
    """
    Extracts MFCC features from every audio file in the dataset.

    Returns:
        X : numpy array of shape (n_samples, N_MFCC, MAX_LEN)
        y : numpy array of emotion integers (0–7)
    """
    features = []
    labels   = []
    errors   = 0

    print(f"🔊  Extracting MFCC features from {len(df)} files...")
    print(f"    Each file → shape ({N_MFCC}, {MAX_LEN})")
    print(f"    This takes 3–8 minutes depending on Colab speed.\n")

    t_start = time.time()

    for i, (_, row) in enumerate(df.iterrows()):
        try:
            mfcc  = extract_mfcc(row['file_path'])
            label = EMOTION_NAMES.index(row['emotion'])

            features.append(mfcc)
            labels.append(label)

        except Exception as e:
            errors += 1

        # Progress update every 100 files
        if (i + 1) % 100 == 0 or (i + 1) == len(df):
            elapsed  = time.time() - t_start
            per_file = elapsed / (i + 1)
            remaining= per_file * (len(df) - i - 1)
            pct      = (i + 1) / len(df) * 100
            print(f"  [{i+1:4d}/{len(df)}]  "
                  f"{pct:.0f}%  |  "
                  f"elapsed: {elapsed/60:.1f}min  |  "
                  f"remaining: ~{remaining/60:.1f}min")

    elapsed_total = time.time() - t_start
    X = np.array(features)   # (n_samples, 40, 130)
    y = np.array(labels)     # (n_samples,)

    print(f"\n  ✅  Feature extraction complete in "
          f"{elapsed_total/60:.1f} minutes!")
    print(f"  ✅  X shape    : {X.shape}")
    print(f"  ✅  y shape    : {y.shape}")
    if errors > 0:
        print(f"  ⚠️   Files skipped due to errors: {errors}")

    return X, y


# Extract features (this is the slowest step)
X_raw, y_raw = extract_all_features(df_dataset)


# ────────────────────────────────────────────────────────────────
# CELL 7 — Prepare Dataset for CNN
#
# CNN expects input shape: (batch, height, width, channels)
# Our MFCCs are shape:     (n_samples, 40, 130)
#
# We need to add a channel dimension → (n_samples, 40, 130, 1)
# This is like treating the MFCC as a grayscale image.
#
# Also convert labels to one-hot encoding:
#   Label 3 (Sad) → [0, 0, 0, 1, 0, 0, 0, 0]
# ────────────────────────────────────────────────────────────────

# Add channel dimension for CNN
# (n_samples, 40, 130) → (n_samples, 40, 130, 1)
X = X_raw[..., np.newaxis].astype('float32')

# One-hot encode labels for categorical crossentropy
y = to_categorical(y_raw, num_classes=NUM_CLASSES)

print("✅  Dataset prepared for CNN!")
print(f"   X shape : {X.shape}  "
      f"(samples, n_mfcc={N_MFCC}, time={MAX_LEN}, channels=1)")
print(f"   y shape : {y.shape}  "
      f"(samples, {NUM_CLASSES} emotions)")

# Show class distribution
print("\n📊  Samples per emotion:")
for i, name in enumerate(EMOTION_NAMES):
    count = (y_raw == i).sum()
    bar   = '█' * (count // 10)
    print(f"   {name:<12}: {count:3d}  {bar}")


# ────────────────────────────────────────────────────────────────
# CELL 8 — Split Train / Validation / Test
#
# Split strategy:
#   80% training   → model learns from these
#   10% validation → monitor training progress
#   10% test       → final unseen evaluation
#
# stratify ensures each split has the same class balance
# ────────────────────────────────────────────────────────────────

# First split: 80% train, 20% temp
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size    = 0.20,
    random_state = RANDOM_STATE,
    stratify     = y_raw
)

# Second split: temp → 50% val, 50% test
y_temp_raw = np.argmax(y_temp, axis=1)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size    = 0.50,
    random_state = RANDOM_STATE,
    stratify     = y_temp_raw
)

print(f"📊  Data Split:")
print(f"   Training   : {X_train.shape[0]} samples")
print(f"   Validation : {X_val.shape[0]} samples")
print(f"   Test       : {X_test.shape[0]} samples")
print(f"\n  ✅  Train / Val / Test split complete!")


# ────────────────────────────────────────────────────────────────
# CELL 9 — Build the CNN Model
#
# Architecture:
#   Block 1: Conv2D(32) → BatchNorm → MaxPool → Dropout
#   Block 2: Conv2D(64) → BatchNorm → MaxPool → Dropout
#   Block 3: Conv2D(128) → BatchNorm → MaxPool → Dropout
#   Block 4: Conv2D(256) → BatchNorm → GlobalAvgPool → Dropout
#   Head   : Dense(256, relu) → Dense(8, softmax)
#
# Why CNN for audio?
#   MFCC is a 2D "image" of sound (frequency × time).
#   Conv2D filters slide across both dimensions, finding
#   local patterns — like how short bursts of high
#   frequency energy signal anger or excitement.
# ────────────────────────────────────────────────────────────────

def build_emotion_cnn(input_shape, n_classes):
    """
    Builds a 4-block CNN for emotion recognition.

    Args:
        input_shape : tuple (N_MFCC, MAX_LEN, 1)
        n_classes   : number of emotion classes (8)

    Returns:
        Compiled Keras model
    """
    model = Sequential([

        # ── Block 1: Low-level audio feature detection ─────────
        Conv2D(32, (3, 3), padding='same',
               input_shape=input_shape),
        Activation('relu'),
        BatchNormalization(),
        Conv2D(32, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.20),

        # ── Block 2: Mid-level pattern learning ────────────────
        Conv2D(64, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        # ── Block 3: High-level emotion features ───────────────
        Conv2D(128, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.30),

        # ── Block 4: Abstract emotion representation ───────────
        Conv2D(256, (3, 3), padding='same'),
        Activation('relu'),
        BatchNormalization(),
        GlobalAveragePooling2D(),   # averages each feature map → compact
        Dropout(0.35),

        # ── Classification Head ────────────────────────────────
        Dense(256, activation='relu'),
        BatchNormalization(),
        Dropout(0.40),
        Dense(128, activation='relu'),
        Dropout(0.30),

        # Output: 8 probabilities (one per emotion)
        Dense(n_classes, activation='softmax'),

    ], name='EmotionCNN')

    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=0.0005),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy']
    )

    return model


# Build model
INPUT_SHAPE = (N_MFCC, MAX_LEN, 1)   # (40, 130, 1)
model       = build_emotion_cnn(INPUT_SHAPE, NUM_CLASSES)
model.summary()

total_params = model.count_params()
print(f"\n  ✅  Model built: {total_params:,} parameters")
print(f"  ✅  Input shape : {INPUT_SHAPE}")
print(f"  ✅  Output shape: ({NUM_CLASSES},) — one per emotion")


# ────────────────────────────────────────────────────────────────
# CELL 10 — Train the Model
#
# 3 smart callbacks:
#   EarlyStopping     → stops if val_accuracy doesn't improve
#   ModelCheckpoint   → saves best weights automatically
#   ReduceLROnPlateau → halves learning rate when stuck
#
# Expected time:
#   CPU (no GPU) : ~20–35 minutes
#   T4 GPU       : ~5–10 minutes
# ────────────────────────────────────────────────────────────────

EPOCHS     = 80
BATCH_SIZE = 32

callbacks = [
    EarlyStopping(
        monitor              = 'val_accuracy',
        patience             = 12,
        restore_best_weights = True,
        verbose              = 1
    ),
    ModelCheckpoint(
        filepath       = MODEL_PATH,
        monitor        = 'val_accuracy',
        save_best_only = True,
        verbose        = 1
    ),
    ReduceLROnPlateau(
        monitor  = 'val_accuracy',
        factor   = 0.5,
        patience = 6,
        min_lr   = 1e-6,
        verbose  = 1
    ),
]

print(f"🚀  Training Emotion CNN...")
print(f"   GPU      : {bool(gpus)}")
print(f"   Samples  : {len(X_train)} train / {len(X_val)} val")
print(f"   Batch    : {BATCH_SIZE}")
print(f"   Max epochs: {EPOCHS}\n")

t_start = time.time()

history = model.fit(
    X_train, y_train,
    epochs          = EPOCHS,
    batch_size      = BATCH_SIZE,
    validation_data = (X_val, y_val),
    callbacks       = callbacks,
    verbose         = 1
)

elapsed  = time.time() - t_start
best_acc = max(history.history['val_accuracy'])
n_epochs = len(history.history['accuracy'])

print(f"\n  ✅  Training complete in {elapsed/60:.1f} minutes!")
print(f"  ✅  Best validation accuracy : "
      f"{best_acc:.4f} ({best_acc*100:.2f}%)")
print(f"  ✅  Epochs trained           : {n_epochs}")
print(f"  ✅  Model saved → {MODEL_PATH}")


# ────────────────────────────────────────────────────────────────
# CELL 11 — Plot Training Curves
# ────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle('CNN Training History — Emotion Recognition',
             fontsize=14, fontweight='bold', y=1.02)

ep = range(1, n_epochs + 1)

# Accuracy
ax1.plot(ep, history.history['accuracy'],
         color='#6366F1', linewidth=2,
         label='Training', marker='o', markersize=3)
ax1.plot(ep, history.history['val_accuracy'],
         color='#10B981', linewidth=2, linestyle='--',
         label='Validation', marker='s', markersize=3)
ax1.set_title('Accuracy', fontweight='bold', fontsize=12)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.2, linestyle='--')
ax1.spines[['top', 'right']].set_visible(False)

# Loss
ax2.plot(ep, history.history['loss'],
         color='#6366F1', linewidth=2,
         label='Training', marker='o', markersize=3)
ax2.plot(ep, history.history['val_loss'],
         color='#EF4444', linewidth=2, linestyle='--',
         label='Validation', marker='s', markersize=3)
ax2.set_title('Loss', fontweight='bold', fontsize=12)
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.2, linestyle='--')
ax2.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('/tmp/training_curves.png', dpi=120,
            bbox_inches='tight', facecolor='white')
plt.show()
print("✅  Training curves saved → /tmp/training_curves.png")


# ────────────────────────────────────────────────────────────────
# CELL 12 — Evaluate Model + Confusion Matrix
# ────────────────────────────────────────────────────────────────

print(f"\n📊  Evaluating on {len(X_test)} unseen test samples...\n")

# Get predictions
y_pred_probs = model.predict(X_test, verbose=0)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = np.argmax(y_test,       axis=1)

# Overall accuracy
test_accuracy = accuracy_score(y_true, y_pred)
print(f"  ✅  Test Accuracy : {test_accuracy:.4f} "
      f"({test_accuracy*100:.2f}%)")

# Per-emotion report
print("\n  Per-Emotion Classification Report:")
print(classification_report(
    y_true, y_pred,
    target_names = EMOTION_NAMES,
    digits       = 3
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels = EMOTION_NAMES,
    yticklabels = EMOTION_NAMES,
    linewidths  = 0.8,
    linecolor   = 'white',
    ax          = ax,
    annot_kws   = {'size': 11}
)
ax.set_xlabel('Predicted Emotion', fontsize=12, labelpad=10)
ax.set_ylabel('Actual Emotion',    fontsize=12, labelpad=10)
ax.set_title(
    f'Confusion Matrix — Emotion Recognition\n'
    f'Test Accuracy: {test_accuracy*100:.2f}%',
    fontsize=13, fontweight='bold', pad=15
)
ax.tick_params(axis='x', rotation=35)
ax.tick_params(axis='y', rotation=0)
plt.tight_layout()
plt.savefig('/tmp/confusion_matrix.png', dpi=120,
            bbox_inches='tight', facecolor='white')
plt.show()
print("✅  Confusion matrix saved → /tmp/confusion_matrix.png")


# ────────────────────────────────────────────────────────────────
# CELL 13 — Visualize Sample Predictions
#
# Shows 16 test audio samples:
#   Green border = correct prediction
#   Red border   = wrong prediction
# ────────────────────────────────────────────────────────────────

def visualize_sample_predictions(n=16):
    """
    Picks n random test samples, shows their MFCC
    with prediction vs actual emotion.
    Green border = correct | Red border = wrong.
    """
    indices = np.random.choice(len(X_test), n, replace=False)

    n_cols = 4
    n_rows = n // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    fig.suptitle(
        'Sample Predictions — Green=Correct, Red=Wrong',
        fontsize=13, fontweight='bold'
    )

    for i, idx in enumerate(indices):
        ax          = axes[i // n_cols, i % n_cols]
        true_lbl    = y_true[idx]
        pred_lbl    = y_pred[idx]
        confidence  = y_pred_probs[idx][pred_lbl]
        correct     = (true_lbl == pred_lbl)

        # Show MFCC as heatmap
        mfcc_img = X_test[idx, :, :, 0]
        ax.imshow(mfcc_img, aspect='auto', origin='lower',
                  cmap='coolwarm', interpolation='nearest')
        ax.axis('off')

        # Colour border
        border_color = '#22c55e' if correct else '#ef4444'
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3.5)
            spine.set_visible(True)

        # Title
        pred_name = EMOTION_NAMES[pred_lbl]
        true_name = EMOTION_NAMES[true_lbl]
        if correct:
            title = f"{pred_name}\n{confidence:.0%}"
        else:
            title = f"P:{pred_name}\nT:{true_name}"

        ax.set_title(title, fontsize=8.5,
                     color=border_color, fontweight='bold')

    plt.tight_layout()
    plt.savefig('/tmp/sample_predictions.png', dpi=110,
                bbox_inches='tight', facecolor='white')
    plt.show()
    print("✅  Sample predictions saved → /tmp/sample_predictions.png")


visualize_sample_predictions(16)


# ────────────────────────────────────────────────────────────────
# CELL 14 — Build Gradio UI
#
# Tabs:
#   1. Upload Audio → detect emotion
#   2. Model performance charts
#   3. How MFCC works
#   4. Emotion guide
# ────────────────────────────────────────────────────────────────

def predict_emotion_from_audio(audio_input):
    """
    Takes an audio file path from Gradio,
    extracts MFCC features, and predicts emotion.

    Returns:
        result_text  (str)  — predicted emotion + confidence
        probs_dict   (dict) — confidence for each emotion
        mfcc_img_path(str)  — path to saved MFCC image
    """
    if audio_input is None:
        return "⚠️ Please upload an audio file.", {}, None

    try:
        # Handle tuple input (Gradio passes (sr, data) for mic)
        if isinstance(audio_input, tuple):
            sr_input, audio_data = audio_input
            audio_data = audio_data.astype('float32')
            if audio_data.ndim > 1:
                audio_data = audio_data.mean(axis=1)   # stereo → mono
            # Resample to target rate
            audio, _ = librosa.resample(
                audio_data, orig_sr=sr_input, target_sr=SAMPLE_RATE
            ), SAMPLE_RATE
            audio = audio_data
        else:
            # File path input
            audio, _ = librosa.load(
                audio_input, sr=SAMPLE_RATE, duration=DURATION
            )

        # Preprocess
        target_len = SAMPLE_RATE * DURATION
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]

        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio, sr=SAMPLE_RATE,
            n_mfcc=N_MFCC, hop_length=HOP_LENGTH
        )
        mfcc = (mfcc - mfcc.mean(axis=1, keepdims=True)) / \
               (mfcc.std(axis=1, keepdims=True) + 1e-6)

        if mfcc.shape[1] < MAX_LEN:
            mfcc = np.pad(mfcc, ((0, 0), (0, MAX_LEN - mfcc.shape[1])))
        else:
            mfcc = mfcc[:, :MAX_LEN]

        # Reshape for CNN
        X_input = mfcc[np.newaxis, ..., np.newaxis].astype('float32')

        # Predict
        proba     = model.predict(X_input, verbose=0)[0]
        pred_idx  = int(np.argmax(proba))
        emotion   = EMOTION_NAMES[pred_idx]
        confidence= float(proba[pred_idx])

        # Emoji per emotion
        emoji_map = {
            'Neutral': '😐', 'Calm': '😌', 'Happy': '😊',
            'Sad': '😢', 'Angry': '😠', 'Fearful': '😨',
            'Disgust': '🤢', 'Surprised': '😲',
        }
        emoji = emoji_map.get(emotion, '🎙️')

        result_text = (
            f"{emoji}  Detected Emotion: {emotion}\n\n"
            f"Confidence : {confidence*100:.1f}%\n\n"
            f"{'─'*35}\n"
            f"All emotion probabilities:\n"
        )
        for i, name in enumerate(EMOTION_NAMES):
            bar_len = int(proba[i] * 20)
            bar     = '█' * bar_len + '░' * (20 - bar_len)
            result_text += f"  {name:<12}: {bar} {proba[i]*100:5.1f}%\n"

        # Confidence dict for Gradio Label component
        probs_dict = {
            name: float(proba[i])
            for i, name in enumerate(EMOTION_NAMES)
        }

        # Save MFCC image for display
        fig, ax = plt.subplots(figsize=(8, 3))
        librosa.display.specshow(
            mfcc, sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
            x_axis='time', ax=ax, cmap='coolwarm'
        )
        ax.set_title(
            f'MFCC — Predicted: {emotion} ({confidence*100:.1f}%)',
            fontweight='bold'
        )
        plt.colorbar(ax.collections[0], ax=ax)
        plt.tight_layout()
        mfcc_path = '/tmp/live_mfcc.png'
        plt.savefig(mfcc_path, dpi=100,
                    bbox_inches='tight', facecolor='white')
        plt.close()

        return result_text, probs_dict, mfcc_path

    except Exception as e:
        import traceback
        return (f"❌ Error: {str(e)}\n\n"
                f"{traceback.format_exc()}"), {}, None


def build_app():

    with gr.Blocks(
        title = "Emotion Recognition from Speech — CodeAlpha ML Task 2",
        theme = gr.themes.Soft(primary_hue="violet")
    ) as demo:

        # ── Header ────────────────────────────────────────────
        gr.Markdown(f"""
        # 🎙️ Emotion Recognition from Speech
        **CodeAlpha ML Internship — Task 2** |
        Developer: **Muhammad Ali**

        > RAVDESS Dataset · CNN on MFCC Features ·
        > 8 Emotions · Test Accuracy: **{test_accuracy*100:.2f}%**
        """)

        with gr.Tabs():

            # ══ TAB 1: PREDICT ════════════════════════════════
            with gr.TabItem("🎙️ Detect Emotion"):

                gr.Markdown("""
                ### Upload a speech audio file
                The AI will detect the emotion in the voice.
                Supported formats: **.wav · .mp3 · .flac**
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(
                            label   = "🎵 Upload or Record Audio",
                            type    = "filepath",
                        )
                        predict_btn = gr.Button(
                            "🔍 Detect Emotion",
                            variant = "primary",
                            size    = "lg"
                        )

                        gr.Markdown("""
                        > **Tips for best results:**
                        > - Use clear speech (not singing)
                        > - 2–5 seconds is ideal
                        > - Minimize background noise
                        """)

                    with gr.Column(scale=1):
                        result_text = gr.Textbox(
                            label    = "📋 Detection Result",
                            lines    = 12,
                            max_lines= 15
                        )

                with gr.Row():
                    probs_chart = gr.Label(
                        label           = "📊 Emotion Probabilities",
                        num_top_classes = 8
                    )
                    mfcc_display = gr.Image(
                        label = "🔊 MFCC Visualization",
                        type  = "filepath"
                    )

                predict_btn.click(
                    fn      = predict_emotion_from_audio,
                    inputs  = [audio_input],
                    outputs = [result_text, probs_chart, mfcc_display]
                )

                # Example audio files from test set
                gr.Markdown("### 💡 Example Audio Files from RAVDESS")
                example_files = []
                for emotion in EMOTION_NAMES:
                    match = df_dataset[
                        df_dataset['emotion'] == emotion
                    ]
                    if len(match) > 0:
                        example_files.append(
                            [match['file_path'].iloc[1]]
                        )
                if example_files:
                    gr.Examples(
                        examples = example_files,
                        inputs   = [audio_input],
                        label    = "Click any example to load it"
                    )

            # ══ TAB 2: MODEL PERFORMANCE ══════════════════════
            with gr.TabItem("📊 Model Performance"):
                gr.Markdown(f"""
                ### Training Results
                - **Test Accuracy:** {test_accuracy*100:.2f}%
                - **Architecture:** 4-Block CNN on MFCC Spectrograms
                - **Dataset:** RAVDESS ({len(df_dataset)} audio files)
                - **Emotions:** {', '.join(EMOTION_NAMES)}
                """)
                with gr.Row():
                    gr.Image('/tmp/training_curves.png',
                             label="Training History")
                    gr.Image('/tmp/confusion_matrix.png',
                             label="Confusion Matrix")

                gr.Image('/tmp/sample_predictions.png',
                         label="Sample Predictions (Green=Correct, Red=Wrong)")

            # ══ TAB 3: AUDIO ANALYSIS ═════════════════════════
            with gr.TabItem("🔊 Audio Analysis"):
                gr.Markdown("""
                ### Waveform · Spectrogram · MFCC for 4 Emotions
                """)
                gr.Image('/tmp/audio_visualization.png',
                         label="Audio Feature Visualization")

            # ══ TAB 4: HOW IT WORKS ════════════════════════════
            with gr.TabItem("⚙️ How It Works"):
                gr.Markdown("""
## How Emotion Recognition from Speech Works

### Step 1 — Load Audio
```python
audio, sr = librosa.load("speech.wav",
                          sr=22050, duration=3.0)
# audio: 66,150 numbers (3 sec × 22,050 samples/sec)
```

### Step 2 — Extract MFCC Features
```python
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
# mfcc shape: (40, 130)
# 40 frequency bands × 130 time frames
```

**What are MFCCs?**
Human ears don't perceive sound frequencies linearly.
The Mel scale mimics human auditory perception.
MFCCs compress audio into 40 numbers per time frame.

### Step 3 — CNN on MFCC "Image"
```
MFCC (40×130) treated as a grayscale image
    ↓
Conv2D Block 1 (32 filters)  → detects basic patterns
    ↓
Conv2D Block 2 (64 filters)  → detects complex patterns
    ↓
Conv2D Block 3 (128 filters) → emotion-level features
    ↓
Conv2D Block 4 (256 filters) → abstract representations
    ↓
Dense(256) → Dense(8, softmax)
    ↓
[0.02, 0.05, 0.85, 0.01, ...] → Happy (85% confidence)
```

### Step 4 — Emotion Classification
The 8 emotions and their audio characteristics:
| Emotion | Voice Pattern |
|---------|--------------|
| 😊 Happy | Fast, energetic, rising pitch |
| 😢 Sad | Slow, low energy, falling pitch |
| 😠 Angry | Loud, fast, high energy bursts |
| 😌 Calm | Slow, steady, consistent energy |
| 😐 Neutral | Normal speech patterns |
| 😨 Fearful | Trembling, irregular patterns |
| 🤢 Disgust | Low, pulled-back vocal quality |
| 😲 Surprised | Sudden pitch changes, short bursts |

### RAVDESS Dataset
- 24 professional actors (12 male, 12 female)
- Each recorded 8 emotions × 2 intensity levels
- ~1,440 audio files total
- Source: Zenodo.org
                """)

    return demo


# ────────────────────────────────────────────────────────────────
# CELL 15 — Launch
# ────────────────────────────────────────────────────────────────

print(f"\n🚀  Launching Emotion Recognition app...")
print(f"   Developer      : Muhammad Ali")
print(f"   Test Accuracy  : {test_accuracy*100:.2f}%")
print(f"   Emotions       : {NUM_CLASSES} classes")
print(f"   Model params   : {model.count_params():,}")
print(f"   Dataset size   : {len(df_dataset)} audio files\n")

app = build_app()
app.launch(share=True, debug=False, show_error=True, quiet=True)


# ================================================================
#  COMPLETE RUN ORDER:
#
#  ⭐ Runtime → Change Runtime Type → T4 GPU  ← DO THIS FIRST
#
#  Cell 1  → pip install librosa soundfile
#  Cell 2  → imports + config       → prints version table
#  Cell 3  → download RAVDESS       → ~3–5 min, 440 MB
#  Cell 4  → parse filenames        → prints 1,440 files + emotions
#  Cell 5  → visualize audio        → waveform + spectrogram + MFCC
#  Cell 6  → extract features       → ~5–10 min, processes all files
#  Cell 7  → prepare dataset        → adds channel dimension
#  Cell 8  → train/val/test split   → prints sizes
#  Cell 9  → build CNN model        → prints model summary
#  Cell 10 → TRAIN (~10–20 min)     → watch accuracy climb each epoch
#  Cell 11 → plot curves            → accuracy + loss charts
#  Cell 12 → evaluate               → test accuracy + confusion matrix
#  Cell 13 → sample predictions     → green/red border grid
#  Cell 14 → build Gradio UI
#  Cell 15 → LAUNCH → copy URL!
#
#  TESTING CHECKLIST:
#  ✅ Upload a sample .wav file → click Detect Emotion
#  ✅ Try different RAVDESS examples from the list
#  ✅ Check MFCC visualization tab
#  ✅ Model Performance tab → confusion matrix
#  ✅ How It Works tab → full pipeline explanation
#
#  EXPECTED RESULTS:
#  ✅ Test accuracy  : 60–75%  (8-class problem is hard!)
#  ✅ Best emotions  : Neutral, Calm, Happy (most distinct)
#  ✅ Hardest pair   : Fearful vs Surprised (similar patterns)
#  ✅ Training time  : 10–20 min CPU | 5–8 min T4 GPU
#
#  GITHUB REPO NAME:
#  CodeAlpha_EmotionRecognition
# ================================================================
