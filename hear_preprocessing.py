import sounddevice as sd
import soundfile as sf
import numpy as np
import librosa

# -------- CONFIG ----------
DEVICE_INDEX = 4
FS = 48000
SECONDS = 2
# -------------------------

sd.default.device = DEVICE_INDEX

# -------- Preprocess Function ----------
def preprocess_audio(y, sr):
    # Remove DC offset
    y = y - np.mean(y)

    # Pre-emphasis(noise)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])

    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=20)

    return y

# -------- Record ----------
print("Recording in 3...")
sd.sleep(1000)
print("2...")
sd.sleep(1000)
print("1...")
sd.sleep(1000)
print("Recording!")

audio = sd.rec(int(SECONDS * FS), samplerate=FS, channels=2)
sd.wait()

# Convert stereo → mono
mono = audio.mean(axis=1)

# Save raw
sf.write("raw.wav", mono, FS)

# Apply preprocessing
processed = preprocess_audio(mono, FS)

# Save processed
sf.write("processed.wav", processed, FS)

print("\nSaved files:")
print("raw.wav        → original mic recording")
print("processed.wav  → after preprocessing")
print("\nListen and compare!")
