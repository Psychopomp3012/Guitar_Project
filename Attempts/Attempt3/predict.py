import sounddevice as sd
import numpy as np
import librosa
import joblib
import queue
import time

# ---------------- CONFIG ----------------
DEVICE_INDEX = 4
FS = 48000
CHANNELS = 2
BLOCKSIZE = 2048

ONSET_RMS = 0.08 # how loud to consider note started (0.05) initially
SILENCE_RMS = 0.02     # when note is finished
CAPTURE_SEC = 0.3 # 0.3 is very good


# --------------------------------------

model_path = "model.pkl"

model = joblib.load(model_path)
audio_q = queue.Queue()

def preprocess_audio(y, sr):
    # Remove DC offset
    y = y - np.mean(y)

    # Pre-emphasis (boosts harmonics)
    y = np.append(y[0], y[1:] - 0.97 * y[:-1])

    # Trim silence
    y, _ = librosa.effects.trim(y, top_db=20)

    return y

def extract_features_from_audio(y, sr):
    y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    y = preprocess_audio(y, 22050)

    mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mfcc=40)

    # Normalize MFCC
    mfcc = (mfcc - np.mean(mfcc)) / np.std(mfcc)

    return np.mean(mfcc.T, axis=0)


def callback(indata, frames, time_info, status):
    if status:
        pass
    audio_q.put(indata[:,0].copy())

sd.default.device = DEVICE_INDEX

stream = sd.InputStream(
    samplerate=FS,
    channels=CHANNELS,
    blocksize=BLOCKSIZE,
    callback=callback
)

print("🎸 Auto logging started")
print("Play notes one by one. Ctrl+C to stop.")

capturing = False
buffer = []

prev_rms = 0 # extra
JUMP_THRESHOLD = 0.02 # extra


with stream:
    while True:
        try:
            data = audio_q.get()
            rms = np.sqrt(np.mean(data**2))

            # Detect note start
            # if not capturing and rms > ONSET_RMS:
            #     capturing = True
            #     buffer = []

            # Detect note start (sudden energy jump)
            if (not capturing and
                rms > ONSET_RMS and
                (rms - prev_rms) > JUMP_THRESHOLD):
                
                capturing = True
                buffer = []


            if capturing:
                buffer.extend(data.tolist())

                # enough audio collected
                if len(buffer) >= int(FS * CAPTURE_SEC):
                    y = np.array(buffer)

                    feat = extract_features_from_audio(y, FS)

                    # pred = model.predict([feat])[0]
                    # print("Played:", pred)

                    probs = model.predict_proba([feat])[0]
                    pred_index = np.argmax(probs)
                    pred = model.classes_[pred_index]
                    confidence = probs[pred_index]

                    if confidence > 0.4:
                        print(f"Played: {pred} | Confidence: {confidence*100:.2f}%")


                    capturing = False

            # wait for silence before next note
            if capturing and rms < SILENCE_RMS:
                capturing = False

            prev_rms = rms

        except KeyboardInterrupt:
            print("\nStopping...")
            break
