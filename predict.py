import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import joblib
import time

sd.default.device = 4
fs = 48000
seconds = 2

model = joblib.load("model.pkl")

def extract_features(file):
    y, sr = librosa.load(file)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

input("Press ENTER, then play note")

print("Recording in 3...")
time.sleep(1)
print("2...")
time.sleep(1)
print("1...")
time.sleep(1)
print("Recording!!!")

audio = sd.rec(int(seconds*fs), samplerate=fs, channels=2)
sd.wait()

sf.write("temp.wav", audio, fs)

feat = extract_features("temp.wav")
pred = model.predict([feat])[0]

print("Prediction:", pred)
