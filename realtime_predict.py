import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import joblib
import time
import keyboard

sd.default.device = 4
fs = 48000
seconds = 2

mode_path = "Attempts/Attempts2/model.pkl"

model = joblib.load(mode_path)

def extract_features_from_audio(y, sr):
    y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=22050, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)



print("Press SPACE, then play note - ESC to stop")

while True:
    
    if keyboard.is_pressed('space'):
        # input("Press ENTER, then play note")

        print("Recording in 3...")
        time.sleep(1)
        print("2...")
        time.sleep(1)
        print("1...")
        time.sleep(1)
        print("Recording!!!")
        
        audio = sd.rec(int(seconds*fs), samplerate=fs, channels=2)
        sd.wait()

        mono = audio.mean(axis=1)
        feat = extract_features_from_audio(mono, fs)
        pred = model.predict([feat])[0]


        print("Prediction:", pred)

        time.sleep(0.2)

        print("Press SPACE, then play note - ESC to stop")

        

    if keyboard.is_pressed('esc'):
        break

