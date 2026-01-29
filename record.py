import sounddevice as sd
import soundfile as sf
import os
import time

sd.default.device = 4
fs = 48000
seconds = 2

label = input("Enter label (example G_15): ")

folder = f"dataset/{label}"
os.makedirs(folder, exist_ok=True)

count = len(os.listdir(folder))

input("Press ENTER when ready...")

print("Recording in 3...")
time.sleep(1)
print("2...")
time.sleep(1)
print("1...")
time.sleep(1)

print("RECORDING!")

audio = sd.rec(int(seconds*fs), samplerate=fs, channels=2)
sd.wait()

filename = f"{folder}/{count+1}.wav"
sf.write(filename, audio, fs)

print("Saved:", filename)
