import crepe
import pyaudio
import numpy as np
import math
import os

# Suppress annoying logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# --- CONFIGURATION ---
MIC_INDEX = 11  # Your working index
RATE = 16000
CHUNK = 1024

# Standard Tuning Frequencies (Hz)
STRINGS = {
    "E_low ": 82.41,
    "A     ": 110.00,
    "D     ": 146.83,
    "G     ": 196.00,
    "B     ": 246.94,
    "E_high": 329.63
}

audio = pyaudio.PyAudio()
stream = audio.open(format=pyaudio.paFloat32, channels=1, rate=RATE, 
                    input=True, input_device_index=MIC_INDEX, 
                    frames_per_buffer=CHUNK)

print("\n--- Fret Predictor Active ---")
print("Reading across all strings... (Press Ctrl+C to stop)")

try:
    while True:
        data = stream.read(CHUNK, exception_on_overflow=False)
        samples = np.frombuffer(data, dtype=np.float32)
        
        # Volume check to avoid processing silence
        rms = np.sqrt(np.mean(samples**2))
        if rms < 0.01:
            continue

        # AI Pitch Prediction
        _, frequency, confidence, _ = crepe.predict(
            samples, RATE, model_capacity='tiny', step_size=64, verbose=0
        )

        target_hz = frequency[0]
        conf = confidence[0]

        if conf > 0.8:
            output = f"\rFreq: {target_hz:>7.1f}Hz | "
            
            # Check every string to see which fret matches this frequency
            possible_frets = []
            for name, base_hz in STRINGS.items():
                # Fret = 12 * log2(Detected / Open)
                fret_val = 12 * math.log2(target_hz / base_hz)
                fret_rounded = round(fret_val)
                
                # Check if it's a valid fret (0 to 22) and close to an integer
                if 0 <= fret_rounded <= 22 and abs(fret_val - fret_rounded) < 0.2:
                    possible_frets.append(f"{name.strip()}-{fret_rounded}")

            if possible_frets:
                print(output + "Possible: " + ", ".join(possible_frets) + "      ", end="")
            else:
                print(output + "Out of range / Unaligned          ", end="")

except KeyboardInterrupt:
    print("\nStopping...")
    stream.stop_stream()
    stream.close()
    audio.terminate()