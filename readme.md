# Guitar Fret Detection using Machine Learning

## Project Overview

Using Machine Learnning to predict which fret of guitar i am playing

Utility: This can be used to make learning guitar much easier in comparison

### Pipeline

🎤 Mic Input  
⬇  
🧹 Audio Preprocessing (Trim silent audio / DC Offset / Boost high frequency sound)  
⬇  
📊 Feature Extraction (MFCC)  
⬇  
🤖 ML Model (RandomForest)  
⬇  
🎯 Predicted Class → **G-9**


### MFCC
MFCC: Mel-Frequency Cepstral Coefficients: A compact numerical fingerprint that describes how a sound sounds.
Raw audio: 48000 numbers per second => Huge, noisy, redundant.
MFCC compresses that into => 40 meaningful numbers per time frame.
Why Mel?: 
Human hearing is: 
   Very sensitive at low frequencies
   Less sensitive at high frequencies
   Mel scale imitates this.


Attempt 1: E0 - E3 (200 decision trees)
Attempt 2: E0 - E8, B0 - B3 (300 decision trees, , stratify=y(for potential imbalance due to high number of classes))
Attempt 3: E0 - E8, B0 - B3 (300 decision trees, , stratify=y), preprocessing audio

### DC offset:
A healthy audio waveform oscillates around zero
Due to microphone electronics or noise, the waveform can be shifted upward
it’s no longer centered around zero.
This is called DC offset.

Example:

Correcting DC offset signal:

```text
Original y = [0.3, 0.4, 0.5, 0.4]
mean(y) = 0.4

y' = y - mean(y)
   = [0.3-0.4, 0.4-0.4, 0.5-0.4, 0.4-0.4]
   = [-0.1, 0.0, 0.1, 0.0]
```
