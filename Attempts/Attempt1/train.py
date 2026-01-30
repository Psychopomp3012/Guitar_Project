import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def extract_features(file):
    y, sr = librosa.load(file)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

X = []
y = []

for label in os.listdir("dataset"):
    if label.startswith("highE"):      # only your 5 folders
        folder = os.path.join("dataset", label)
        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            feat = extract_features(path)
            X.append(feat)
            y.append(label)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print("Accuracy:", acc)

joblib.dump(model, "model.pkl")
print("Model saved")
