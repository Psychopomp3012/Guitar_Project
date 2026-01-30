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

dataset_path = "../../dataset"

for label in os.listdir(dataset_path):
    if label.startswith("highE") or label.startswith("B"):      # E0 - E8 and B0 - B3
        folder = os.path.join(dataset_path, label)
        for file in os.listdir(folder):
            path = os.path.join(folder, file)
            feat = extract_features(path)
            X.append(feat)
            y.append(label)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print("Accuracy:", acc)

joblib.dump(model, "model.pkl")
print("Model saved")
