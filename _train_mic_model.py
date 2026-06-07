import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.utils import resample
import librosa
import joblib

MIC_DATA_PATH = 'mic_data'

def extract_features(audio, sr=8000):
    audio = audio.astype(np.float32)
    audio = (audio - 512) / 512.0
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    rms = np.mean(librosa.feature.rms(y=audio))
    centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    return np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])

# تحميل الداتا
all_features = []
all_labels = []

print("=== تحميل الداتا ===")
for label in ['normal', 'abnormal', 'noise']:
    folder = os.path.join(MIC_DATA_PATH, label)
    files = [f for f in os.listdir(folder) if f.endswith('.npy')]
    print(f"{label}: {len(files)} عينة")
    for file in files:
        audio = np.load(os.path.join(folder, file))
        features = extract_features(audio)
        all_features.append(features)
        all_labels.append(label)

X = np.array(all_features)
y = np.array(all_labels)

# توازن الداتا
X_normal   = X[y == 'normal']
X_abnormal = X[y == 'abnormal']
X_noise    = X[y == 'noise']
y_normal   = y[y == 'normal']
y_abnormal = y[y == 'abnormal']
y_noise    = y[y == 'noise']

TARGET = min(len(y_normal), len(y_abnormal), len(y_noise))

X_normal_bal, y_normal_bal = resample(X_normal, y_normal, n_samples=TARGET, random_state=42)
X_abnormal_bal, y_abnormal_bal = resample(X_abnormal, y_abnormal, n_samples=TARGET, random_state=42)
X_noise_bal, y_noise_bal = resample(X_noise, y_noise, n_samples=TARGET, random_state=42)

X_bal = np.concatenate([X_normal_bal, X_abnormal_bal, X_noise_bal])
y_bal = np.concatenate([y_normal_bal, y_abnormal_bal, y_noise_bal])

print(f"\nبعد التوازن: {TARGET} عينة لكل تصنيف")

# تدريب الموديل
le = LabelEncoder()
y_encoded = le.fit_transform(y_bal)

X_train, X_test, y_train, y_test = train_test_split(
    X_bal, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nتدريب: {len(X_train)} | اختبار: {len(X_test)}")
print("جاري التدريب...")

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("\n=== النتائج ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# حفظ الموديل الجديد
joblib.dump(model, 'sound_model_mic.pkl')
joblib.dump(le, 'label_encoder_mic.pkl')
print("✅ تم حفظ الموديل الجديد!")