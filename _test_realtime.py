import numpy as np
import librosa
import joblib
import os

# تحميل الموديل
model = joblib.load('sound_model.pkl')
le = joblib.load('label_encoder.pkl')

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050, duration=10)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    rms = np.mean(librosa.feature.rms(y=audio))
    centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    return np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])

# نجرب على ملفات عشوائية من كل تصنيف
VALVE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\valve"
NOISE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\NOISE"

test_files = []

# ناخد 3 ملفات normal
normal_path = os.path.join(VALVE_PATH, 'id_00', 'normal')
normal_files = os.listdir(normal_path)[:3]
for f in normal_files:
    test_files.append((os.path.join(normal_path, f), 'normal'))

# ناخد 3 ملفات abnormal
abnormal_path = os.path.join(VALVE_PATH, 'id_00', 'abnormal')
abnormal_files = os.listdir(abnormal_path)[:3]
for f in abnormal_files:
    test_files.append((os.path.join(abnormal_path, f), 'abnormal'))

# ناخد 3 ملفات noise
noise_files = os.listdir(NOISE_PATH)[:3]
for f in noise_files:
    test_files.append((os.path.join(NOISE_PATH, f), 'noise'))

print("=== اختبار الموديل على ملفات حقيقية ===\n")

correct = 0
for file_path, true_label in test_files:
    features = extract_features(file_path).reshape(1, -1)
    prediction = model.predict(features)[0]
    label = le.inverse_transform([prediction])[0]
    confidence = model.predict_proba(features)[0][prediction] * 100
    
    is_correct = "✅" if label == true_label else "❌"
    print(f"{is_correct} الملف: {os.path.basename(file_path)}")
    print(f"   الحقيقي: {true_label} | الموديل: {label} | الثقة: {confidence:.1f}%")
    print()
    
    if label == true_label:
        correct += 1

print(f"النتيجة: {correct}/{len(test_files)} صح")