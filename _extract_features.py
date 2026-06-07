import os
import numpy as np
import librosa
from tqdm import tqdm
import pandas as pd

VALVE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\valve"
NOISE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\NOISE"

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=22050, duration=10)
        
        # MFCC - الأهم في تحليل الصوت
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # RMS - مستوى الصوت
        rms = np.mean(librosa.feature.rms(y=audio))
        
        # Spectral Centroid - توزيع الترددات
        centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
        
        # Zero Crossing Rate
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
        
        features = np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])
        return features
    except Exception as e:
        print(f"خطأ في {file_path}: {e}")
        return None

all_features = []
all_labels = []

# قراءة أصوات الماكينة
print("جاري معالجة أصوات الماكينة...")
for machine_id in os.listdir(VALVE_PATH):
    id_path = os.path.join(VALVE_PATH, machine_id)
    for label in ['normal', 'abnormal']:
        label_path = os.path.join(id_path, label)
        if not os.path.exists(label_path):
            continue
        files = [f for f in os.listdir(label_path) if f.endswith('.wav')]
        for file in tqdm(files, desc=f"{machine_id}/{label}"):
            features = extract_features(os.path.join(label_path, file))
            if features is not None:
                all_features.append(features)
                all_labels.append(label)

# قراءة أصوات الضوضاء
print("\nجاري معالجة أصوات الضوضاء...")
noise_files = [f for f in os.listdir(NOISE_PATH) if f.endswith('.wav')]
for file in tqdm(noise_files, desc="NOISE"):
    features = extract_features(os.path.join(NOISE_PATH, file))
    if features is not None:
        all_features.append(features)
        all_labels.append('noise')

# حفظ النتائج
X = np.array(all_features)
y = np.array(all_labels)
np.save('features.npy', X)
np.save('labels.npy', y)

print(f"\n✅ خلصنا!")
print(f"عدد العينات: {len(y)}")
print(f"normal: {np.sum(y=='normal')}")
print(f"abnormal: {np.sum(y=='abnormal')}")
print(f"noise: {np.sum(y=='noise')}")