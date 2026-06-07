import numpy as np
import librosa
import joblib
import time
import requests
import os

# تحميل الموديل
model = joblib.load('sound_model.pkl')
le = joblib.load('label_encoder.pkl')

# إعدادات Telegram
TELEGRAM_TOKEN = "8658739506:AAF0X3oVvLkkAO77z2u8Y82eFDU6DKhjosg"
TELEGRAM_CHAT_ID = "1783822715"

VALVE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\valve"

def send_telegram(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        requests.post(url, data={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message
        })
        print("📨 تم إرسال الإشعار على Telegram!")
    except Exception as e:
        print(f"❌ فشل إرسال الإشعار: {e}")

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050, duration=10)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    rms = np.mean(librosa.feature.rms(y=audio))
    centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    return np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])

def analyze_file(file_path, true_label):
    print(f"\n🎵 جاري تحليل: {os.path.basename(file_path)}")
    print(f"التصنيف الحقيقي: {true_label}")
    time.sleep(1)  # تأخير بسيط للعرض
    
    features = extract_features(file_path).reshape(1, -1)
    prediction = model.predict(features)[0]
    label = le.inverse_transform([prediction])[0]
    confidence = model.predict_proba(features)[0][prediction] * 100
    
    print(f"🔍 النتيجة: {label.upper()}")
    print(f"📊 الثقة: {confidence:.1f}%")
    
    if label == 'abnormal':
        print("🚨 تحذير: صوت غير طبيعي!")
        send_telegram(
            f"🚨 تحذير! كشف النظام صوت غير طبيعي!\n"
            f"📊 الثقة: {confidence:.1f}%\n"
            f"🕐 الوقت: {time.strftime('%H:%M:%S')}"
        )
    elif label == 'normal':
        print("✅ الماكينة تعمل بشكل طبيعي")
        send_telegram(
            f"✅ الماكينة تعمل بشكل طبيعي\n"
            f"📊 الثقة: {confidence:.1f}%\n"
            f"🕐 الوقت: {time.strftime('%H:%M:%S')}"
        )
    else:
        print("🔇 ضوضاء عادية")
    
    print("-" * 40)

print("=== عرض النظام أمام الدكتور ===\n")

# ملفات العرض
demo_files = [
    (os.path.join(VALVE_PATH, 'id_00', 'normal', '00000000.wav'), 'normal'),
    (os.path.join(VALVE_PATH, 'id_00', 'normal', '00000001.wav'), 'normal'),
    (os.path.join(VALVE_PATH, 'id_00', 'abnormal', '00000000.wav'), 'abnormal'),
    (os.path.join(VALVE_PATH, 'id_00', 'abnormal', '00000001.wav'), 'abnormal'),
]

for file_path, true_label in demo_files:
    input("اضغط Enter للملف الجاي...")
    analyze_file(file_path, true_label)

print("\n✅ انتهى العرض!")