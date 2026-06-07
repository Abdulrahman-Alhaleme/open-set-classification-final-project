import serial
import numpy as np
import librosa
import joblib
import time
import requests

# تحميل الموديل
model = joblib.load('sound_model_mic.pkl')
le = joblib.load('label_encoder_mic.pkl')

# إعدادات
SERIAL_PORT = 'COM3'
BAUD_RATE = 115200
SAMPLE_RATE = 8000
TOTAL_SAMPLES = SAMPLE_RATE * 3

# إعدادات Telegram
TELEGRAM_TOKEN = "8658739506:AAF0X3oVvLkkAO77z2u8Y82eFDU6DKhjosg"
TELEGRAM_CHAT_ID = "1783822715"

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

def extract_features(audio, sr):
    audio = audio.astype(np.float32)
    audio = (audio - 512) / 512.0
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    rms = np.mean(librosa.feature.rms(y=audio))
    centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    return np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])

def record_from_wemos(ser):
    ser.write(b'S')
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line == "RECORDING":
            break
    samples = []
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line == "DONE":
            break
        try:
            samples.append(int(line))
        except:
            continue
    return np.array(samples, dtype=np.float32)

print("=== نظام مراقبة الماكينات - مراقبة مستمرة ===")
print(f"جاري الاتصال على {SERIAL_PORT}...")

# متغير عشان ما يبعث إشعارات كثيرة بنفس الوقت
last_alert_time = 0
ALERT_COOLDOWN = 60  # ثانية بين كل إشعار وثاني

try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=30)
    time.sleep(2)
    ser.flushInput()
    print("✅ متصل! النظام يراقب الآن بشكل مستمر...\n")
    send_telegram("✅ نظام المراقبة بدأ يشتغل!")

    while True:
        print(f"🎤 [{time.strftime('%H:%M:%S')}] جاري التسجيل...")
        
        # سجّل الصوت
        audio = record_from_wemos(ser)
        
        # حلّل الصوت
        features = extract_features(audio, SAMPLE_RATE).reshape(1, -1)
        prediction = model.predict(features)[0]
        label = le.inverse_transform([prediction])[0]
        confidence = model.predict_proba(features)[0][prediction] * 100
        
        print(f"🔍 النتيجة: {label.upper()} | الثقة: {confidence:.1f}%")
        
        current_time = time.time()
        
        if label == 'abnormal':
            print("🚨 تحذير: صوت غير طبيعي!")
            # ما يبعث إشعار إلا لو فات وقت كافي من آخر إشعار
            if current_time - last_alert_time > ALERT_COOLDOWN:
                send_telegram(
                    f"🚨 تحذير! كشف النظام صوت غير طبيعي!\n"
                    f"📊 الثقة: {confidence:.1f}%\n"
                    f"🕐 الوقت: {time.strftime('%H:%M:%S')}"
                )
                last_alert_time = current_time
        elif label == 'normal':
            print("✅ الماكينة تعمل بشكل طبيعي")
        else:
            print("🔇 ضوضاء عادية")
        
        print("-" * 40)
        # انتظر ثانية بين كل تسجيل وثاني
        time.sleep(1)

except serial.SerialException:
    print(f"❌ ما قدرنا نتصل على {SERIAL_PORT}")
except KeyboardInterrupt:
    print("\n⛔ تم إيقاف النظام")
    send_telegram("⛔ تم إيقاف نظام المراقبة")
    ser.close()