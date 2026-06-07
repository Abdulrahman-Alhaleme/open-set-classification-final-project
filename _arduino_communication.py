import serial
import numpy as np
import librosa
import joblib
import time

# تحميل الموديل
model = joblib.load('sound_model.pkl')
le = joblib.load('label_encoder.pkl')

# إعدادات Arduino
SERIAL_PORT = 'COM3'     # غيّر هاد لاحقاً حسب البورت الحقيقي
BAUD_RATE = 115200
SAMPLE_RATE = 8000
DURATION = 10
TOTAL_SAMPLES = SAMPLE_RATE * DURATION

def extract_features(audio, sr):
    audio = audio.astype(np.float32)
    audio = audio / 1023.0  # تحويل من 0-1023 لـ 0-1
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    rms = np.mean(librosa.feature.rms(y=audio))
    centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))
    return np.concatenate([mfcc_mean, mfcc_std, [rms, centroid, zcr]])

def record_from_arduino(ser):
    # أرسل أمر البدء
    ser.write(b'S')
    print("🎤 جاري التسجيل...")
    
    # انتظر تأكيد البدء
    while True:
        line = ser.readline().decode().strip()
        if line == "RECORDING":
            break
    
    # استقبل البيانات
    samples = []
    while len(samples) < TOTAL_SAMPLES:
        line = ser.readline().decode().strip()
        if line == "DONE":
            break
        try:
            samples.append(int(line))
        except:
            continue
    
    return np.array(samples)

def analyze_sound(audio):
    features = extract_features(audio, SAMPLE_RATE).reshape(1, -1)
    prediction = model.predict(features)[0]
    label = le.inverse_transform([prediction])[0]
    confidence = model.predict_proba(features)[0][prediction] * 100
    return label, confidence

print("=== نظام مراقبة الماكينات ===")
print(f"جاري الاتصال بـ Arduino على {SERIAL_PORT}...")

try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=30)
    time.sleep(2)  # انتظر Arduino يشتغل
    print("✅ متصل بـ Arduino\n")
    
    while True:
        input("اضغط Enter عشان تبدأ التسجيل...")
        
        # سجّل من Arduino
        audio = record_from_arduino(ser)
        print(f"استقبلنا {len(audio)} عينة صوتية")
        
        # حلّل الصوت
        label, confidence = analyze_sound(audio)
        
        print(f"\n🔍 النتيجة: {label.upper()}")
        print(f"📊 الثقة: {confidence:.1f}%")
        
        if label == 'abnormal':
            print("🚨 تحذير: صوت غير طبيعي! يجب الفحص!")
        elif label == 'normal':
            print("✅ الماكينة تعمل بشكل طبيعي")
        else:
            print("🔇 ضوضاء عادية - مش صوت ماكينة")
        
        print("-" * 40)

except serial.SerialException:
    print(f"❌ ما قدرنا نتصل بـ Arduino على {SERIAL_PORT}")
    print("تأكد إن Arduino متوصل وإن البورت صح")