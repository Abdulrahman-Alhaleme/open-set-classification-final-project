import serial
import numpy as np
import time
import os

SERIAL_PORT = 'COM3'
BAUD_RATE = 115200
SAMPLE_RATE = 8000

def record_from_mic(ser):
    ser.write(b'S')
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line == "RECORDING":
            print("🎤 جاري التسجيل 10 ثواني...")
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

# اعمل مجلدات للداتا الجديدة
os.makedirs('mic_data/normal', exist_ok=True)
os.makedirs('mic_data/abnormal', exist_ok=True)
os.makedirs('mic_data/noise', exist_ok=True)

ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=30)
time.sleep(2)
ser.flushInput()
print("✅ متصل!\n")

while True:
    print("\nاختار نوع التسجيل:")
    print("1 = normal (صوت ماكينة طبيعي)")
    print("2 = abnormal (صوت ماكينة عطل)")
    print("3 = noise (ضوضاء عادية)")
    print("q = خروج")
    
    choice = input("\nاختارك: ").strip()
    
    if choice == 'q':
        break
    elif choice == '1':
        folder = 'mic_data/normal'
        label = 'normal'
    elif choice == '2':
        folder = 'mic_data/abnormal'
        label = 'abnormal'
    elif choice == '3':
        folder = 'mic_data/noise'
        label = 'noise'
    else:
        continue
    
    count = len(os.listdir(folder))
    input(f"اضغط Enter وشغّل صوت الـ {label}...")
    
    audio = record_from_mic(ser)
    filename = f"{folder}/sample_{count:04d}.npy"
    np.save(filename, audio)
    print(f"✅ تم حفظ العينة: {filename}")
    print(f"عدد عينات {label}: {count + 1}")

ser.close()