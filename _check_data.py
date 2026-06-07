import os

VALVE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\valve"
NOISE_PATH = r"C:\Users\ONE BY ONE\OneDrive\Desktop\FinalProject\data\NOISE"

# فحص أصوات الماكينة
print("=== أصوات الماكينة ===")
for machine_id in os.listdir(VALVE_PATH):
    id_path = os.path.join(VALVE_PATH, machine_id)
    for label in ['normal', 'abnormal']:
        label_path = os.path.join(id_path, label)
        if os.path.exists(label_path):
            count = len([f for f in os.listdir(label_path) if f.endswith('.wav')])
            print(f"{machine_id}/{label}: {count} ملف")

# فحص أصوات الضوضاء
print("\n=== أصوات الضوضاء ===")
noise_count = len([f for f in os.listdir(NOISE_PATH) if f.endswith('.wav')])
print(f"NOISE: {noise_count} ملف")

print("\n✅ الداتا جاهزة!")