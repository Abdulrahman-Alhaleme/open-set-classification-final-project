import numpy as np
from sklearn.utils import resample

# تحميل الداتا
X = np.load('features.npy')
y = np.load('labels.npy')

print("=== قبل التوازن ===")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {u}: {c}")

# فصل كل تصنيف لحاله
X_normal   = X[y == 'normal']
X_abnormal = X[y == 'abnormal']
X_noise    = X[y == 'noise']

y_normal   = y[y == 'normal']
y_abnormal = y[y == 'abnormal']
y_noise    = y[y == 'noise']

TARGET = 1000  # العدد المستهدف لكل تصنيف

# نخفض الـ normal (عندنا 3691 نخليها 1000)
X_normal_bal, y_normal_bal = resample(
    X_normal, y_normal,
    replace=False,      # بدون تكرار
    n_samples=TARGET,
    random_state=42
)

# نرفع الـ abnormal (عندنا 479 نخليها 1000)
X_abnormal_bal, y_abnormal_bal = resample(
    X_abnormal, y_abnormal,
    replace=True,       # مع تكرار لأنهم أقل
    n_samples=TARGET,
    random_state=42
)

# نخفض الـ noise (عندنا 2000 نخليها 1000)
X_noise_bal, y_noise_bal = resample(
    X_noise, y_noise,
    replace=False,      # بدون تكرار
    n_samples=TARGET,
    random_state=42
)

# ندمج كل شي
X_balanced = np.concatenate([X_normal_bal, X_abnormal_bal, X_noise_bal])
y_balanced = np.concatenate([y_normal_bal, y_abnormal_bal, y_noise_bal])

print("\n=== بعد التوازن ===")
unique, counts = np.unique(y_balanced, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {u}: {c}")

# حفظ الداتا المتوازنة
np.save('features_balanced.npy', X_balanced)
np.save('labels_balanced.npy', y_balanced)

print(f"\n✅ تم حفظ الداتا المتوازنة!")
print(f"المجموع الكلي: {len(y_balanced)} عينة")