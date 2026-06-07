import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import joblib

# تحميل الداتا المتوازنة
X = np.load('features_balanced.npy')
y = np.load('labels_balanced.npy')

print(f"عدد العينات: {len(y)}")
print(f"عدد الـ Features: {X.shape[1]}")

# تحويل التصنيفات لأرقام
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"التصنيفات: {le.classes_}")

# تقسيم الداتا 80% تدريب و20% اختبار
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print(f"\nبيانات التدريب: {len(X_train)}")
print(f"بيانات الاختبار: {len(X_test)}")

# تدريب الموديل
print("\nجاري تدريب الموديل...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("✅ التدريب خلص!")

# تقييم الموديل
y_pred = model.predict(X_test)

print("\n=== نتائج الموديل ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# رسم Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
ticks = np.arange(len(le.classes_))
plt.xticks(ticks, le.classes_, rotation=45)
plt.yticks(ticks, le.classes_)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center", color="black")
plt.ylabel('التصنيف الحقيقي')
plt.xlabel('تصنيف الموديل')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("✅ تم حفظ الموديل والنتائج!")

# حفظ الموديل
joblib.dump(model, 'sound_model.pkl')
joblib.dump(le, 'label_encoder.pkl')