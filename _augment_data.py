import numpy as np
import os

MIC_DATA_PATH = 'mic_data'

def augment_audio(audio):
    augmented = []
    
    # 1. إضافة ضوضاء بسيطة
    noise = audio + np.random.normal(0, 5, len(audio))
    augmented.append(noise)
    
    # 2. تغيير مستوى الصوت
    louder = audio * 1.2
    quieter = audio * 0.8
    augmented.append(louder)
    augmented.append(quieter)
    
    # 3. إزاحة الصوت
    shift = np.roll(audio, 800)
    augmented.append(shift)
    
    return augmented

for label in ['normal', 'abnormal', 'noise']:
    folder = os.path.join(MIC_DATA_PATH, label)
    files = [f for f in os.listdir(folder) if f.endswith('.npy')]
    
    print(f"معالجة {label}: {len(files)} عينة أصلية")
    
    count = len(files)
    for file in files:
        audio = np.load(os.path.join(folder, file))
        augmented_samples = augment_audio(audio)
        
        for aug_audio in augmented_samples:
            filename = f"{folder}/sample_{count:04d}.npy"
            np.save(filename, aug_audio)
            count += 1
    
    print(f"بعد التكثير: {count} عينة ✅")

print("\n✅ خلص التكثير!")