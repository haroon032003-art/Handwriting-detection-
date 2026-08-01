import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, RandomRotation, RandomZoom, RandomTranslation
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ============ STEP 1: PATHS ============
base_path = r"D:\kaggle_datasets\datasets\crawford\emnist\versions\3"
train_csv = os.path.join(base_path, "emnist-balanced-train.csv")
test_csv  = os.path.join(base_path, "emnist-balanced-test.csv")
mapping_path = os.path.join(base_path, "emnist-balanced-mapping.txt")

# ============ STEP 2: MAPPING ============
mapping = {}
with open(mapping_path, 'r') as f:
    for line in f:
        label, ascii_code = line.strip().split()
        mapping[int(label)] = chr(int(ascii_code))

print("Total classes:", len(mapping))

# ============ STEP 3: CSV LOAD ============
print("Loading CSVs...")
train_df = pd.read_csv(train_csv, header=None)
test_df  = pd.read_csv(test_csv, header=None)

y_train = train_df.iloc[:, 0].values
X_train_raw = train_df.iloc[:, 1:].values
y_test = test_df.iloc[:, 0].values
X_test_raw = test_df.iloc[:, 1:].values

# ============ STEP 4: FIX ORIENTATION ============
def fix_orientation(pixel_values):
    images = pixel_values.reshape(-1, 28, 28)
    return np.array([np.rot90(np.fliplr(img), k=-1) for img in images])

X_train = fix_orientation(X_train_raw)
X_test  = fix_orientation(X_test_raw)

# ============ STEP 5: NORMALIZE + RESHAPE ============
X_train_final = (X_train.astype('float32') / 255.0).reshape(-1, 28, 28, 1)
X_test_final  = (X_test.astype('float32') / 255.0).reshape(-1, 28, 28, 1)

num_classes = len(mapping)
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat  = to_categorical(y_test, num_classes)

# ============ STEP 6: TRAIN/VAL SPLIT ============
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_final, y_train_cat, test_size=0.1, random_state=42
)

# ============ STEP 7: DATA AUGMENTATION (naya tareeqa - layers ke tor pe) ============
data_augmentation = Sequential([
    RandomRotation(0.06),
    RandomZoom(0.1),
    RandomTranslation(0.1, 0.1),
])

# ============ STEP 8: CNN MODEL (augmentation built-in) ============
model = Sequential([
    data_augmentation,
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(28, 28, 1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.4),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ============ STEP 9: TRAINING (normal fit, generator nahi chahiye) ============
early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=128,
    callbacks=[early_stop]
)

# ============ STEP 10: EVALUATION ============
test_loss, test_acc = model.evaluate(X_test_final, y_test_cat)
print(f"Test Accuracy: {test_acc*100:.2f}%")

# ============ STEP 11: GRAPHS ============
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend(); plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend(); plt.title('Loss')
plt.savefig('augmented_graphs.png')

# ============ STEP 12: SAVE MODEL ============
model.save('emnist_augmented_model.keras')
print("Model saved!")