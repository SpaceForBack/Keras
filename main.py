import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from keras import layers, Input, Sequential
from keras.utils import image_dataset_from_directory
from keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score, balanced_accuracy_score

#  SETUP AND DATA
print("--- STEP 1: Data Loading ---")

# Path
base_dir = r"C:\Users\SpaceOn\Desktop\Studia Projekty itp\Algorytmy\Keras\BrainTumorDataset"
train_dir = os.path.join(base_dir, 'train')
test_dir = os.path.join(base_dir, 'test')

# Constants
IMG_SIZE = (256, 256)
BATCH_SIZE = 32
EPOCHS = 15

# Datasets
train_ds, val_ds = image_dataset_from_directory(
    train_dir,
    validation_split=0.2,
    subset='both',
    seed=1410,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Test dataset
test_ds = image_dataset_from_directory(
    test_dir,
    seed=1410,
    shuffle=False, 
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

class_names = train_ds.class_names
print(f"Classes: {class_names}")

# BALANCE CHECK

print("\n--- STEP 2: Balance Check ---")

def get_class_counts(directory):
    counts = {}
    for cls in class_names:
        cls_path = os.path.join(directory, cls)
        counts[cls] = len(os.listdir(cls_path)) if os.path.exists(cls_path) else 0
    return counts

counts = get_class_counts(train_dir)
total_files = sum(counts.values())
ratios = {k: v/total_files for k, v in counts.items()}

print(f"Counts: {counts}")
print(f"Ratios: {ratios}")

if any(r < 0.4 for r in ratios.values()):
    print("STATUS: Imbalanced dataset. Primary metric: RECALL")
else:
    print("STATUS: Balanced dataset. Primary metric: ACCURACY")


# MODEL ARCHITECTURE

print("\n--- STEP 3: Training 3 Architectures ---")

def train_model(model, name):
    print(f"\nTraining: {name}...")
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy', 'recall'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    
    history = model.fit(
        train_ds, 
        validation_data=val_ds, 
        epochs=EPOCHS, 
        callbacks=[early_stop], 
        verbose=1
    )
    return history

# arch A
model_a = Sequential([
    Input(shape=(256, 256, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(2, activation='softmax')
], name="Shallow_CNN")

# arch B
model_b = Sequential([
    Input(shape=(256, 256, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(2, activation='softmax')
], name="Standard_CNN")

# arch C
model_c = Sequential([
    Input(shape=(256, 256, 3)),
    layers.Rescaling(1./255),
    
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(2, activation='softmax')
], name="Deep_CNN")

# Train all models
models_dict = {'Model A': model_a, 'Model B': model_b, 'Model C': model_c}
histories = {}

for name, model in models_dict.items():
    histories[name] = train_model(model, name)

plt.figure(figsize=(14, 5))

# Accuracy
plt.subplot(1, 2, 1)
for name, history in histories.items():
    plt.plot(history.history['val_accuracy'], label=f'{name} Val Acc')
plt.title('Validation Accuracy Comparison')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1, 2, 2)
for name, history in histories.items():
    plt.plot(history.history['val_loss'], label=f'{name} Val Loss')
plt.title('Validation Loss Comparison')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()

# SELECTION
best_name = max(histories, key=lambda k: histories[k].history['val_accuracy'][-1])
best_model = models_dict[best_name]
print(f"\n--- Best Model Selected: {best_name} ---")

# TEST SET

print("\n--- STEP 5: Final Evaluation ---")

# Predictions
y_true = []
y_pred_probs = []

for images, labels in test_ds:
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    preds = best_model.predict(images, verbose=0)
    y_pred_probs.extend(preds)

y_true = np.array(y_true)
y_pred = np.argmax(y_pred_probs, axis=1)

# Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title(f'Confusion Matrix ({best_name})')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Calculate 
acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='weighted')
rec = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')
bac = balanced_accuracy_score(y_true, y_pred)

print("\n=== FINAL REPORT ===")
print(f"Architecture:      {best_name}")
print(f"Accuracy:          {acc:.4f}")
print(f"Precision:         {prec:.4f}")
print(f"Recall:            {rec:.4f}")
print(f"F1-Score:          {f1:.4f}")
print(f"Balanced Accuracy: {bac:.4f}")