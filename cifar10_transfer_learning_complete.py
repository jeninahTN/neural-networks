"""
Faster CIFAR-10 Transfer Learning (Group 3) - optimized script
- Uses tf.data pipeline, MobileNetV2 at 96x96, caching + prefetch, optional mixed precision.
- Faster to train while keeping quality high.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications, callbacks, optimizers
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- Config ----------------
OUT_DIR = "outputs_fast"
os.makedirs(OUT_DIR, exist_ok=True)

# Use mixed precision if available (speeds up on modern NVIDIA GPUs)
USE_MIXED_PRECISION = True
if USE_MIXED_PRECISION:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled.")
    except Exception as e:
        print("Mixed precision not available:", e)
        USE_MIXED_PRECISION = False

# Use AUTOTUNE for data pipeline
AUTOTUNE = tf.data.AUTOTUNE

# model/input config
IMG_SIZE = 96            # much faster than 224 and still works well with MobileNetV2
BATCH_SIZE = 128         # increase if GPU memory allows
EPOCHS = 8               # quick runs; increase if you have time
MODEL_CHOICE = "MobileNetV2"  # MobileNetV2 recommended for speed

# ---------------- Load data ----------------
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train = y_train.ravel()
y_test = y_test.ravel()
class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']

# quick train/val split
VAL_SIZE = 5000
x_val = x_train[:VAL_SIZE]
y_val = y_train[:VAL_SIZE]
x_train = x_train[VAL_SIZE:]
y_train = y_train[VAL_SIZE:]
print("Train:", x_train.shape, "Val:", x_val.shape, "Test:", x_test.shape)

# ---------------- TF-data pipeline (fast) ----------------
def preprocess_image(image, label):
    # cast -> resize -> normalize to [0,1]
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return image, label

def make_dataset(images, labels, shuffle=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=5000)
    ds = ds.map(preprocess_image, num_parallel_calls=AUTOTUNE)
    if augment:
        def augment_fn(image, label):
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, 0.1)
            image = tf.image.random_translation(image, 0.1, 0.1) if hasattr(tf.image, "random_translation") else image
            # small random zoom via resize
            return image, label
        ds = ds.map(augment_fn, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.cache()        # cache in memory (fits for CIFAR scale)
    ds = ds.prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(x_train, y_train, shuffle=True, augment=True)
val_ds   = make_dataset(x_val, y_val, shuffle=False, augment=False)
test_ds  = make_dataset(x_test, y_test, shuffle=False, augment=False)

# ---------------- Build model (MobileNetV2 head) ----------------
def build_model(model_choice="MobileNetV2", num_classes=10):
    base_input = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    # use application preprocess_input compatible with chosen model
    if model_choice == "MobileNetV2":
        x = applications.mobilenet_v2.preprocess_input(base_input)            # uses scaling to [-1,1]
        base = applications.MobileNetV2(weights="imagenet", include_top=False, input_tensor=x, pooling=None)
    elif model_choice == "ResNet50":
        x = applications.resnet50.preprocess_input(base_input)
        base = applications.ResNet50(weights="imagenet", include_top=False, input_tensor=x)
    else:
        x = applications.vgg16.preprocess_input(base_input)
        base = applications.VGG16(weights="imagenet", include_top=False, input_tensor=x)

    base.trainable = False  # freeze base for the initial training
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)  
    # explicit dtype float32 for final logits when using mixed precision
    model = keras.Model(inputs=base_input, outputs=outputs)
    return model, base

model, base_model = build_model(MODEL_CHOICE)
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ---------------- Callbacks ----------------
cb = [
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
]

# ---------------- Train (transfer head only) ----------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=cb,
    verbose=1
)

# ---------------- Evaluate ----------------
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"\nTest accuracy: {test_acc*100:.2f}%, Test loss: {test_loss:.4f}")

# Predictions & confusion matrix (works on entire test set)
y_pred_probs = model.predict(test_ds, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = y_test  # unbatched labels retained earlier

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9,7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
plt.title(f"{MODEL_CHOICE} - Confusion Matrix (Test)")
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=200)
plt.close()

# ---------------- Optional: Fine-tune top layers ----------------
def fine_tune(model, base_model, unfreeze_from=-30, lr=1e-5, epochs=4):
    # Unfreeze last N layers of base_model
    base_model.trainable = True
    for layer in base_model.layers[:unfreeze_from]:
        layer.trainable = False
    for layer in base_model.layers[unfreeze_from:]:
        layer.trainable = True
    model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    f_history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cb, verbose=1)
    return f_history

# Keep this optional; enables small extra gains if you have GPU time
fine_tune_flag = True
if fine_tune_flag:
    print("Starting fine-tuning (small LR)...")
    ft_history = fine_tune(model, base_model, unfreeze_from=-30, lr=1e-5, epochs=4)
    # re-evaluate
    test_loss_ft, test_acc_ft = model.evaluate(test_ds, verbose=1)
    print(f"Post-finetune test acc: {test_acc_ft*100:.2f}%")

# ---------------- Save model & plots ----------------
model.save(os.path.join(OUT_DIR, "transfer_model_fast.h5"))

# Plot training history
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(history.history.get("accuracy", []), label="train")
plt.plot(history.history.get("val_accuracy", []), label="val")
plt.title("Accuracy")
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history.get("loss", []), label="train")
plt.plot(history.history.get("val_loss", []), label="val")
plt.title("Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_history.png"), dpi=200)
plt.close()

# Save some sample predictions
import itertools
samples = x_test[:20]
samples_preproc = tf.image.resize(samples.astype("float32")/255.0, (IMG_SIZE, IMG_SIZE)).numpy()
preds = model.predict(samples_preproc)
pred_labels = np.argmax(preds, axis=1)

plt.figure(figsize=(12,6))
for i in range(20):
    ax = plt.subplot(4,5,i+1)
    ax.imshow(samples[i].astype("uint8"))
    ax.set_title(f"P:{class_names[pred_labels[i]]}\nT:{class_names[y_test[i]]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "sample_predictions.png"), dpi=200)
plt.close()

print("Outputs saved to:", OUT_DIR)
