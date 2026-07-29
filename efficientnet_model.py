# Pen Meets AI — EfficientNetB0 with Transfer Learning
# Classifies handwritten characters from EMNIST Balanced using EfficientNetB0.
# Two-phase training: frozen base → fine-tuning with a lower learning rate.
# Run this script from the repo root. Outputs are saved to outputs/.

import os
import pickle

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

OUTPUT_DIR = "outputs"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SELECTED_CLASSES = [0, 1, 12, 18, 21, 23, 24, 26, 30, 42, 43, 45]


# --- Data loading ---
# EfficientNetB0 expects RGB input, so images are resized to 32x32 and repeated across 3 channels.

def load_emnist(selected_classes: list):
    dataset = tfds.builder("emnist/balanced")
    dataset.download_and_prepare()
    train_data = dataset.as_dataset(split="train", batch_size=-1)
    test_data = dataset.as_dataset(split="test", batch_size=-1)

    x_train = train_data["image"].numpy().astype("float32") / 255.0
    x_test = test_data["image"].numpy().astype("float32") / 255.0
    y_train = train_data["label"].numpy()
    y_test = test_data["label"].numpy()

    train_mask = np.isin(y_train, selected_classes)
    test_mask = np.isin(y_test, selected_classes)
    x_train, y_train = x_train[train_mask], y_train[train_mask]
    x_test, y_test = x_test[test_mask], y_test[test_mask]

    label_map = {original: idx for idx, original in enumerate(selected_classes)}
    y_train = np.array([label_map[l] for l in y_train])
    y_test = np.array([label_map[l] for l in y_test])

    num_classes = len(selected_classes)
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    # Resize to 32x32 and convert grayscale to 3-channel
    x_train = tf.image.resize(x_train, (32, 32)).numpy()
    x_test = tf.image.resize(x_test, (32, 32)).numpy()
    x_train = np.repeat(x_train, 3, axis=-1)
    x_test = np.repeat(x_test, 3, axis=-1)

    return x_train, y_train, x_test, y_test


def split_data(x_train, y_train):
    return train_test_split(x_train, y_train, test_size=0.2, random_state=42)


# --- Model ---

def build_efficientnet(input_shape, num_classes):
    base_model = EfficientNetB0(
        include_top=False, weights="imagenet", input_shape=input_shape
    )
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(0.0001))(x)
    predictions = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    return model, base_model


# --- Training ---

def train(x_train, y_train, x_val, y_val, num_classes):
    input_shape = (32, 32, 3)
    model, base_model = build_efficientnet(input_shape, num_classes)

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        fill_mode="nearest",
    )
    train_generator = datagen.flow(x_train, y_train, batch_size=64)

    early_stopping = EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True)
    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_DIR, "EfficientNet.keras"),
        save_best_only=True, monitor="val_accuracy", mode="max"
    )
    lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6)

    # Phase 1: frozen base
    model.compile(optimizer=AdamW(learning_rate=1e-4),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(
        train_generator,
        validation_data=(x_val, y_val),
        epochs=25,
        callbacks=[early_stopping, checkpoint, lr_scheduler],
    )

    # Phase 2: fine-tune the full model
    base_model.trainable = True
    model.compile(optimizer=AdamW(learning_rate=1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    history_finetune = model.fit(
        train_generator,
        validation_data=(x_val, y_val),
        epochs=20,
        callbacks=[early_stopping, checkpoint, lr_scheduler],
    )

    with open(os.path.join(OUTPUT_DIR, "history_efficientnet.pkl"), "wb") as f:
        pickle.dump(
            {"base_training": history.history, "fine_tuning": history_finetune.history}, f
        )

    return model, history, history_finetune


# --- Evaluation ---

def evaluate_model(model, x_test, y_test, selected_classes, model_name="EfficientNet"):
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print(f"\nClassification Report — {model_name}:")
    print(classification_report(y_true, y_pred_classes,
                                target_names=[str(c) for c in selected_classes]))

    cm = confusion_matrix(y_true, y_pred_classes)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    for data, fmt, scale in [(cm, "d", "normal"), (cm_norm, ".2f", "normalized")]:
        plt.figure(figsize=(10, 8))
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=[str(c) for c in selected_classes],
                    yticklabels=[str(c) for c in selected_classes])
        plt.title(f"Confusion Matrix — {model_name} ({scale})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_confusion_{scale}.png"))
        plt.close()


def plot_combined_curves(history, history_finetune, model_name="EfficientNet"):
    n_base = len(history.history["loss"])

    for metric, ylabel in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        combined = history.history[metric] + history_finetune.history[metric]
        combined_val = history.history[f"val_{metric}"] + history_finetune.history[f"val_{metric}"]
        epochs = range(1, len(combined) + 1)

        plt.figure(figsize=(8, 5))
        plt.plot(list(epochs)[:n_base], combined[:n_base],
                 label=f"Base training", color="blue", linestyle="--")
        plt.plot(list(epochs)[:n_base], combined_val[:n_base],
                 label=f"Base validation", color="orange", linestyle="--")
        plt.plot(list(epochs)[n_base:], combined[n_base:],
                 label=f"Fine-tuning", color="blue")
        plt.plot(list(epochs)[n_base:], combined_val[n_base:],
                 label=f"Fine-tuning validation", color="orange")
        plt.axvline(x=n_base, color="gray", linestyle=":", label="Fine-tuning start")
        plt.title(f"{ylabel} Curves — {model_name}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_{metric}_curve.png"))
        plt.close()


# --- Main ---

if __name__ == "__main__":
    print("Loading EMNIST dataset...")
    x_train, y_train, x_test, y_test = load_emnist(SELECTED_CLASSES)
    x_train, x_val, y_train, y_val = split_data(x_train, y_train)
    num_classes = len(SELECTED_CLASSES)

    print("\nTraining EfficientNetB0...")
    model, history, history_finetune = train(x_train, y_train, x_val, y_val, num_classes)

    evaluate_model(model, x_test, y_test, SELECTED_CLASSES)
    plot_combined_curves(history, history_finetune)

    print(f"\nDone. Model saved to {MODEL_DIR}/  |  Plots saved to {OUTPUT_DIR}/")
