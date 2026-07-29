# Pen Meets AI — Simple CNN and Optimized CNN
# Handwritten character classification on the EMNIST Balanced dataset.
# Trains two models: a basic CNN and a regularized/optimized version.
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
from tensorflow.keras import models, layers, regularizers, callbacks
from tensorflow.keras.utils import to_categorical, plot_model

OUTPUT_DIR = "outputs"
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 12 character classes from EMNIST Balanced (class indices)
SELECTED_CLASSES = [0, 1, 12, 18, 21, 23, 24, 26, 30, 42, 43, 45]


# --- Data loading ---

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

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return x_train, y_train, x_test, y_test


def split_data(x_train, y_train):
    return train_test_split(x_train, y_train, test_size=0.2, random_state=42)


# --- Model definitions ---

def create_simple_cnn(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def create_optimized_cnn(input_shape, num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape,
                      kernel_regularizer=regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu",
                      kernel_regularizer=regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(0.0001)),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


# --- Training ---

def train_simple_cnn(x_train, y_train, x_val, y_val, num_classes):
    model = create_simple_cnn(x_train.shape[1:], num_classes)
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "Simple_CNN.keras"),
        save_best_only=True, monitor="val_accuracy", mode="max"
    )
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=25, batch_size=64,
        callbacks=[checkpoint]
    )
    with open(os.path.join(OUTPUT_DIR, "history_simple_cnn.pkl"), "wb") as f:
        pickle.dump(history.history, f)
    return model, history


def lr_scheduler(epoch, lr):
    return lr if epoch < 10 else lr * 0.95


def train_optimized_cnn(x_train, y_train, x_val, y_val, num_classes):
    model = create_optimized_cnn(x_train.shape[1:], num_classes)
    checkpoint = callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "Optimized_CNN.keras"),
        save_best_only=True, monitor="val_accuracy", mode="max"
    )
    early_stopping = callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    lr_callback = callbacks.LearningRateScheduler(lr_scheduler)

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=30, batch_size=64,
        callbacks=[checkpoint, early_stopping, lr_callback]
    )
    with open(os.path.join(OUTPUT_DIR, "history_optimized_cnn.pkl"), "wb") as f:
        pickle.dump(history.history, f)
    return model, history


# --- Evaluation ---

def evaluate_model(model, x_test, y_test, selected_classes, model_name):
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_test, axis=1)

    print(f"\nClassification Report — {model_name}:")
    print(classification_report(y_true, y_pred_classes,
                                target_names=[str(c) for c in selected_classes]))

    for scale, (data, fmt) in {
        "normal": (confusion_matrix(y_true, y_pred_classes), "d"),
        "normalized": (confusion_matrix(y_true, y_pred_classes).astype("float") /
                       confusion_matrix(y_true, y_pred_classes).sum(axis=1)[:, np.newaxis], ".2f"),
    }.items():
        plt.figure(figsize=(10, 8))
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=[str(c) for c in selected_classes],
                    yticklabels=[str(c) for c in selected_classes])
        plt.title(f"Confusion Matrix — {model_name} ({scale})")
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{model_name}_confusion_{scale}.png"))
        plt.close()


def plot_training_curves(history_dict, model_name):
    for metric, ylabel in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        plt.figure(figsize=(8, 5))
        plt.plot(history_dict[metric], label=f"Training {ylabel}", color="blue")
        plt.plot(history_dict[f"val_{metric}"], label=f"Validation {ylabel}", color="orange")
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

    print("\nTraining Simple CNN...")
    model_1, history_1 = train_simple_cnn(x_train, y_train, x_val, y_val, num_classes)
    evaluate_model(model_1, x_test, y_test, SELECTED_CLASSES, "Simple_CNN")
    plot_training_curves(history_1.history, "Simple_CNN")

    print("\nTraining Optimized CNN...")
    model_2, history_2 = train_optimized_cnn(x_train, y_train, x_val, y_val, num_classes)
    evaluate_model(model_2, x_test, y_test, SELECTED_CLASSES, "Optimized_CNN")
    plot_training_curves(history_2.history, "Optimized_CNN")

    print(f"\nDone. Models saved to {MODEL_DIR}/  |  Plots saved to {OUTPUT_DIR}/")
