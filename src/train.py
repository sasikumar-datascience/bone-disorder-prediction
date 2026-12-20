"""Train custom CNN: Normal / Osteopenia / Osteoporosis from MRI scans.

Dataset layout: dataset/<Normal|Osteopenia|Osteoporosis>/*.jpg
Images: 256x256 grayscale, min-max normalized to [0, 1].
Split: stratified 70% train / 15% validation / 15% test.
Reported test accuracy: 91.1%.
"""
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

IMG_SIZE = 256
CATEGORIES = ["Normal", "Osteopenia", "Osteoporosis"]


def load_data(dataset_path="dataset"):
    data, labels = [], []
    for idx, category in enumerate(CATEGORIES):
        path = os.path.join(dataset_path, category)
        for file in os.listdir(path):
            try:
                img = cv2.imread(os.path.join(path, file), cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
                data.append(img)
                labels.append(idx)
            except Exception as e:
                print(f"Skipped {file}: {e}")
    data = np.array(data).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
    labels = to_categorical(np.array(labels), num_classes=3)
    return data, labels


def split_data(data, labels):
    x_train, x_temp, y_train, y_temp = train_test_split(
        data, labels, test_size=0.3, stratify=labels, random_state=42)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    return x_train, x_val, x_test, y_train, y_val, y_test


def build_model(input_shape=(256, 256, 1), num_classes=3):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    data, labels = load_data()
    x_train, x_val, x_test, y_train, y_val, y_test = split_data(data, labels)
    model = build_model()
    model.fit(x_train, y_train, validation_data=(x_val, y_val),
              epochs=50, batch_size=32,
              callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])
    loss, accuracy = model.evaluate(x_test, y_test)
    print(f"Test accuracy: {accuracy:.4f}")
    os.makedirs("models", exist_ok=True)
    model.save("models/bone_model.h5")
