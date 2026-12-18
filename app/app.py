"""Flask REST API serving bone disorder predictions from MRI images.

Run:
    python app/app.py

Predict:
    curl -X POST -F "image=@scan.jpg" http://127.0.0.1:5000/predict

Note: educational/demo project only - not a medical diagnosis tool.
"""
import io
import json
import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "bone_disorder_model.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "models", "class_names.json")
IMG_SIZE = (224, 224)

app = Flask(__name__)
_model = None
_class_names = None


def load_model():
    global _model, _class_names
    if _model is None:
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            _class_names = json.load(f)
    return _model, _class_names


def preprocess(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Send an MRI image as form field 'image'"}), 400
    model, class_names = load_model()
    image_bytes = request.files["image"].read()
    probabilities = model.predict(preprocess(image_bytes))[0]
    best = int(np.argmax(probabilities))
    return jsonify({
        "prediction": class_names[best],
        "confidence": round(float(probabilities[best]), 4),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
