"""Flask web app: upload MRI scan, get Normal/Osteopenia/Osteoporosis
prediction with confidence score. Educational demo only."""
import os

import cv2
import numpy as np
from flask import Flask, jsonify, request
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__)
model = load_model("models/bone_model.h5")
CATEGORIES = ["Normal", "Osteopenia", "Osteoporosis"]
UPLOAD_DIR = "static"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def preprocess_image(filepath):
    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256, 256)) / 255.0
    return img.reshape(1, 256, 256, 1)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    filepath = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(filepath)
    prediction = model.predict(preprocess_image(filepath))
    pred_index = int(np.argmax(prediction))
    confidence = round(float(np.max(prediction)) * 100, 2)
    return jsonify({"prediction": CATEGORIES[pred_index],
                    "confidence_percent": confidence})


if __name__ == "__main__":
    app.run(debug=True)
