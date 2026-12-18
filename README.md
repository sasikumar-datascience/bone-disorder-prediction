# Bone Disorder Prediction Application

Deep learning application that classifies bone disorders from MRI scans using computer vision, served through a Flask REST API.

> Educational/demo project only — not a medical diagnosis tool.

## Tech Stack
Python · TensorFlow · Keras · CNN · Image Processing · Flask

## What it does
- Loads MRI images organised in class folders and applies augmentation (flip, rotation) and rescaling
- Trains a CNN classifier (3 convolution blocks + dense layers with dropout)
- Saves the trained model and class names
- Serves real-time predictions through a Flask REST API (`POST /predict`)

## Project Structure
```
src/train.py     # CNN training pipeline
app/app.py       # Flask REST API for predictions
requirements.txt
data/train/<class_name>/        # Training MRI images (add your dataset)
data/validation/<class_name>/   # Validation MRI images
models/          # Saved model + class_names.json (created by training)
```

## How to Run
```bash
pip install -r requirements.txt
# Add MRI images under data/train and data/validation, one folder per class
python src/train.py
python app/app.py
curl -X POST -F "image=@scan.jpg" http://127.0.0.1:5000/predict
```

## My Contribution
End-to-end development: data preparation, image preprocessing, CNN model training and evaluation, and Flask API deployment.
