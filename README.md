# AI-Based Bone Disorder Prediction Using MRI Scans

Deep learning system that classifies MRI scans into **Normal**, **Osteopenia** and **Osteoporosis** using a custom CNN, deployed as a Flask web application with confidence-score output.

> Educational/demo project only — not a medical diagnosis tool.

## Results
- **Test accuracy: 91.1%**, with precision, recall and F1-score close to 0.90 across the three classes
- Strongest performance on Normal and Osteoporosis; some Osteopenia/Osteoporosis confusion due to overlapping radiographic features
- Flask inference returns prediction + confidence in about 1–2 seconds

## Tech Stack
Python · TensorFlow · Keras · CNN · OpenCV · Flask · Scikit-learn

## Method
- MRI images resized to 256×256, grayscale (dual-mode grayscale / pseudo-RGB supported)
- Min-max normalization to [0, 1]; augmentation: rotation (±15°), horizontal flip, zoom, brightness/contrast shifts, Gaussian noise
- Stratified split: 70% train / 15% validation / 15% test
- Custom CNN: Conv2D 32 → MaxPool → Conv2D 64 → MaxPool → Conv2D 128 → MaxPool → Dropout 0.25 → Dense 128 → Dropout 0.5 → Softmax (3 classes)
- Training: Adam (lr 0.0001), categorical crossentropy, batch size 32, up to 50 epochs, early stopping (patience 5)
- Evaluation: accuracy, precision, recall, F1-score, confusion matrix

## Project Structure
```
src/train.py     # CNN model + training pipeline
app/app.py       # Flask web app / prediction API
requirements.txt
dataset/         # MRI images in class folders: Normal, Osteopenia, Osteoporosis
models/          # Saved model (created by training)
```

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
python app/app.py
```
Then open the web page, upload an MRI scan, and get the predicted class with confidence score.

## Future Work
Grad-CAM explainability, transfer learning on larger datasets, multi-modal inputs (clinical history, lab reports), extension to fractures/tumours.
