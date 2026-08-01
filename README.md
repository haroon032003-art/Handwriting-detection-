# Handwritten Character Recognition (EMNIST + CNN)

A CNN-based image classifier that recognizes handwritten digits and letters (0-9, A-Z, and a subset of lowercase letters) from real photos of handwriting, trained on the EMNIST Balanced dataset — with a simple web interface for trying it out.

## Overview

This project takes a photo of a single handwritten character (digit or letter) and predicts what it is, using a Convolutional Neural Network trained on real human handwriting samples. It includes a full image preprocessing pipeline that handles real-world photo conditions — camera rotation (EXIF metadata), uneven lighting, background noise, and varying paper/lighting conditions — not just clean, pre-formatted dataset images. A lightweight Flask web app lets you upload a photo in the browser and see the prediction instantly.

**Final Test Accuracy: 88.40%** on the EMNIST Balanced dataset (47 classes).

## Features

- CNN trained on real handwriting (EMNIST Balanced, 47 classes)
- Real-world image preprocessing: EXIF-aware rotation fix, Otsu thresholding, noise removal, MNIST-style centering
- Simple Flask web interface — upload a photo, get an instant prediction with confidence score

## Why This Project Exists

The initial plan was to train on a synthetic/font-rendered character dataset. That model reached 97.8% accuracy on its own test set — but completely failed on a real handwritten photo (14% confidence, wrong prediction). This exposed a critical lesson in ML: **high accuracy on a dataset doesn't guarantee real-world performance if the training distribution doesn't match reality.**

This led to switching to EMNIST — a dataset of real human handwriting samples derived from the NIST Special Database 19 — and rebuilding the pipeline around real-world usability.

## The Journey (Debugging Highlights)

This project involved solving several non-obvious, real-world ML engineering problems:

1. **Synthetic vs. real data mismatch** — A model trained on computer-rendered fonts didn't generalize to real handwriting at all, motivating the switch to EMNIST.
2. **"Dead network" bug** — A deeper 3-layer CNN got completely stuck during training (loss frozen exactly at `ln(47) ≈ 3.85`, i.e., random guessing). Root cause: aggressive pooling collapsed the 28x28 image to 1x1 spatial resolution, combined with the network dying under ReLU activations. Fixed with `padding='same'`, reduced pooling, and `BatchNormalization`.
3. **EMNIST orientation bug** — EMNIST images are stored rotated and mirrored. An incorrect fix (`transpose` only) silently corrupted training on a later run, tanking accuracy to 10%. Root cause was isolated and corrected using `np.rot90(np.fliplr(img))`.
4. **Real-world image preprocessing** — Phone photos needed: EXIF-aware rotation correction, Otsu thresholding (auto-adjusts to lighting), connected-component-based noise removal, and MNIST/EMNIST-style aspect-ratio-preserving resize + centering.
5. **Ensembling & data augmentation** — Experimented with 3-model ensembles and Keras `RandomRotation`/`RandomZoom`/`RandomTranslation` augmentation layers to improve robustness to real handwriting variation (slant, size, stroke thickness).

## Model Architecture

```
Input (28x28x1)
→ Data Augmentation (RandomRotation, RandomZoom, RandomTranslation) [training only]
→ Conv2D(32) → BatchNorm → MaxPool
→ Conv2D(64) → BatchNorm → MaxPool
→ Conv2D(128) → BatchNorm
→ Flatten → Dense(256) → Dropout(0.4) → Dense(47, softmax)
```

~1.7M parameters, trained with Adam optimizer, categorical cross-entropy loss, and early stopping.

## Dataset

[EMNIST Balanced](https://www.kaggle.com/datasets/crawford/emnist) — 47 balanced classes (digits 0-9, uppercase A-Z, and a subset of lowercase letters that are visually distinct from their uppercase form). 112,800 training images, 18,800 test images, all 28x28 grayscale.

## Known Limitations

- **Single-character recognition only** — this model classifies one character per image. Full word/sentence recognition requires either character segmentation (which struggles with cursive/connected letters) or a sequence model (CRNN+CTC), which is a natural next step.
- **Ambiguous character classes** — some characters are inherently visually ambiguous even for humans (e.g., `l`/`1`/`I`, `o`/`O`/`0`), and EMNIST itself merges several such classes. Misclassifications on these specific characters reflect dataset design, not just model error.
- **Unusual handwriting styles** (e.g., heavy cursive flourishes) that fall outside typical EMNIST samples can reduce accuracy, since the model generalizes based on what it saw during training.

## Setup

```bash
pip install tensorflow kagglehub pandas numpy matplotlib scikit-learn opencv-python kaggle flask
```

## Usage

**1. Download the dataset:**
```bash
python Data_and_graphs/Download.py
```

**2. Train the model:**
```bash
python Train_augmented.py
```

**3. Run the web app:**
```bash
python app.py
```
Then open `http://127.0.0.1:5000` in your browser, upload a photo of a handwritten character, and view the prediction.

**Alternatively, predict from the command line:**
```bash
python Augm_pred.py
```
(Update the image path inside the script to point to your own photo.)

## Project Structure

```
handwriting detection/
├── app.py                          # Flask web app (upload + predict interface)
├── Augm_pred.py                    # Command-line prediction script
├── Train_augmented.py              # Full training pipeline (data loading, CNN, augmentation)
├── README.md
├── Data_and_graphs/
│   ├── Download.py                 # Downloads EMNIST dataset via kagglehub
│   ├── augmented_graphs.png        # Training accuracy/loss curves
│   └── emnist_augmented_model.keras # Trained model (88.40% test accuracy)
├── static/
│   └── uploads/                    # Uploaded/sample test images
└── templates/
    └── index.html                  # Web app front-end
```

## Future Improvements

- CRNN + CTC model for full-word/sentence recognition without manual segmentation
- Expanded training data with more real (non-EMNIST) handwriting samples for greater style diversity
- Deploy the web app publicly (e.g., Render, Railway, or PythonAnywhere) instead of running locally

## Acknowledgements

- [EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset) — Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). EMNIST: an extension of MNIST to handwritten letters.
