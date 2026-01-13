# CNN from Scratch on Fashion-MNIST

A complete **machine learning engineering project** demonstrating how to build, train, evaluate, and deploy a Convolutional Neural Network (CNN) using PyTorch on the Fashion‑MNIST dataset.

This repository goes beyond simple model training and includes:

* Reproducible training pipeline (CLI)
* Experiment tracking
* Evaluation & visualization
* REST API inference (FastAPI)
* Docker-ready deployment setup

---

## Project Overview

This project demonstrates building a **CNN from scratch** using PyTorch, trained on the **Fashion‑MNIST** dataset.

Goals:

* Deep practical understanding of CNNs
* Compare training **with vs without data augmentation**
* Apply ML engineering best practices (reproducibility, evaluation, modularity)
* Serve the trained model via a **REST API**
* Prepare a clean project suitable for **internships & portfolio**

---

## Dataset

* **Fashion‑MNIST**: 28×28 grayscale images of 10 clothing categories:

  1. T‑shirt/top
  2. Trouser
  3. Pullover
  4. Dress
  5. Coat
  6. Sandal
  7. Shirt
  8. Sneaker
  9. Bag
  10. Ankle boot

* Split:

  * Training: 60,000 images
  * Test: 10,000 images

* Two experiments:

  1. **No augmentation** (original images)
  2. **With augmentation** (RandomHorizontalFlip + RandomCrop)

---

## CNN Architecture

```
Input: 1 × 28 × 28

Conv2d(1 → 16, kernel=3, padding=1)
ReLU
MaxPool2d(2×2)

Conv2d(16 → 32, kernel=3, padding=1)
ReLU
MaxPool2d(2×2)

Flatten
Linear(32768 → 128)
ReLU
Dropout(0.5)
Linear(128 → 10)
```

### Layer Explanation

* **Conv2d** – extracts local spatial features (edges, textures, shapes)
* **ReLU** – introduces non‑linearity
* **MaxPool2d** – reduces spatial size & keeps dominant features
* **Flatten** – converts feature maps to vectors
* **Linear** – classifies features
* **Dropout** – regularization to reduce overfitting

---

## Training Details

* Loss: `CrossEntropyLoss`
* Optimizer: `Adam`
* Epochs: 10
* Batch size: 64
* Device: CPU (GPU optional)
* Seeds fixed for reproducibility

### Experiments

**1. No augmentation**

* Faster convergence
* Slightly higher test accuracy
* More risk of overfitting

**2. With augmentation**

* Better generalization
* Slightly slower training
* More robust to real‑world variations

---

## Results

| Experiment        | Test Accuracy |
| ----------------- | ------------- |
| No augmentation   | 91.0%         |
| With augmentation | 88.0%         |

### Observations

* Augmentation improves generalization
* Dropout reduces overfitting
* Some confusion between similar classes (T‑shirt vs Shirt)
* CPU‑only training is sufficient

---

## Visualizations

Automatically generated:

* Training loss & accuracy curves
* Confusion matrices

Saved in:

```
plots/
```

---

## ML Engineering Features

* Modular training pipeline
* CLI arguments for training & evaluation
* Deterministic runs (seed control)
* Experiment folders
* Metrics logging
* Model serialization (`.pt`)
* FastAPI inference server

---

## REST API Inference (FastAPI)

A trained model can be served using FastAPI.

Example endpoint:

```
POST /predict
```

Input: image file (28×28 grayscale)

Output:

```json
{
  "class": "Sneaker",
  "confidence": 0.97
}
```

---

## Docker Support

The project includes a Dockerfile for containerized inference.

> ⚠️ Note (Windows users): Docker requires Docker Desktop + WSL2 correctly configured. If Docker is not working locally, the project can still be cloned and run normally, or built on another machine/server.

Once Docker is available:

```
docker build -t cnn-api .
docker run -p 8000:8000 cnn-api
```

---

## Installation

```
pip install -r requirements.txt
```

---

## Usage

### Train model

```
python train.py --epochs 10 --batch-size 64 --augmentation true
```

### Evaluate model

```
python evaluate.py --model checkpoints/model.pt
```

### Run API

```
uvicorn api:app --host 0.0.0.0 --port 8000
```

---

## Folder Structure

```
cnn-from-scratch/
│
├── src/                    # Model, dataset, training code
├── scripts/                # CLI scripts
├── api.py                  # FastAPI app
├── Dockerfile              # Container definition
├── requirements.txt
├── README.md
├── plots/                  # Training curves & confusion matrices
├── experiments/            # Saved runs & configs
├── checkpoints/            # Trained models
└── logs/
```

---

## Key Takeaways

* Implemented CNN from scratch
* Understood convolutions, pooling, backpropagation & regularization
* Compared augmentation strategies
* Built reproducible training pipeline
* Deployed model via REST API
* Prepared Docker‑ready inference system

This project reflects **real‑world ML engineering practices**, not just academic training.

---

## Optional Improvements

* Add more augmentations (rotation, CutMix, color jitter)
* Try other optimizers (SGD, RMSProp)
* Hyperparameter tuning
* Visualize learned filters
* Add MLflow or Weights & Biases tracking
* Add CI (GitHub Actions) for testing & linting

---

## Author

Imen Fer

Machine Learning / AI Student

---

If you are a recruiter or reviewer: this project is designed to demonstrate both **deep learning fundamentals** and **production‑oriented ML system design**.
