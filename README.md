# CNN from Scratch on Fashion-MNIST

## Project Overview
This project demonstrates building a **Convolutional Neural Network (CNN) from scratch** using PyTorch, trained on the **Fashion-MNIST** dataset.  
The goal is to gain **deep practical understanding of CNNs**, experiment with **data augmentation**, and produce **visual outputs** for portfolio or internship purposes.

---

## Dataset
- **Fashion-MNIST**: 28x28 grayscale images of 10 clothing categories:
  1. T-shirt/top
  2. Trouser
  3. Pullover
  4. Dress
  5. Coat
  6. Sandal
  7. Shirt
  8. Sneaker
  9. Bag
  10. Ankle boot
- Split into:
  - **Training set:** 60,000 images  
  - **Test set:** 10,000 images
- Two experiments:
  1. **No augmentation** (original images)
  2. **With augmentation** (RandomHorizontalFlip + RandomCrop)

---

## CNN Architecture

Input: 1x28x28
Conv2d(1 → 16, kernel=3, padding=1) → ReLU
MaxPool2d(2x2)
Conv2d(16 → 32, kernel=3, padding=1) → ReLU
MaxPool2d(2x2)
Flatten
Linear(3277 → 128) → ReLU
Dropout(0.5)
Linear(128 → 10)

markdown
Copy code

**Layer Explanation:**
- **Conv2d**: Detects local features (edges, textures) from images.  
- **ReLU**: Adds non-linearity to learn complex patterns.  
- **MaxPool2d**: Reduces spatial dimensions and keeps dominant features.  
- **Flatten**: Converts 2D feature maps to 1D vector for fully connected layers.  
- **Linear**: Maps learned features to class probabilities.  
- **Dropout**: Prevents overfitting by randomly dropping neurons during training.

---

## Training Details

- **Loss function:** CrossEntropyLoss (for multi-class classification)  
- **Optimizer:** Adam  
- **Epochs:** 10  
- **Batch size:** 64  
- **Device:** CPU (runs on any machine without GPU/CUDA)  

**Experiments:**

1. **No augmentation:**  
   - Model trained on original images.  
   - Observed **faster convergence**, slightly higher test accuracy.  
   - Some overfitting may occur.

2. **With augmentation:**  
   - Model trained with RandomHorizontalFlip + RandomCrop.  
   - Introduces **variability in images**, improving generalization.  
   - Slightly slower training, sometimes slightly lower test accuracy on original test set, but more robust overall.

---

## Results

### Test Accuracy

| Experiment           | Test Accuracy |
|---------------------|---------------|
| No Augmentation      | 91.0%         |
| With Augmentation    | 88.0%         |

### Observations
- Data augmentation helps the model **generalize better**.  
- Dropout effectively reduces overfitting.  
- Confusion matrices show which classes are often confused (e.g., T-shirt vs Shirt).  
- CPU-only training works fine; no GPU required.

---

## Visualizations

- **Training curves:** loss & accuracy per epoch  
- **Confusion matrices:** for each experiment  
- All plots are saved in the `plots/` folder automatically when running `cnn_from_scratch.py`.

---

## Usage

1. **Install dependencies:**

```bash
pip install -r requirements.txt
Run the script:

bash
Copy code
python cnn_from_scratch.py
Automatically runs both experiments (with and without augmentation)

Saves plots to plots/ folder

Prints epoch-by-epoch loss and accuracy

Folder Structure
php
Copy code
cnn-from-scratch/
├── cnn_from_scratch.py       # Full CNN implementation
├── README.md                 # Project explanation
├── requirements.txt          # Dependencies
├── plots/                    # Saved training curves & confusion matrices
└── logs/                     # Optional: logs for future MLflow or metrics
Key Takeaways
Built a CNN from scratch with no prebuilt architectures.

Gained hands-on understanding of convolutions, pooling, backpropagation, and regularization.

Learned the effect of data augmentation on model generalization.

Produced a fully reproducible project suitable for internships or portfolio showcase.

Optional Improvements
Add more augmentations (rotation, scaling, color jitter)

Test different optimizers (SGD, RMSProp)

Visualize learned filters to see what the network detects

Integrate MLflow for more structured logging of experiments