# cnn_from_scratch.py (Safe CPU version, saves plots)
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# -----------------------------
# 1. Setup (Force CPU, Safe)
# -----------------------------
DEVICE = torch.device("cpu")  # Force CPU to avoid GPU hang
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)
PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# -----------------------------
# 2. Data (Safe, With and Without Augmentation)
# -----------------------------
transform_basic = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_augmented = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(28, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset_basic = datasets.FashionMNIST(root='data', train=True, download=True, transform=transform_basic)
train_dataset_aug = datasets.FashionMNIST(root='data', train=True, download=True, transform=transform_augmented)
test_dataset = datasets.FashionMNIST(root='data', train=False, download=True, transform=transform_basic)

train_loader_basic = DataLoader(train_dataset_basic, batch_size=BATCH_SIZE, shuffle=True)
train_loader_aug = DataLoader(train_dataset_aug, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# -----------------------------
# 3. CNN Model
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# -----------------------------
# 4. Training & Evaluation Functions
# -----------------------------
def train_model(model, train_loader, criterion, optimizer, epochs=EPOCHS):
    model.to(DEVICE)
    train_losses, train_accuracies = [], []

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        model.train()
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.4f}")
    
    return train_losses, train_accuracies

def evaluate_model(model, test_loader, save_name="confusion_matrix.png"):
    model.to(DEVICE)
    model.eval()
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
    
    acc = correct / total
    print(f"Test Accuracy: {acc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(PLOT_DIR, save_name))
    plt.close()
    
    return acc, cm

def plot_training_curves(losses, accuracies, save_name="training_curves.png"):
    plt.figure()
    plt.plot(losses, label="Loss")
    plt.plot(accuracies, label="Accuracy")
    plt.title("Training Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.legend()
    plt.savefig(os.path.join(PLOT_DIR, save_name))
    plt.close()

# -----------------------------
# 5. Run Experiments
# -----------------------------
# Experiment 1: No augmentation
print("=== Training with no augmentation ===")
model_basic = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_basic.parameters(), lr=LEARNING_RATE)

loss_basic, acc_basic = train_model(model_basic, train_loader_basic, criterion, optimizer)
acc_test_basic, _ = evaluate_model(model_basic, test_loader, save_name="cm_no_aug.png")
plot_training_curves(loss_basic, acc_basic, save_name="train_curves_no_aug.png")

# Experiment 2: With augmentation
print("=== Training with augmentation ===")
model_aug = SimpleCNN()
optimizer = optim.Adam(model_aug.parameters(), lr=LEARNING_RATE)

loss_aug, acc_aug = train_model(model_aug, train_loader_aug, criterion, optimizer)
acc_test_aug, _ = evaluate_model(model_aug, test_loader, save_name="cm_aug.png")
plot_training_curves(loss_aug, acc_aug, save_name="train_curves_aug.png")

print("All plots saved in 'plots/' folder. ✅")
