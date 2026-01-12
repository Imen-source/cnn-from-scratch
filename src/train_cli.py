# src/train_cli.py

import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
import json
import subprocess

from src.model import SimpleCNN
from src.dataset import get_dataloaders
from src.utils import set_seed, save_checkpoint, plot_training, plot_confusion_matrix

# -----------------------------
# 1️⃣ CLI Argument Parsing
# -----------------------------
parser = argparse.ArgumentParser(description="Train CNN with CLI interface")
parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config YAML')
parser.add_argument('--epochs', type=int, help='Override number of epochs')
parser.add_argument('--lr', type=float, help='Override learning rate')
args = parser.parse_args()

# -----------------------------
# 2️⃣ Load Config
# -----------------------------
with open(args.config) as f:
    cfg = yaml.safe_load(f)

# Override config if CLI args provided
if args.epochs is not None:
    cfg['training']['epochs'] = args.epochs
if args.lr is not None:
    cfg['training']['learning_rate'] = args.lr

# -----------------------------
# 3️⃣ Setup
# -----------------------------
set_seed(cfg['seed'])
device = torch.device(cfg['device'])
train_loader, test_loader = get_dataloaders(
    cfg['dataset']['data_dir'],
    cfg['training']['batch_size'],
    cfg['augmentation']['enabled']
)

# -----------------------------
# 4️⃣ Model, Loss, Optimizer
# -----------------------------
model = SimpleCNN(cfg['dataset']['num_classes']).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])

# -----------------------------
# 5️⃣ Training Loop
# -----------------------------
train_losses, train_accuracies = [], []
for epoch in range(cfg['training']['epochs']):
    model.train()
    running_loss, correct, total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)

    print(f"Epoch {epoch+1}/{cfg['training']['epochs']} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

    # Save checkpoint each epoch
    save_checkpoint(model, optimizer, epoch, f"{cfg['paths']['checkpoints_dir']}/model_epoch_{epoch}.pt")

# -----------------------------
# 6️⃣ Evaluation
# -----------------------------
model.eval()
all_labels, all_preds = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(1).cpu()
        all_labels.extend(labels.numpy())
        all_preds.extend(preds.numpy())

test_acc = sum([p==l for p,l in zip(all_preds, all_labels)]) / len(all_labels)

# -----------------------------
# 7️⃣ Plot training & confusion matrix
# -----------------------------
plot_training(train_losses, train_accuracies, f"{cfg['paths']['plots_dir']}/training_curves.png")
plot_confusion_matrix(all_labels, all_preds, f"{cfg['paths']['plots_dir']}/confusion_matrix.png")

# -----------------------------
# 8️⃣ Experiment Metadata Tracking
# -----------------------------
exp_data = {
    'timestamp': datetime.now().isoformat(),
    'epochs': cfg['training']['epochs'],
    'learning_rate': cfg['training']['learning_rate'],
    'batch_size': cfg['training']['batch_size'],
    'accuracy': test_acc,
    'git_commit': subprocess.getoutput('git rev-parse HEAD'),
    'dataset_version': 'FashionMNIST v1.0'
}

# Save metadata JSON
metadata_path = f"{cfg['paths']['logs_dir']}/exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
with open(metadata_path, 'w') as f:
    json.dump(exp_data, f, indent=4)

print(f"Experiment metadata saved to: {metadata_path}")
print(f"Test Accuracy: {test_acc:.4f}")

# -----------------------------
# Usage examples
# -----------------------------
# python src/train_cli.py --config configs/config.yaml
# python src/train_cli.py --epochs 20 --lr 0.0005
