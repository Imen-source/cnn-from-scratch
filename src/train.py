import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

from model import SimpleCNN
from dataset import get_dataloaders
from utils import set_seed, save_checkpoint, plot_training, plot_confusion_matrix

def main():

    # Load config
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])

    # TensorBoard setup
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    log_dir = f"{cfg['paths']['logs_dir']}/{run_name}"
    writer = SummaryWriter(log_dir=log_dir)

    # Data
    train_loader, test_loader = get_dataloaders(
        cfg["dataset"]["data_dir"],
        cfg["training"]["batch_size"],
        cfg["augmentation"]["enabled"]
    )

    # Model
    model = SimpleCNN(cfg["dataset"]["num_classes"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg["training"]["learning_rate"])

    train_losses, train_accuracies = [], []

    global_step = 0

    for epoch in range(cfg["training"]["epochs"]):

        model.train()
        running_loss, correct, total = 0, 0, 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()

            # TensorBoard batch logging
            writer.add_scalar("Batch/Loss", loss.item(), global_step)
            global_step += 1

        epoch_loss = running_loss / total
        epoch_acc = correct / total

        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)

        print(f"Epoch {epoch+1} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

        # TensorBoard epoch logging
        writer.add_scalar("Epoch/Loss", epoch_loss, epoch)
        writer.add_scalar("Epoch/Accuracy", epoch_acc, epoch)
        writer.add_scalar("Epoch/LearningRate", optimizer.param_groups[0]["lr"], epoch)

        save_checkpoint(
            model,
            optimizer,
            epoch,
            f"{cfg['paths']['checkpoints_dir']}/model_epoch_{epoch}.pt"
        )

    # Evaluation
    model.eval()
    all_labels, all_preds = [], []
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu()

            all_labels.extend(labels.numpy())
            all_preds.extend(preds.numpy())

            total += labels.size(0)
            correct += (preds == labels).sum().item()

    test_acc = correct / total

    # Log test accuracy
    writer.add_scalar("Test/Accuracy", test_acc)

    plot_training(train_losses, train_accuracies, f"{cfg['paths']['plots_dir']}/training_curves.png")
    plot_confusion_matrix(all_labels, all_preds, f"{cfg['paths']['plots_dir']}/confusion_matrix.png")

    writer.close()

    print("Training complete.")
    print(f"TensorBoard logs saved to: {log_dir}")
    print(f"Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    main()
