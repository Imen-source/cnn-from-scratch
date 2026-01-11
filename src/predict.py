import torch
from PIL import Image
from torchvision import transforms
from model import SimpleCNN

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def load_model(checkpoint_path):
    model = SimpleCNN()
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model

def predict(image_path, model):
    img = Image.open(image_path).convert("L")
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        pred = output.argmax(1).item()

    return pred

if __name__ == "__main__":
    model = load_model("experiments/checkpoints/model_epoch_9.pt")
    label = predict("data/sample.png", model)
    print("Predicted class:", label)
