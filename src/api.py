# src/api.py - FastAPI Inference API for CNN (Top-3 predictions)

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from torchvision import transforms
from .model import SimpleCNN
  # assuming src/ is the working directory or PYTHONPATH is set

app = FastAPI(title="CNN Fashion-MNIST API")

# Load trained model
MODEL_PATH = "experiments/checkpoints/model_no_aug.pt"
model = SimpleCNN()
checkpoint = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Image transformations
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    try:
        image_bytes = file.file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        image = transform(image).unsqueeze(0)  # add batch dimension

        with torch.no_grad():
            outputs = model(image)
            probs = torch.softmax(outputs, dim=1)[0]
            top3_probs, top3_idx = torch.topk(probs, 3)

        top3 = [{"class": class_names[idx], "confidence": round(prob.item(), 4)}
                for idx, prob in zip(top3_idx, top3_probs)]

        return JSONResponse({"top3_predictions": top3})
    except Exception as e:
        return JSONResponse({"error": str(e)})

# Run API with:
# uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
