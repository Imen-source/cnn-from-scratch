# Use official PyTorch full image (with PyTorch preinstalled)
FROM pytorch/pytorch:latest

WORKDIR /app

# Install any extra dependencies
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY experiments/checkpoints/ experiments/checkpoints/
COPY configs/ configs/

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
