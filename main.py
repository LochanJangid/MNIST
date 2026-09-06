import json
import torch
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
from pydantic import BaseModel, conlist
from src.model import build_model

WEIGHTS_PATH = "mnist_mlp_weights.pth"
CONFIG_PATH = "model_config.json"

app = FastAPI(title="MNIST MLP API")
model = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (good for testing). In production, replace with ["http://localhost:3000", "https://your-nextjs-domain.com"]
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (POST, GET, etc.)
    allow_headers=["*"],  # Allows all headers
)

class PredictRequest(BaseModel):
    pixels: conlist(float, min_length=784, max_length=784)  # flattened 28x28, 0-1 range

@app.on_event("startup")
def load_model():
    global model
    with open(CONFIG_PATH) as f:
        config = json.load(f)

    model = build_model(config["layers"])
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(req: PredictRequest):
    x = torch.tensor(req.pixels, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = int(probs.argmax(1).item())
        confidence = float(probs.max().item())
    return {"prediction": pred, "confidence": confidence}