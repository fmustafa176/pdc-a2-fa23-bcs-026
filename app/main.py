import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import models, transforms

BASE = Path(__file__).resolve().parent
METRICS = json.loads((BASE / "metrics.json").read_text())
CLASSES = [l.strip() for l in (BASE / "classes.txt").read_text().splitlines() if l.strip()]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(torch.load(BASE / "model.pt", map_location=DEVICE))
model.to(DEVICE).eval()

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)


@app.get("/accuracy")
def accuracy():
    # Values come from metrics.json packaged into the image, so they always
    # describe the model that is actually being served.
    return jsonify({
        "accuracy": METRICS["accuracy"],
        "model_version": METRICS["model_version"],
        "trained_on_batch": METRICS["trained_on_batch"],
        "gpus": METRICS["gpus"],
        "train_minutes": METRICS["train_minutes"],
        "student_id": METRICS["student_id"],
    })


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "missing file field 'image'"}), 400
    img = Image.open(f.stream).convert("RGB")
    x = tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(dim=0)
    return jsonify({"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
