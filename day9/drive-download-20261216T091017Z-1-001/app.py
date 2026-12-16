"""DeployAI Day 9: FastAPI service for a trained 8x8 handwritten-digit model.

Run locally: uvicorn app:app --host 127.0.0.1 --port 8000
Explore API docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from model_def import build_model

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "digit_model_config.json").read_text(encoding="utf-8"))

# Load only once when the service starts, rather than once per request.
MODEL = build_model(CONFIG)
day3_model = Path("Model", "day3_nn.pt")
STATE = torch.load(day3_model, map_location="cpu", weights_only=True)
MODEL.load_state_dict(STATE)
MODEL.eval()

app = FastAPI(title="DeployAI Digit Classifier", version="1.0", description="Day 9: PyTorch + FastAPI + Docker")


class DigitRequest(BaseModel):
    pixels: list[list[float]]

    @field_validator("pixels")
    @classmethod
    def check_digit(cls, pixels: list[list[float]]) -> list[list[float]]:
        max_pixel = float(CONFIG["pixel_divisor"])
        if len(pixels) != 8 or any(len(row) != 8 for row in pixels):
            raise ValueError("Expected an 8 x 8 grid of pixel values")
        if any(not math.isfinite(p) or p < 0 or p > max_pixel for row in pixels for p in row):
            raise ValueError(f"Pixels must be finite values between 0 and {max_pixel:g}")
        return pixels


class DigitResponse(BaseModel):
    digit: int
    confidence: float
    probabilities: list[float]


@app.get("/health")
def health() -> dict:
    """Simple check that the API process and loaded model are available."""
    return {"status": "ok", "model_loaded": True}


@app.get("/metadata")
def metadata() -> dict:
    """Describe the contract before a user sends an input."""
    return {
        "input_shape": [8, 8],
        "pixel_range": [0, CONFIG["pixel_divisor"]],
        "preprocessing": "divide by 16 and flatten to [1, 64]",
        "model": "64 -> 32 -> 10",
        "output": "digit 0-9, confidence and ten probabilities",
    }


@app.post("/predict", response_model=DigitResponse)
def predict(payload: DigitRequest) -> DigitResponse:
    raw = torch.tensor(payload.pixels, dtype=torch.float32)
    x = (raw / float(CONFIG["pixel_divisor"])).reshape(1, int(CONFIG["input_size"]))
    with torch.inference_mode():
        logits = MODEL(x)
        probs = torch.softmax(logits, dim=1)[0]
    digit = int(probs.argmax().item())
    return DigitResponse(digit=digit, confidence=float(probs[digit]), probabilities=probs.tolist())
