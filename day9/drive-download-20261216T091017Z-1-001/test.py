from pathlib import Path
import torch

print(__file__)
ROOT = Path(__file__).resolve().parent
print(ROOT)
m = (ROOT.parent.parent / "day3" / "model" / "day3_nn.pt").resolve()

weights = torch.load(m, map_location="cpu")
model = torch.nn.Sequential(
    torch.nn.Linear(64, 32),
    torch.nn.ReLU(),
    torch.nn.Linear(32, 10)
)
model.load_state_dict(weights)
print(list(model.parameters()))

