import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

# Folder where this file lives (assignment2_compression/)
BASE_DIR = Path(__file__).parent

CHECKPOINT_PATH = BASE_DIR / "eurosat_resnet18_dense_student_checkpoint.pt"
DATA_ROOT = BASE_DIR / "data"                  # EuroSAT images are in data/eurosat/2750/
MODELS_DIR = BASE_DIR / "compressed_models"    # Ismail's (and later pruned) models

DEVICE = torch.device("cpu")                   # always CPU, so speed tests are fair


def load_baseline():
    """Load the original ResNet-18 (98.44 %) and return (model, checkpoint)."""
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model_info = checkpoint["model"]

    # Rebuild the same architecture: standard ResNet-18 with 10 output classes
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, model_info["num_classes"])

    # Put the trained weights into it
    model.load_state_dict(model_info["state_dict"], strict=True)
    model.to(DEVICE).eval()
    return model, checkpoint

def get_test_loader(checkpoint, image_size, batch_size=64):
    """Return a DataLoader with the official EuroSAT test images."""
    norm = checkpoint["dataset"]["normalization"]
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm["mean"], std=norm["std"]),
    ])

    dataset = datasets.EuroSAT(root=DATA_ROOT, download=False, transform=transform)

    # Safety check: class order must match, otherwise the test indices point to wrong images
    if list(dataset.classes) != list(checkpoint["dataset"]["classes"]):
        raise RuntimeError("Class order does not match the checkpoint!")

    test_set = Subset(dataset, checkpoint["split"]["test_indices"])
    return DataLoader(test_set, batch_size=batch_size, shuffle=False)

@torch.no_grad()
def quick_accuracy(model, loader):
    """Temporary check: % of test images classified correctly."""
    correct, total = 0, 0
    for images, labels in loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels.to(DEVICE)).sum().item()
        total += labels.size(0)
    return 100 * correct / total

if __name__ == "__main__":
    model, checkpoint = load_baseline()
    test_loader = get_test_loader(checkpoint, image_size=224)
    acc = quick_accuracy(model, test_loader)
    print(f"Baseline accuracy: {acc:.2f}%")
    print("Test images:", len(test_loader.dataset))
    print("Model loaded:", type(model).__name__)
    print("Checkpoint contains:", list(checkpoint.keys()))
    print("Image size:", checkpoint["dataset"]["image_size"])
    print("Classes:", checkpoint["dataset"]["classes"])