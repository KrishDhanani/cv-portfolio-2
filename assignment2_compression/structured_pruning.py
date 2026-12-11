"""Member 2: structured channel pruning for the EuroSAT ResNet-18 baseline.

Unlike unstructured pruning, this script removes complete channels and uses
Torch-Pruning's dependency graph to update convolutions, BatchNorm layers,
residual connections, and the final classifier consistently.
"""
from pathlib import Path
import argparse
import copy
import json
import time

import torch
import torch_pruning as tp
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from m3_load_models import load_baseline, get_test_loader

HERE = Path(__file__).parent
DEFAULT_OUT = HERE / "compressed_models"


def evaluate(model, loader, max_batches=None, device=torch.device("cpu")):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for batch_no, (images, labels) in enumerate(loader, 1):
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().cpu())
            total += len(labels)
            if max_batches and batch_no >= max_batches:
                break
    return 100.0 * correct / total


@torch.inference_mode()
def latency_ms(model, image_size=224, runs=20):
    model.eval()
    x = torch.zeros(1, 3, image_size, image_size)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return sum(times) / len(times)


def model_stats(model, image_size=224):
    example = torch.zeros(1, 3, image_size, image_size)
    macs, params = tp.utils.count_ops_and_params(model, example)
    return int(params), int(macs), latency_ms(model, image_size)


def get_train_val_loaders(checkpoint, batch_size=64):
    """Use only the stored train/validation split for fine-tuning and selection."""
    norm = checkpoint["dataset"]["normalization"]
    size = checkpoint["dataset"]["image_size"]
    train_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(norm["mean"], norm["std"]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(norm["mean"], norm["std"]),
    ])
    train_full = datasets.EuroSAT(
        root=HERE / "data", download=False, transform=train_transform
    )
    val_full = datasets.EuroSAT(
        root=HERE / "data", download=False, transform=eval_transform
    )
    split = checkpoint["split"]
    train_loader = DataLoader(
        Subset(train_full, split["train_indices"]),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        Subset(val_full, split["val_indices"]),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    return train_loader, val_loader


def fine_tune(model, train_loader, val_loader, epochs, learning_rate, device):
    """Recover accuracy after channel removal using train data only."""
    if epochs <= 0:
        return model, None
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        val_accuracy = evaluate(model, val_loader, device=device)
        print(f"  fine-tune epoch {epoch}/{epochs}: val accuracy {val_accuracy:.2f}%")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best_accuracy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.30, 0.50, 0.70])
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Use a small value for a quick smoke test")
    parser.add_argument("--finetune-epochs", type=int, default=5,
                        help="Recovery training epochs after structured pruning")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu",
                        help="Device used only for recovery fine-tuning; final benchmark remains CPU")
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is False")
        train_device = torch.device("mps")
    elif args.device == "auto" and torch.backends.mps.is_available():
        train_device = torch.device("mps")
    else:
        train_device = torch.device("cpu")
    print(f"Fine-tuning device: {train_device}; final benchmark device: cpu")
    baseline, checkpoint = load_baseline()
    loader = get_test_loader(checkpoint, image_size=224)
    baseline_accuracy = evaluate(baseline, loader, args.max_batches)
    baseline_params, baseline_macs, baseline_latency = model_stats(baseline)
    train_loader, val_loader = get_train_val_loaders(checkpoint)
    print(f"Baseline: {baseline_accuracy:.2f}% | {baseline_params:,} params | "
          f"{baseline_macs / 1e6:.1f} MMAC | {baseline_latency:.2f} ms")

    summary = {
        "method": "structured channel pruning with Torch-Pruning MagnitudePruner",
        "baseline": {
            "test_accuracy": baseline_accuracy,
            "params": baseline_params,
            "macs": baseline_macs,
            "latency_cpu_ms": baseline_latency,
        },
        "variants": [],
    }

    for ratio in args.ratios:
        if not 0 < ratio < 1:
            raise ValueError(f"Pruning ratio must be between 0 and 1: {ratio}")

        model = copy.deepcopy(baseline).eval()
        example = torch.zeros(1, 3, 224, 224)
        importance = tp.importance.MagnitudeImportance(p=2)
        ignored_layers = [model.fc]
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs=example,
            importance=importance,
            pruning_ratio=ratio,
            ignored_layers=ignored_layers,
        )
        pruner.step()

        immediate_accuracy = evaluate(model, loader, args.max_batches)
        model, best_val_accuracy = fine_tune(
            model, train_loader, val_loader, args.finetune_epochs, args.lr, train_device
        )
        model = model.cpu()
        accuracy = evaluate(model, loader, args.max_batches)
        params, macs, latency = model_stats(model)
        name = f"Pruned_structured_{int(ratio * 100):02d}"
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        model_path = folder / "model.pt"
        torch.save(model.state_dict(), model_path)
        result = {
            "method": "structured channel pruning",
            "tool": "torch-pruning MagnitudePruner",
            "target_pruning_ratio": ratio,
            "baseline_test_accuracy": baseline_accuracy,
            "immediate_post_pruning_test_accuracy": immediate_accuracy,
            "pruned_test_accuracy": accuracy,
            "accuracy_change_points": accuracy - baseline_accuracy,
            "best_finetune_val_accuracy": best_val_accuracy,
            "finetune_epochs": args.finetune_epochs,
            "finetune_learning_rate": args.lr,
            "params": params,
            "parameter_reduction_fraction": 1 - params / baseline_params,
            "mmacs": macs / 1e6,
            "mac_reduction_fraction": 1 - macs / baseline_macs,
            "serialized_state_dict_kb": model_path.stat().st_size / 1024,
            "latency_cpu_ms": latency,
            "latency_reduction_fraction": 1 - latency / baseline_latency,
            "input_size": 224,
            "note": "Channels and dependent layers are physically removed; actual speed depends on runtime and hardware.",
        }
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        summary["variants"].append(result)
        print(json.dumps(result, indent=2))

    (args.out / "structured_pruning_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
