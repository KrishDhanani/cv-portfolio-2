"""Member 2: global unstructured L1 pruning for the EuroSAT baseline."""
from pathlib import Path
import argparse
import copy
import json
import time

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch_pruning as tp

from m3_load_models import load_baseline, get_test_loader

HERE = Path(__file__).parent
DEFAULT_OUT = HERE / "compressed_models"


def evaluate(model, loader, max_batches=None):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for batch_no, (images, labels) in enumerate(loader, 1):
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum())
            total += len(labels)
            if max_batches and batch_no >= max_batches:
                break
    return 100.0 * correct / total


def conv_sparsity(parameters):
    zeros = total = 0
    for module, name in parameters:
        weights = getattr(module, name)
        zeros += int((weights == 0).sum())
        total += weights.numel()
    return zeros / total


def serialized_size_kb(model):
    path = HERE / ".pruning_size_tmp.pt"
    torch.save(model.state_dict(), path)
    size = path.stat().st_size / 1024
    path.unlink()
    return size


@torch.inference_mode()
def latency_ms(model, image_size=224, runs=20):
    model.eval()
    images = torch.zeros(1, 3, image_size, image_size)
    for _ in range(5):
        model(images)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        model(images)
        timings.append((time.perf_counter() - start) * 1000)
    return sum(timings) / len(timings)


def model_stats(model, image_size=224):
    example = torch.zeros(1, 3, image_size, image_size)
    macs, params = tp.utils.count_ops_and_params(model, example)
    return int(params), int(macs), latency_ms(model, image_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--amounts", nargs="+", type=float, default=[0.10, 0.30, 0.50])
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Use a small value for a quick smoke test")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, checkpoint = load_baseline()
    loader = get_test_loader(checkpoint, image_size=224)
    baseline_acc = evaluate(model, loader, args.max_batches)
    baseline_params, baseline_macs, baseline_latency = model_stats(model)
    print(f"Baseline accuracy: {baseline_acc:.2f}% | {baseline_params:,} params | "
          f"{baseline_macs / 1e6:.1f} MMAC | {baseline_latency:.2f} ms")

    summary = {
        "baseline_test_accuracy": baseline_acc,
        "pruning_scope": "all Conv2d weights; BatchNorm and final Linear remain dense",
        "method": "global unstructured L1 pruning",
        "variants": [],
    }

    for amount in args.amounts:
        if not 0 < amount < 1:
            raise ValueError(f"Pruning amount must be between 0 and 1: {amount}")
        pruned = copy.deepcopy(model)
        parameters = [(m, "weight") for m in pruned.modules() if isinstance(m, nn.Conv2d)]
        prune.global_unstructured(parameters, prune.L1Unstructured, amount=amount)
        sparsity = conv_sparsity(parameters)
        accuracy = evaluate(pruned, loader, args.max_batches)
        params, macs, latency = model_stats(pruned)
        before_remove_size = serialized_size_kb(pruned)
        for module, name in parameters:
            prune.remove(module, name)
        after_remove_size = serialized_size_kb(pruned)

        name = f"Pruned_global_{int(amount * 100):02d}"
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(pruned.state_dict(), folder / "model.pt")
        result = {
            "method": "global unstructured L1 pruning",
            "amount": amount,
            "baseline_test_accuracy": baseline_acc,
            "pruned_test_accuracy": accuracy,
            "accuracy_change_points": accuracy - baseline_acc,
            "conv_weight_sparsity": sparsity,
            "params": params,
            "parameter_reduction_fraction": 1 - params / baseline_params,
            "mmacs": macs / 1e6,
            "mac_reduction_fraction": 1 - macs / baseline_macs,
            "serialized_state_dict_kb": after_remove_size,
            "serialized_pruned_wrapper_kb": before_remove_size,
            "latency_cpu_ms": latency,
            "latency_reduction_fraction": 1 - latency / baseline_latency,
            "note": "Unstructured zeros reduce compute only with sparse-kernel support; dense file size does not shrink.",
        }
        (folder / "metrics.json").write_text(json.dumps(result, indent=2))
        summary["variants"].append(result)
        print(json.dumps(result, indent=2))

    (args.out / "pruning_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
