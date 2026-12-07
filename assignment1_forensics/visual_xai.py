"""Member 2: visual explanations for the biased Waterbirds model.

Run from this directory with:
    python visual_xai.py --image images/Common_Tern_0067_149540.jpg

The script writes a Grad-CAM overlay and a gradient-times-input relevance
proxy to ``xai_outputs``.  The proxy is deliberately dependency-free and is
reported as such: it is not a mathematically exact implementation of
layer-wise relevance propagation (LRP).
"""
from pathlib import Path
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from waterbirds_model import CLASS_NAMES, load_model

HERE = Path(__file__).parent
DEFAULT_CKPT = HERE / "waterbirds_erm_resnet18_biased.pt"
NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def preprocess(image):
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize(*NORM),
    ])(image).unsqueeze(0)

def overlay(image, heatmap, path, title):
    import matplotlib.pyplot as plt
    image = np.asarray(image.resize((224, 224))).astype(np.float32) / 255
    heatmap = np.clip(heatmap, 0, 1)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image); ax.imshow(heatmap, cmap="jet", alpha=.45)
    ax.set_title(title); ax.axis("off"); fig.tight_layout()
    fig.savefig(path, dpi=180); plt.close(fig)

def grad_cam(model, x, target_layer, class_id):
    activations, gradients = [], []
    def save_activation(_, __, output):
        activations.append(output)
        output.register_hook(lambda g: gradients.append(g))
    handle = target_layer.register_forward_hook(save_activation)
    logits = model(x); score = logits[0, class_id]
    model.zero_grad(set_to_none=True); score.backward(); handle.remove()
    a, g = activations[0], gradients[0]
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), logits.detach()

def lrp_style(model, x, class_id, epsilon=1e-6):
    """Positive relevance proxy: |d score / d input| * |input|."""
    x = x.clone().requires_grad_(True)
    score = model(x)[0, class_id]
    model.zero_grad(set_to_none=True); score.backward()
    relevance = (x.grad * x).abs().sum(1)[0]
    relevance = (relevance - relevance.min()) / (relevance.max() - relevance.min() + epsilon)
    return relevance.detach().cpu().numpy()

def explain_one(model, image_path, out_dir, device):
    image = Image.open(image_path).convert("RGB")
    x = preprocess(image).to(device)
    with torch.no_grad():
        logits = model(x)
        pred = int(logits.argmax(1).item())
        probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
    cam, _ = grad_cam(model, x, model.layer4[-1], pred)
    relevance = lrp_style(model, x, pred)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / image_path.stem
    overlay(image, cam, stem.with_name(stem.name + "_gradcam.png"),
            f"Grad-CAM: {CLASS_NAMES[pred]}")
    overlay(image, relevance, stem.with_name(stem.name + "_gradient_input.png"),
            f"Gradient×input proxy: {CLASS_NAMES[pred]}")
    return {
        "image": str(image_path),
        "prediction": CLASS_NAMES[pred],
        "probabilities": dict(zip((CLASS_NAMES[0], CLASS_NAMES[1]), probabilities)),
        "gradcam": str(stem.with_name(stem.name + "_gradcam.png")),
        "gradient_input_proxy": str(stem.with_name(stem.name + "_gradient_input.png")),
    }


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, help="Explain one image")
    group.add_argument("--image-dir", type=Path, help="Explain every .jpg/.jpeg/.png in a directory")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT); p.add_argument("--out", type=Path, default=HERE / "xai_outputs")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    paths = [args.image] if args.image else sorted(
        q for q in args.image_dir.iterdir() if q.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not paths:
        raise SystemExit("No image files found")
    records = [explain_one(model, path, args.out, device) for path in paths]
    import json
    (args.out / "summary.json").write_text(json.dumps(records, indent=2))
    for r in records:
        print(f"prediction: {r['prediction']} | {r['image']}")
    print(f"saved {len(records)} explanations and {args.out / 'summary.json'}")

if __name__ == "__main__": main()
