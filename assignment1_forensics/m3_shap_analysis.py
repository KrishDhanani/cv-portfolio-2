"""Member 3 (Assignment 1): SHAP + bird vs. background evidence shares.

Run from assignment1_forensics/:
    python m3_shap_analysis.py
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from torchvision import transforms

from visual_xai import grad_cam  # Krish's (Member 2) Grad-CAM function
from waterbirds_model import CLASS_NAMES, load_model

HERE = Path(__file__).parent
CHECKPOINT = HERE / "waterbirds_erm_resnet18_biased.pt"
IMAGE_DIR = HERE / "images"
OUT_DIR = HERE / "m3_shap_outputs"
DEVICE = torch.device("cpu")

# Same preprocessing as Krish's visual_xai.py, so SHAP and Grad-CAM maps line up
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(NORM_MEAN, NORM_STD),
])

# The 5 customer images + ground truth from the professor (0 = landbird, 1 = waterbird)
CUSTOMER_IMAGES = {
    "Cape_May_Warbler_0048_162915.jpg": 0,
    "Common_Tern_0067_149540.jpg": 1,
    "Slaty_Backed_Gull_0079_796020.jpg": 1,
    "Sooty_Albatross_0036_796387.jpg": 1,
    "White_Pelican_0076_96427.jpg": 1,
}

# Rough box around each bird in the 224x224 crop: (x_min, y_min, x_max, y_max)
BIRD_BOXES = {
    "Cape_May_Warbler_0048_162915.jpg": (25, 50, 224, 165),
    "Common_Tern_0067_149540.jpg": (10, 5, 200, 185),
    "Slaty_Backed_Gull_0079_796020.jpg": (85, 40, 224, 195),
    "Sooty_Albatross_0036_796387.jpg": (55, 15, 200, 195),
    "White_Pelican_0076_96427.jpg": (0, 15, 224, 150),
}


def load_images(names):
    """Load images: returns (list of 224x224 PIL images for plotting, tensor batch for the model)."""
    pil_images, tensors = [], []
    for name in names:
        img = Image.open(IMAGE_DIR / name).convert("RGB")
        tensors.append(PREPROCESS(img))
        pil_images.append(transforms.CenterCrop(224)(transforms.Resize(256)(img)))
    return pil_images, torch.stack(tensors)


def load_background():
    """Reference images for SHAP: the 16 extra bird images in images/extra_images/."""
    paths = sorted((IMAGE_DIR / "extra_images").glob("*.jpg"))
    return torch.stack([PREPROCESS(Image.open(p).convert("RGB")) for p in paths])


def compute_shap(model, background, images, nsamples=200):
    """SHAP values with GradientExplainer.
    Returns an array of shape (n_images, 3, 224, 224, 2): one value per pixel, channel and class."""
    for module in model.modules():  # avoid in-place ReLU problems
        if isinstance(module, torch.nn.ReLU):
            module.inplace = False
    explainer = shap.GradientExplainer(model, background)
    return np.array(explainer.shap_values(images, nsamples=nsamples))


def shap_to_heatmap(shap_values, image_idx, class_id):
    """One 224x224 map for one image and one class: sum the SHAP values over the 3 color channels."""
    return shap_values[image_idx, :, :, :, class_id].sum(axis=0)


def gradcam_heatmap(model, image_tensor, class_id):
    """Grad-CAM map (224x224, values 0..1) for one image, using Krish's function."""
    heatmap, _ = grad_cam(model, image_tensor.unsqueeze(0), model.layer4[-1], class_id)
    return heatmap


def plot_shap(pil_image, heatmap, title, out_path):
    """Save original image (left) and SHAP map (right). Red = pushed towards the class, blue = against."""
    limit = np.abs(heatmap).max()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(pil_image)
    axes[0].set_title("Image")
    axes[1].imshow(pil_image.convert("L"), cmap="gray", alpha=0.35)
    im = axes[1].imshow(heatmap, cmap="bwr", vmin=-limit, vmax=limit, alpha=0.8)
    axes[1].set_title("SHAP")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_boxes(pil_images, names, out_path):
    """Draw each bird box on its image, to check the boxes are correct."""
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4))
    for ax, img, name in zip(axes, pil_images, names):
        x0, y0, x1, y1 = BIRD_BOXES[name]
        ax.imshow(img)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="lime", linewidth=2))
        ax.set_title(name.split("_0")[0], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def make_box_mask(box, size=224):
    """True inside the bird box, False outside (background)."""
    x0, y0, x1, y1 = box
    mask = np.zeros((size, size), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def attribution_share(heatmap, mask):
    """Share of the POSITIVE evidence (red pixels) that lies on the bird vs. the background."""
    positive = np.clip(heatmap, 0, None)
    total = positive.sum()
    on_bird = positive[mask].sum()
    return on_bird / total, 1 - on_bird / total


if __name__ == "__main__":
    # 1. Model + images + predictions
    model = load_model(CHECKPOINT, DEVICE)
    names = list(CUSTOMER_IMAGES)
    pil_images, batch = load_images(names)
    print("Image batch shape:", tuple(batch.shape))

    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)

    for name, p in zip(names, probs):
        pred = int(p.argmax())
        truth = CUSTOMER_IMAGES[name]
        mark = "OK " if pred == truth else "WRONG"
        print(f"{mark} {name:40s} truth={CLASS_NAMES[truth]:9s} pred={CLASS_NAMES[pred]:9s} ({p[pred]:.1%})")

    # 2. SHAP values (computed once, then loaded from file)
    background = load_background()
    print("Background images:", tuple(background.shape))

    OUT_DIR.mkdir(exist_ok=True)
    shap_file = OUT_DIR / "shap_values.npy"
    if shap_file.exists():
        shap_values = np.load(shap_file)  # reuse saved result (fast)
        print("Loaded saved SHAP values")
    else:
        shap_values = compute_shap(model, background, batch)
        np.save(shap_file, shap_values)
        print("Computed and saved SHAP values")

    # 3. Figures: SHAP maps + box check
    for i, name in enumerate(names):
        pred = int(probs[i].argmax())
        truth = CUSTOMER_IMAGES[name]
        heatmap = shap_to_heatmap(shap_values, i, pred)
        title = f"{name.split('_0')[0]} | truth: {CLASS_NAMES[truth]} | pred: {CLASS_NAMES[pred]}"
        plot_shap(pil_images[i], heatmap, title, OUT_DIR / f"{Path(name).stem}_shap.png")
    print("Saved 5 SHAP figures to", OUT_DIR)

    plot_boxes(pil_images, names, OUT_DIR / "bird_boxes_check.png")
    print("Saved box check to", OUT_DIR / "bird_boxes_check.png")

    # 4. Evidence shares: SHAP and Grad-CAM, bird vs. background
    rows = []
    print("\nImage                 Pred       Bird area   SHAP: bird / bg   Grad-CAM: bird / bg")
    for i, name in enumerate(names):
        pred = int(probs[i].argmax())
        mask = make_box_mask(BIRD_BOXES[name])

        shap_bird, shap_bg = attribution_share(shap_to_heatmap(shap_values, i, pred), mask)
        cam_bird, cam_bg = attribution_share(gradcam_heatmap(model, batch[i], pred), mask)

        print(f"{name.split('_0')[0]:20s}  {CLASS_NAMES[pred]:9s}  {mask.mean():8.0%}   "
              f"{shap_bird:6.0%} / {shap_bg:4.0%}     {cam_bird:6.0%} / {cam_bg:4.0%}")
        rows.append({
            "image": name,
            "truth": CLASS_NAMES[CUSTOMER_IMAGES[name]],
            "prediction": CLASS_NAMES[pred],
            "confidence": round(float(probs[i][pred]), 4),
            "bird_area": round(float(mask.mean()), 3),
            "shap_bird_share": round(float(shap_bird), 3),
            "shap_background_share": round(float(shap_bg), 3),
            "gradcam_bird_share": round(float(cam_bird), 3),
            "gradcam_background_share": round(float(cam_bg), 3),
        })

    # 5. Save the table for Member 4 and the slides
    with open(OUT_DIR / "evidence_shares.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved table to", OUT_DIR / "evidence_shares.csv")