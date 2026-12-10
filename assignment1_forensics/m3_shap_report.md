# Assignment 1 — Member 3: SHAP + bird vs. background evidence

## Goal
Measure how much of the model's evidence comes from the bird and how much from the background.

## Method
- SHAP with `shap.GradientExplainer` (16 reference images from `images/extra_images/`, 200 samples).
  DeepExplainer from the course notebook failed on ResNet-18 (in-place addition in the
  residual blocks), so GradientExplainer was used.
- For each image we explain the **predicted** class and sum SHAP over the RGB channels.
- A hand-drawn box marks the bird. We sum the **positive** evidence inside and outside
  the box and compare it with the bird's area.
- Same measurement on Member 2's Grad-CAM maps, as a second method.

## Results
| Image | Truth | Prediction | Bird area | SHAP background | Grad-CAM background |
|---|---|---|---|---|---|
| Cape May Warbler | landbird | landbird | 46% | 40% | 28% |
| Common Tern | waterbird | waterbird | 68% | 20% | 13% |
| Slaty-backed Gull | waterbird | **landbird ❌** | 43% | 37% | 24% |
| Sooty Albatross | waterbird | **landbird ❌** | 52% | 35% | 26% |
| White Pelican | waterbird | waterbird | 60% | 19% | 13% |

## Interpretation
- Both methods agree: the model uses the bird more than its area alone would explain.
- For **landbird** predictions, the background share (SHAP 35–40%, Grad-CAM 24–28%) is about
  **twice** as high as for **waterbird** predictions (SHAP 19–20%, Grad-CAM 13%).
- Both misclassified waterbirds sit on land backgrounds, and a large part of the evidence
  for "landbird" came from that background.
- This supports the hypothesis that land/water context acts as a shortcut, together with
  Member 1's controlled experiment.

## Limitations
- Boxes are rough and contain some background in their corners.
- Pixel-level SHAP highlights edges, which favors the bird region.
- Only 5 images: evidence, not a statistical proof.

## Files
- Code: `m3_shap_analysis.py`
- Table: `m3_shap_outputs/evidence_shares.csv`
- Figures: `m3_shap_outputs/*_shap.png`, `m3_shap_outputs/bird_boxes_check.png`