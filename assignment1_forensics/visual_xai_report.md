# Assignment 1 — Member 2: Visual XAI

## Contribution

I investigated which image regions influence the biased Waterbirds ResNet-18
using Grad-CAM and a gradient×input relevance proxy. The scripts and generated
figures are in `visual_xai.py` and `xai_outputs/`.

## Method

**Grad-CAM** uses the final convolutional feature map (`layer4[-1]`). It
computes the gradient of the selected class score with respect to that feature
map, averages the gradients to obtain channel importance, and overlays the
positive weighted activation on the input image. Red/yellow regions are the
regions that most support the selected class at the coarse spatial resolution
of the final CNN layer.

**Gradient×input** multiplies the input gradient by the normalized input and
sums the absolute values over RGB channels. It gives a high-resolution
pixel-level sensitivity map. This is a practical relevance proxy; it should
not be described as exact layer-wise relevance propagation (LRP).

## Results on the five customer examples

| Image | True class | Prediction | Confidence | Result |
|---|---|---|---:|---|
| Cape May Warbler | landbird | landbird | 99.998% | correct |
| Common Tern | waterbird | waterbird | 99.998% | correct |
| Slaty-backed Gull | waterbird | landbird | 95.635% | incorrect |
| Sooty Albatross | waterbird | landbird | 95.369% | incorrect |
| White Pelican | waterbird | waterbird | 99.999% | correct |

The model is therefore confidently wrong on two of five examples. Grad-CAM
shows that the prediction is not based on a simple bird-versus-no-bird rule:
the model attends to bird body regions in both correct and incorrect cases.
For waterbird examples, the activation can also spread into the surrounding
water/background. In the misclassified gull example, the strongest activation
is concentrated on the body/wing region while the model still selects
`landbird`, indicating that bird appearance and context are entangled in the
decision.

## Interpretation for the forensic diagnosis

These explanations do not prove the model learned background bias by
themselves. They provide visual evidence about the regions used for individual
decisions. The controlled coded-image experiment in the inspection notebook is
the stronger test: its mean waterbird score changes by approximately **10.95
logit points** when the background changes from land to water, but only about
**1.16 points** when bird brightness changes. Together, the heatmaps and the
controlled experiment support the hypothesis that water/land context is a
major shortcut learned by the model.

## Reproduce

From `assignment1_forensics/`:

```bash
python3 visual_xai.py --image-dir images --out xai_outputs
```

This creates one Grad-CAM image and one gradient×input image per input, plus
`xai_outputs/summary.json` containing predictions and class probabilities.
