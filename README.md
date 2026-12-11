# CV Portfolio 2

THWS · Computer Vision · Prof. Dr. Dominik Seuß

- **Assignment 1:** Model Forensics (waterbird vs. landbird)
- **Assignment 2:** Efficient Aerial Land-Use Classification (EuroSAT, edge deployment)

## Folder structure

```
cv-portfolio-2/
├── assignment1_forensics/
│   ├── *.py          # model loading and visual XAI scripts
│   ├── *.ipynb       # inspection analysis
│   ├── images/       # customer and controlled-test images
│   └── xai_outputs/  # Grad-CAM and gradient-relevance figures
├── assignment2_compression/
│   ├── *.py          # model loading and pruning scripts
│   ├── *.ipynb       # quantization and distillation experiments
│   ├── figures/      # generated comparison figures
│   └── compressed_models/ # checkpoints and metrics
├── common/           # shared helper code used by both assignments
├── data/             # datasets (not uploaded to git)
├── models/           # model weights (not uploaded to git)
├── presentation/     # slides + contribution statement
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <repo-url>
cd cv-portfolio-2
pip install -r requirements.txt
```

Put the datasets in `data/` and the model files in `models/` (shared via drive, not git).

## Assignment 2: pruning experiments

The baseline is an FP32 ResNet-18 trained for 10-class EuroSAT
classification. Run these commands from `assignment2_compression/`.

```bash
# Baseline evaluation
python3 m3_load_models.py

# 30% global unstructured pruning
python3 pruning.py --amounts 0.3

# Structured channel pruning with MPS fine-tuning on Apple Silicon
python3 structured_pruning.py \
  --ratios 0.3 0.5 0.7 \
  --finetune-epochs 5 \
  --device mps
```

For a fair comparison, the final accuracy and CPU latency are measured on the
same official test split with the same 224×224 preprocessing. MPS is used only
to accelerate recovery fine-tuning; it is not used for the final CPU benchmark.

### Member 2 pruning results

| Model | Accuracy | Accuracy loss | Parameters | Parameter reduction | MACs | MAC reduction | Size | CPU latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 baseline | 98.44% | — | 11.18M | 0% | 1821.7 MMAC | 0% | ~42.7 MB | ~14.2 ms |
| Unstructured 30% | 98.37% | 0.07 points | 11.18M | 0% | 1821.7 MMAC | 0% | ~42.7 MB | 15.02 ms |
| Structured 30% + fine-tuning | 97.41% | 1.04 points | 5.47M | 51.1% | 905.4 MMAC | 50.3% | ~20.9 MB | 9.59 ms |
| Structured 50% + fine-tuning | 96.25% | 2.20 points | 2.80M | 74.9% | 486.9 MMAC | 73.3% | ~10.7 MB | 7.89 ms |
| Structured 70% + fine-tuning | 93.21% | 5.23 points | 1.00M | 91.1% | 187.3 MMAC | 89.7% | ~3.9 MB | 6.22 ms |

Unstructured pruning sets individual weights to zero but preserves the dense
architecture, so it does not automatically reduce dense model size, MACs, or
latency. Structured pruning removes complete channels and dependent layers,
which produces a physically smaller and faster model. Fine-tuning is required
after aggressive structured pruning so the remaining channels can adapt.

The recommended accuracy-efficiency trade-off is the structured 30% model:
it retains 97.41% test accuracy while reducing parameters and MACs by about
half. The structured 50% model is an alternative when stronger compression is
more important than accuracy.

## Contributions

| Member | Assignment 1 | Assignment 2 |
|---|---|---|
| Member 1 | Initial inspection and hypotheses | Quantization and optional distillation |
| Member 2 | Visual XAI: Grad-CAM and gradient-based relevance | Baseline evaluation, unstructured pruning, structured channel pruning |
| Member 3 | Quantitative XAI: SHAP and bird/background analysis | Measurements, trade-off plots, final model |
| Member 4 | Controlled experiments and diagnosis | Hardware selection |

