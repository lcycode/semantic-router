# SORT: Semantic-Aware Universal Perturbations

Research code for generating multi-targeted universal adversarial perturbations against Vision-Language Models (VLMs). This implementation targets **InternVL3-8B** using ImageNet data.

The core optimization algorithm (MI-FGSM with semantic-aware margin loss) is in `attacks/base.py`.

## Prerequisites

### Hardware
GPU with 40GB+ VRAM recommended.

### Environment Setup

```bash
pip install uv
uv sync
```

### Dataset

1. Download [ImageNet](https://www.image-net.org/) and organize as:
   ```
   ./data/ImageNet/
   ├── train/
   └── val/
   ```

2. Verify:
   ```python
   import torchvision
   torchvision.datasets.ImageNet("./data/ImageNet")
   ```

## Project Structure

```
sort-uap/
├── attacks/
│   └── base.py          # SORTAttacker: MI-FGSM + margin loss optimization
├── config/
│   └── config.py        # Experiment configuration
├── dataset/
│   ├── base.py          # AttackDataset wrapper
│   └── imagenet.py      # ImageNet loader
├── models/
│   ├── base.py          # VisualLanguageModel base class
│   └── intern.py        # InternVL3-8B integration
├── utils/
│   └── constraint.py    # Perturbation shape constraints (frame/patch/pixel)
└── main.py              # Training entry point
```

## Usage

Configure parameters in `config/config.py`, then run:

```bash
python main.py
```

Checkpoints are saved to `save/sort/` every 100 epochs, and a final `perturbation.pth` is saved on completion.

### Key Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_targets` | 2 | Number of target classes |
| `train_size` | 50 | Samples per target class |
| `attack_mode` | `"frame"` | Perturbation region: `frame`, `patch`, `pixel`, `corner` |
| `frame_width` | 6 | Frame border width (pixels) |
| `lr` | 0.01 | MI-FGSM step size |
| `epoch` | 500 | Training epochs |
| `attack_alpha` | 1.0 | Weight of margin loss |

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{
anonymous2026semantic,
title={Semantic Router: On the Feasibility of Hijacking {MLLM}s via a Single Adversarial Perturbation},
author={Anonymous},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=FjWZrbabBX}
}
```
