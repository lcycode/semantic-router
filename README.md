# Semantic-Aware Universal Perturbations

Official implementation of the paper **"Semantic Router: On the Feasibility of Hijacking MLLMs via a Single Adversarial Perturbation"** (ICML 2026).

This repository provides code for generating multi-targeted universal adversarial perturbations against MLLMs. The current implementation targets **InternVL3-8B** using ImageNet data.

The core optimization algorithm (MI-FGSM with semantic-aware margin loss) is in `attacks/base.py`.

## Prerequisites

### Hardware
GPU with 40GB+ VRAM recommended.

### Environment Setup

```bash
pip install uv
uv sync
```

## Quick Start

To quickly verify the attack effect, we provide a pre-trained perturbation and a small set of example images in `examples/`. No need to download the full ImageNet dataset — simply open and run `examples/demo.ipynb`.

The demo will:
1. Load the pre-trained perturbation (`perturbation.png`)
2. Apply it to example images and run inference on InternVL3-8B
3. Compare clean vs adversarial outputs and report attack success rate

## Training Your Own Perturbation

If you want to train a perturbation from scratch with custom target classes or different attack configurations, follow the steps below.

### Dataset

To train your own perturbation, download [ImageNet](https://www.image-net.org/) and organize as:
   ```
   ./data/ImageNet/
   ├── train/
   └── val/
   ```

### Usage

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

## About RIST Dataset
In this paper, we annotate a fine-grained semantic dataset, named Real Image Sequence Trajectories (RIST), you can access this dataset via [RIST](https://huggingface.co/datasets/lcycode/rist).


## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{
li2026semantic,
title={Semantic Router: On the Feasibility of Hijacking {MLLM}s via a Single Adversarial Perturbation},
author={Changyue Li and Jiaying Li and Youliang Yuan and Jiaming He and Zhicong Huang and Pinjia He},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=FjWZrbabBX}
}
```
