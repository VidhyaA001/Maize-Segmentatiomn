# Attention-Enhanced Multi-Scale DeepLabV3+ for Small Pest-Affected Region Segmentation and Severity Mapping in UAV Maize Imagery

This repository provides reproducible code for the paper:
"Attention-Enhanced Multi-Scale DeepLabV3+ for Small Pest-Affected Region Segmentation and Severity Mapping in UAV Maize Imagery"

## Environment Setup

conda create -n maize python=3.9
conda activate maize
pip install -r requirements.txt

## Training
python train.py

## Evaluation
python evaluate.py

## Reproducibility
- Fixed random seed (42)
- Deterministic TensorFlow setup
- Identical data splits
- Pretrained ResNet50 backbone
