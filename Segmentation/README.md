# Maize Pest Semantic Segmentation using DeepLabV3+

This repository provides reproducible code for the paper:
"Semantic Segmentation of Pest Affected Regions in Maize Plants using DeepLabV3+"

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
