# Project 3: Brain Tumor Segmentation with Attention U-Net

## Overview
This project implements a state-of-the-art **Attention U-Net** architecture for medical image segmentation. It is designed to identify tumors in MRI scans.

## Key Features
- **Custom Architecture**: Implements `AttentionBlock`, `UpConv`, and `ConvBlock` modules to build a full U-Net from scratch in PyTorch.
- **Attention Mechanism**: The Attention Gates learn to focus on target structures (tumors) of varying shapes and sizes, suppressing irrelevant regions.
- **Advanced Loss Function**: Uses a combination of **Binary Cross Entropy (BCE)** and **Dice Loss** to handle class imbalance (tumors are small compared to background).
- **Data Augmentation**: Uses **Albumentations** for robust training (rotations, flips).

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training script:
   ```bash
   python train.py
   ```
   *Note: This uses a synthetic dataset generator to simulate MRI scans with tumors for demonstration purposes.*

## Model Architecture
The Attention U-Net improves upon the standard U-Net by adding attention gates in the skip connections. This allows the model to "pay attention" to relevant features passed from the encoder to the decoder.
