import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
import albumentations as A
from albumentations.pytorch import ToTensorV2
from model import AttentionUNet
import matplotlib.pyplot as plt

# 1. Mock Medical Dataset (Synthetic MRI)
class SyntheticMRIDataset(Dataset):
    def __init__(self, n_samples=100, transform=None):
        self.n_samples = n_samples
        self.transform = transform

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Generate synthetic MRI-like image (256x256)
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        mask = np.zeros((256, 256), dtype=np.float32)
        
        # Draw a "brain" circle
        cv2.circle(image, (128, 128), 100, (100, 100, 100), -1)
        
        # Draw a "tumor" (white blob)
        cx, cy = np.random.randint(80, 176, 2)
        r = np.random.randint(10, 30)
        cv2.circle(image, (cx, cy), r, (255, 255, 255), -1)
        
        # Create mask for the tumor
        cv2.circle(mask, (cx, cy), r, 1.0, -1)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            
        return image, mask.unsqueeze(0) # Add channel dim to mask

def dice_loss(pred, target, smooth=1.):
    pred = pred.contiguous()
    target = target.contiguous()
    intersection = (pred * target).sum(dim=2).sum(dim=2)
    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))
    return loss.mean()

def train_segmentation():
    # Hyperparameters
    LR = 1e-4
    BATCH_SIZE = 8
    EPOCHS = 5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {DEVICE}")
    
    # Transforms
    train_transform = A.Compose([
        A.Rotate(limit=35, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])
    
    # Data
    dataset = SyntheticMRIDataset(n_samples=200, transform=train_transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Model
    model = AttentionUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for images, masks in loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            # Combined Loss: BCE + Dice
            bce = nn.BCELoss()(outputs, masks)
            dice = dice_loss(outputs, masks)
            loss = bce + dice
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {epoch_loss/len(loader):.4f}")
        
    # Save Model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/attention_unet.pth")
    print("Model saved.")
    
    # Visualize Prediction
    model.eval()
    with torch.no_grad():
        img, mask = dataset[0]
        img_tensor = img.unsqueeze(0).to(DEVICE)
        pred = model(img_tensor)
        
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1)
        plt.title("Input MRI")
        plt.imshow(img.permute(1, 2, 0).cpu().numpy())
        plt.subplot(1, 3, 2)
        plt.title("Ground Truth Mask")
        plt.imshow(mask.squeeze().cpu().numpy(), cmap='gray')
        plt.subplot(1, 3, 3)
        plt.title("Prediction")
        plt.imshow(pred.squeeze().cpu().numpy(), cmap='gray')
        plt.savefig("checkpoints/prediction_sample.png")
        print("Saved prediction sample.")

if __name__ == "__main__":
    train_segmentation()
