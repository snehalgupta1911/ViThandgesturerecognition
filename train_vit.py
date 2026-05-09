import torch
import torch.nn as nn

from torch.utils.data import DataLoader

import timm

from utils.dataset import HandGestureDataset

# =====================================================
# DEVICE
# =====================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

# =====================================================
# DATASETS
# =====================================================

train_dataset = HandGestureDataset(
    "dataset/train"
)

val_dataset = HandGestureDataset(
    "dataset/val"
)

# =====================================================
# DATALOADERS
# =====================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=16,

    shuffle=True
)

val_loader = DataLoader(

    val_dataset,

    batch_size=16,

    shuffle=False
)

# =====================================================
# LOAD PRETRAINED ViT-B/16
# =====================================================

model = timm.create_model(

    # Vision Transformer Base
    'vit_base_patch16_224',

    # Load pretrained ImageNet weights
    pretrained=True,

    # Replace classifier head
    num_classes=len(train_dataset.classes)
)

model = model.to(DEVICE)

# =====================================================
# LOSS FUNCTION
# =====================================================

criterion = nn.CrossEntropyLoss()

# =====================================================
# OPTIMIZER
# =====================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=1e-4
)

# =====================================================
# TRAINING LOOP
# =====================================================

EPOCHS = 10

for epoch in range(EPOCHS):

    # -------------------------------------------------
    # TRAINING
    # -------------------------------------------------

    model.train()

    train_loss = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Forward pass
        outputs = model(images)

        # Compute classification loss
        loss = criterion(outputs, labels)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        train_loss += loss.item()

    # =================================================
    # VALIDATION
    # =================================================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

    accuracy = 100 * correct / total

    print(

        f"Epoch [{epoch+1}/{EPOCHS}] "

        f"Loss: {train_loss:.4f} "

        f"Val Accuracy: {accuracy:.2f}%"
    )

# =====================================================
# SAVE MODEL
# =====================================================

torch.save(
    model.state_dict(),
    "vit_model.pth"
)

print("ViT model saved")