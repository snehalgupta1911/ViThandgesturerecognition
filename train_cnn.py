import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from utils.dataset import HandGestureDataset

# =====================================================
# DEVICE
# =====================================================

# Use GPU if available, otherwise CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)

# =====================================================
# LOAD DATASETS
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

# DataLoader handles:
# batching
# shuffling
# parallel loading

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
# CNN MODEL
# =====================================================

class SimpleCNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # Feature extractor
        self.features = nn.Sequential(

            # Conv Block 1
            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # Conv Block 2
            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # Conv Block 3
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        # Classifier
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                128 * 28 * 28,
                256
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(self, x):

        # Feature extraction
        x = self.features(x)

        # Classification
        x = self.classifier(x)

        return x

# =====================================================
# MODEL SETUP
# =====================================================

model = SimpleCNN(
    num_classes=len(train_dataset.classes)
).to(DEVICE)

# =====================================================
# LOSS FUNCTION
# =====================================================

# Cross entropy for classification
criterion = nn.CrossEntropyLoss()

# =====================================================
# OPTIMIZER
# =====================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# =====================================================
# TRAINING LOOP
# =====================================================

EPOCHS = 10

for epoch in range(EPOCHS):

    # -----------------------------
    # TRAIN MODE
    # -----------------------------

    model.train()

    train_loss = 0

    for images, labels in train_loader:

        # Move tensors to GPU/CPU
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Forward pass
        outputs = model(images)

        # Compute loss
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

            # Get predicted class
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
    "cnn_model.pth"
)

print("Model saved")