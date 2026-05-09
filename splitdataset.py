import os
import random
import shutil

# =====================================================
# SETTINGS
# =====================================================

SOURCE_DIR = "dataset/collected"

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

SPLIT_RATIO = 0.8

# =====================================================
# CREATE TRAIN/VAL DIRECTORIES
# =====================================================

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

# =====================================================
# LOOP THROUGH EACH GESTURE CLASS
# =====================================================

classes = os.listdir(SOURCE_DIR)

for cls in classes:

    cls_path = os.path.join(SOURCE_DIR, cls)

    # Skip non-folder files
    if not os.path.isdir(cls_path):
        continue

    images = os.listdir(cls_path)

    # Randomize image order
    random.shuffle(images)

    # Compute split index
    split_index = int(len(images) * SPLIT_RATIO)

    train_images = images[:split_index]
    val_images = images[split_index:]

    # Create class folders
    os.makedirs(
        os.path.join(TRAIN_DIR, cls),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(VAL_DIR, cls),
        exist_ok=True
    )

    # =================================================
    # COPY TRAIN IMAGES
    # =================================================

    for img in train_images:

        src = os.path.join(cls_path, img)

        dst = os.path.join(TRAIN_DIR, cls, img)

        shutil.copy(src, dst)

    # =================================================
    # COPY VALIDATION IMAGES
    # =================================================

    for img in val_images:

        src = os.path.join(cls_path, img)

        dst = os.path.join(VAL_DIR, cls, img)

        shutil.copy(src, dst)

    print(f"{cls} done")

print("Dataset split complete")