import os

from PIL import Image

from torch.utils.data import Dataset

from torchvision import transforms

# =========================================================
# CUSTOM DATASET CLASS
# =========================================================

class HandGestureDataset(Dataset):

    def __init__(self, root_dir):

        # Root folder:
        # dataset/train or dataset/val
        self.root_dir = root_dir

        # Gesture class names
        self.classes = sorted(os.listdir(root_dir))

        # Mapping:
        # thumbs_up → 0
        # peace → 1
        # etc.
        self.class_to_idx = {

            cls_name: idx

            for idx, cls_name in enumerate(self.classes)
        }

        # Stores:
        # (image_path, label)
        self.samples = []

        # =================================================
        # LOAD ALL IMAGE PATHS
        # =================================================

        for cls_name in self.classes:

            cls_folder = os.path.join(
                root_dir,
                cls_name
            )

            for img_name in os.listdir(cls_folder):

                img_path = os.path.join(
                    cls_folder,
                    img_name
                )

                self.samples.append(
                    (
                        img_path,
                        self.class_to_idx[cls_name]
                    )
                )

        # =================================================
        # IMAGE TRANSFORMS
        # =================================================

        self.transform = transforms.Compose([

            # Resize image to fixed size
            transforms.Resize((224, 224)),

            # Randomly flip image horizontally
            # Improves generalization
            transforms.RandomHorizontalFlip(),

            # Small random rotations
            transforms.RandomRotation(10),

            # Random brightness/contrast variation
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2
            ),

            # Convert PIL image → tensor
            transforms.ToTensor(),

            # Normalize image
            # Standard ImageNet normalization
            transforms.Normalize(

                mean=[0.485, 0.456, 0.406],

                std=[0.229, 0.224, 0.225]
            )
        ])

    # =====================================================
    # TOTAL NUMBER OF SAMPLES
    # =====================================================

    def __len__(self):

        return len(self.samples)

    # =====================================================
    # GET ONE SAMPLE
    # =====================================================

    def __getitem__(self, idx):

        # Get image path and label
        path, label = self.samples[idx]

        # Open image using PIL
        image = Image.open(path).convert("RGB")

        # Apply transforms
        image = self.transform(image)

        return image, label